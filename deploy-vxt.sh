#!/usr/bin/env bash
# Install the built VXT LV2 bundle on the devices. Deploy only - nothing is compiled
# here; build-vxt.sh does that.
#
# Usage (run from anywhere):
#   ./deploy-vxt.sh              deploy to every device below
#   ./deploy-vxt.sh --pistomp    deploy to the pi-Stomp only (flags can be combined)
#   ./deploy-vxt.sh --dry-run    show what would be copied where, and change nothing
#   ./deploy-vxt.sh -?           this help
#
# Devices (no flag = all of them):
#   --pistomp     pi-Stomp          pistomp@pistomp.local   needs the Pi 5 build
#   --zynthian    Zynthian          root@zynthian.local     needs the Pi 5 build
#   --local       this dev Pi 5     no ssh                  needs the Pi 5 build
#
#   The PiPedal is not a target: it is a Pi 4, and the emulator only just keeps up
#   with the hardware on a Pi 5.
#
# Where things go:
#   pi-Stomp      plugin    ~/.lv2/VXT.lv2                          (PISTOMP_LV2_DIR)
#                 OS zip    ~/<the zip from ROM/>                   Roland's, never in git
#                 config    ~/.local/share/VXT Emulator/config.txt  names that zip
#                 cache     ~/.local/share/VXT Emulator/cache       boot snapshots
#   Zynthian      plugin    /usr/local/lib/lv2/VXT.lv2              (ZYN_LV2_DIR)
#                           not /usr/lib/lv2: a bundle there shows up twice and Zynthian warns
#                 OS zip    ~/<the zip>                             root's home
#                 config    ~/.local/share/VXT Emulator/config.txt
#                 cache     ~/.local/share/VXT Emulator/cache
#   dev Pi 5      plugin    ~/.lv2/VXT.lv2                          (LOCAL_LV2_DIR)
#                 config    ~/.local/share/VXT Emulator/config.txt  written only if missing
#                 cache     ~/.local/share/VXT Emulator/cache       already here, left alone
#
# Options:
#   --no-support    don't copy the OS zip, the config.txt or the snapshot cache
#   --no-restart    don't restart the host's services after copying
#   --dry-run       list what would happen, copy nothing
#   -?, -h, --help  this help
#
# Environment:
#   PISTOMP=pistomp@pistomp.local    ssh target, this is the default
#   ZYNTHIAN=root@zynthian.local     ssh target, this is the default
#   SSH_TIMEOUT=8                    seconds to wait for a device before skipping it
#   VXT_PACKAGE=<path>               the Roland OS zip (default: the first zip in ROM/)
#
# The plugin needs the Roland OS package on the device itself. It runs inside the host's
# process, which exports no environment of its own, so the path has to be on disk there:
# ~/.local/share/VXT Emulator/config.txt names the zip. Without it the plugin loads and
# stays silent. The boot snapshot cache is copied too, so a device skips the cold boot.
#
# A device that cannot be reached, or has no build for its CPU, is skipped; the others
# still get their copy. What was skipped is listed at the end and the exit code is 1.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_NAME="VXT.lv2"
PLUGIN_URI="https://github.com/maarthome/vxt#lv2"
SUPPORT_REL=".local/share/VXT Emulator"

PISTOMP="${PISTOMP:-pistomp@pistomp.local}"
ZYNTHIAN="${ZYNTHIAN:-root@zynthian.local}"
SSH_TIMEOUT="${SSH_TIMEOUT:-8}"

PISTOMP_LV2_DIR="${PISTOMP_LV2_DIR:-.lv2}"              # relative to the pi-Stomp user's home
# Not /usr/lib/lv2: a bundle there shows up twice in Zynthian and it warns about duplicates
ZYN_LV2_DIR="${ZYN_LV2_DIR:-/usr/local/lib/lv2}"
LOCAL_LV2_DIR="${LOCAL_LV2_DIR:-$HOME/.lv2}"
LOCAL_SUPPORT_DIR="${LOCAL_SUPPORT_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/VXT Emulator}"

DO_SUPPORT=1
DO_RESTART=1
DRY_RUN=0
TARGETS=()
SKIPPED=()
DONE=()

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  arg="$1"; shift
  case "$arg" in
    --pistomp)    TARGETS+=(pistomp) ;;
    --zynthian)   TARGETS+=(zynthian) ;;
    --local)      TARGETS+=(local) ;;
    --no-support) DO_SUPPORT=0 ;;
    --no-restart) DO_RESTART=0 ;;
    --dry-run)    DRY_RUN=1 ;;
    '-?'|-h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; echo "Try: $(basename "$0") -?" >&2; exit 1 ;;
  esac
done

[[ ${#TARGETS[@]} -gt 0 ]] || TARGETS=(pistomp zynthian local)

run() { if [[ $DRY_RUN -eq 1 ]]; then echo "    would run: $*"; else "$@"; fi; }

skip() { SKIPPED+=("$1: $2"); echo "    SKIPPED - $2"; }

using_line() {
  local dist stamp
  dist="$(dirname "$1")"
  stamp="$dist/.built-with"
  if [[ -f "$stamp" ]]; then
    echo "    using $(basename "$dist") ($(sed -n 's/^cpu=//p' "$stamp"), commit $(sed -n 's/^commit=//p' "$stamp")$(grep -qx 'ui=1' "$stamp" && echo ', with the X11 editor'))"
  else
    echo "    using $(basename "$dist")"
  fi
}

# Which build folder a device needs. Every VXT device is a Pi 5; an untuned build runs
# anywhere, so it stands in when there is no a76 one.
products_for() {
  local t
  for t in a76 generic; do
    if [[ -d "$REPO_DIR/dist-lv2-$t/$BUNDLE_NAME" ]]; then
      echo "$REPO_DIR/dist-lv2-$t/$BUNDLE_NAME"
      return 0
    fi
  done
  return 1
}

reachable() {
  local ssh_target="$1"
  [[ $DRY_RUN -eq 1 ]] && return 0
  ssh -o BatchMode=yes -o ConnectTimeout="$SSH_TIMEOUT" -o StrictHostKeyChecking=accept-new \
      "$ssh_target" true 2>/dev/null
}

# The Roland OS zip: VXT_PACKAGE wins, otherwise the first zip in ROM/ (git-ignored).
# It is Roland's and never goes in the repository.
if [[ -z "${VXT_PACKAGE:-}" ]]; then
  for _zip in "$REPO_DIR"/ROM/*.zip; do
    [[ -f "$_zip" ]] || continue
    VXT_PACKAGE="$_zip"
    break
  done
fi
if [[ $DO_SUPPORT -eq 1 ]]; then
  if [[ -n "${VXT_PACKAGE:-}" && -f "${VXT_PACKAGE:-}" ]]; then
    echo "==> OS package: $VXT_PACKAGE"
  else
    echo "==> OS package: none found in ROM/ and VXT_PACKAGE is not set"
    echo "    the plugin will load on a device that has none and stay silent"
  fi
fi

# Prints the device's architecture, or ? when it cannot be asked.
device_arch() {
  ssh -o BatchMode=yes -o ConnectTimeout="$SSH_TIMEOUT" "$1" uname -m 2>/dev/null || echo '?'
}

# The OS package, its config.txt and the boot snapshot cache, on a device over ssh.
deploy_support() {
  local ssh_target="$1" name="$2" pkg_name local_cache
  [[ $DO_SUPPORT -eq 1 ]] || { echo "    support files skipped (--no-support)"; return 0; }

  if [[ -n "${VXT_PACKAGE:-}" && -f "${VXT_PACKAGE:-}" ]]; then
    pkg_name="$(basename "$VXT_PACKAGE")"
    echo "    OS zip  -> ~/$pkg_name, named in ~/$SUPPORT_REL/config.txt"
    run scp -q "$VXT_PACKAGE" "$ssh_target:$pkg_name"
    run ssh "$ssh_target" "mkdir -p \"\$HOME/$SUPPORT_REL\" && printf 'package = %s\n' \"\$HOME/$pkg_name\" > \"\$HOME/$SUPPORT_REL/config.txt\""
  else
    echo "    no OS zip to copy, so $name will stay silent until it has one"
  fi

  local_cache="$LOCAL_SUPPORT_DIR/cache"
  if [[ -d "$local_cache" ]] && [[ -n "$(ls -A "$local_cache" 2>/dev/null)" ]]; then
    echo "    cache   -> ~/$SUPPORT_REL/cache, so $name skips the cold boot"
    run ssh "$ssh_target" "mkdir -p \"\$HOME/$SUPPORT_REL/cache\""
    run rsync -a "$local_cache/" "$ssh_target:'$SUPPORT_REL/cache/'"
  else
    echo "    no boot snapshot cache here yet, so $name boots the OS once itself"
  fi
}

check_libs() {
  local ssh_target="$1" name="$2" dir="$3" missing
  [[ $DRY_RUN -eq 1 ]] && return 0
  missing="$(ssh "$ssh_target" "ldd '$dir/$BUNDLE_NAME/vxt_lv2.so' 2>/dev/null | grep 'not found' || true")"
  if [[ -n "$missing" ]]; then
    echo "    WARNING: $name is missing shared libraries:"
    printf '      %s\n' "$missing"
  else
    echo "    every shared library it needs is present on $name"
  fi
}

deploy_pistomp() {
  local bundle="$1"
  echo "==> pi-Stomp ($PISTOMP)"
  using_line "$bundle"
  echo "    plugin  -> ~/$PISTOMP_LV2_DIR/$BUNDLE_NAME"
  run ssh "$PISTOMP" "mkdir -p '$PISTOMP_LV2_DIR'"
  run rsync -as --delete "$bundle/" "$PISTOMP:$PISTOMP_LV2_DIR/$BUNDLE_NAME/"
  check_libs "$PISTOMP" "the pi-Stomp" "$PISTOMP_LV2_DIR"
  deploy_support "$PISTOMP" "the pi-Stomp"
  if [[ $DO_RESTART -eq 1 ]]; then
    echo "    restarting mod-host and mod-ui so they rescan"
    run ssh -t "$PISTOMP" 'sudo systemctl restart mod-host mod-ui' \
      || echo "    WARNING: could not restart them; do it on the pi-Stomp yourself"
  fi
}

# Zynthian keeps its own engines database, and the type it gave a plugin the first time it
# saw it. A bundle that is only copied in stays invisible until regenerate_engines_db.sh
# has seen it, and it is added disabled, so a first install has to enable it too. Later
# updates only need lv2.stamp touched, which is how zynthian-ui reloads its LV2 data.
deploy_zynthian() {
  local bundle="$1"
  echo "==> Zynthian ($ZYNTHIAN)"
  using_line "$bundle"
  echo "    plugin  -> $ZYN_LV2_DIR/$BUNDLE_NAME"
  run ssh "$ZYNTHIAN" "mkdir -p '$ZYN_LV2_DIR'"
  # No --delete: Zynthian's own files may sit in the bundle (a curated TTL from
  # zynthian-data/lv2-custom, presets written into it), and those are not ours to remove
  run rsync -as "$bundle/" "$ZYNTHIAN:$ZYN_LV2_DIR/$BUNDLE_NAME/"
  check_libs "$ZYNTHIAN" "the Zynthian" "$ZYN_LV2_DIR"
  deploy_support "$ZYNTHIAN" "the Zynthian"

  if [[ $DRY_RUN -eq 1 ]]; then
    echo "    would register the plugin with the engines database and touch lv2.stamp"
    return
  fi

  echo "    registering with Zynthian's engines database"
  ssh "$ZYNTHIAN" "ZYN_URI='$PLUGIN_URI' bash -s" <<'ZYNEOF'
set -e
source /zynthian/config/zynthian_envars.sh >/dev/null 2>&1
cat > /tmp/vxt_zyn_engines.py <<'PY'
import importlib.util, logging, os, sys
logging.disable(logging.INFO)
spec = importlib.util.spec_from_file_location(
    "zl", f"{os.environ['ZYNTHIAN_UI_DIR']}/zyngine/zynthian_lv2.py")
zl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zl)
cmd, uri = sys.argv[1], sys.argv[2]
keys = [k for k, i in zl.engines.items() if i.get("URL") == uri]
if cmd == "indb":
    sys.exit(0 if keys else 1)
if not keys:
    print(f"    WARNING: <{uri}> is not in the engines database; check that it loads (lv2info)")
    sys.exit(0)
for key in keys:
    info = zl.engines[key]
    if info.get("ENABLED"):
        print(f"    {key}: already enabled")
        continue
    info["ENABLED"] = True
    info["EDIT"] = max(1, info.get("EDIT", 0))   # a user edit, so regenerations keep it on
    zl.save_engines()
    print(f"    {key}: enabled")
PY
if python3 /tmp/vxt_zyn_engines.py indb "$ZYN_URI"; then
  echo "    already in the engines database, update only"
else
  echo "    first install: regenerate_engines_db.sh"
  "$ZYNTHIAN_SYS_DIR/sbin/regenerate_engines_db.sh" 2>&1 | grep -v '^DEBUG\|^INFO' | tail -5
  python3 /tmp/vxt_zyn_engines.py enable "$ZYN_URI"
fi
touch "$ZYNTHIAN_CONFIG_DIR/lv2.stamp"
rm -f /tmp/vxt_zyn_engines.py
ZYNEOF
  echo "    done; a running instance keeps the old code, use Reload in the processor options"
}

deploy_local() {
  local bundle="$1" sudo_cmd="" pkg_name
  echo "==> this dev Pi 5 (no ssh)"
  using_line "$bundle"
  echo "    plugin  -> $LOCAL_LV2_DIR/$BUNDLE_NAME"
  if [[ -d "$LOCAL_LV2_DIR" ]]; then
    [[ -w "$LOCAL_LV2_DIR" ]] || sudo_cmd="sudo"
  else
    [[ -w "$(dirname "$LOCAL_LV2_DIR")" ]] || sudo_cmd="sudo"
  fi
  [[ -z "$sudo_cmd" ]] || echo "    (needs sudo to write to $LOCAL_LV2_DIR)"
  # shellcheck disable=SC2086  # $sudo_cmd is empty or the single word "sudo", by design
  run $sudo_cmd mkdir -p "$LOCAL_LV2_DIR"
  # shellcheck disable=SC2086
  run $sudo_cmd rm -rf "$LOCAL_LV2_DIR/$BUNDLE_NAME"
  # shellcheck disable=SC2086
  run $sudo_cmd cp -R "$bundle" "$LOCAL_LV2_DIR/"
  echo "    installed $BUNDLE_NAME"

  # The zip and the cache are already here; only config.txt may be missing, and it is
  # what the plugin reads when no host exported VXT_PACKAGE.
  if [[ $DO_SUPPORT -eq 1 && -n "${VXT_PACKAGE:-}" && -f "${VXT_PACKAGE:-}" ]]; then
    if [[ -f "$LOCAL_SUPPORT_DIR/config.txt" ]]; then
      echo "    config  -> already there, left as it is"
    else
      pkg_name="$VXT_PACKAGE"
      echo "    config  -> $LOCAL_SUPPORT_DIR/config.txt"
      run mkdir -p "$LOCAL_SUPPORT_DIR"
      if [[ $DRY_RUN -eq 1 ]]; then
        echo "    would write: package = $pkg_name"
      else
        printf 'package = %s\n' "$pkg_name" > "$LOCAL_SUPPORT_DIR/config.txt"
      fi
    fi
  fi
  echo "    note: a host running here rescans its plugins only after its own restart"
}

for target in "${TARGETS[@]}"; do
  echo
  if ! bundle="$(products_for)"; then
    echo "==> $target"
    skip "$target" "no Pi 5 build found - run ./build-vxt.sh"
    continue
  fi
  case "$target" in
    pistomp)  ssh_target="$PISTOMP" ;;
    zynthian) ssh_target="$ZYNTHIAN" ;;
    local)    ssh_target="" ;;
  esac
  if [[ -n "$ssh_target" ]]; then
    if ! reachable "$ssh_target"; then
      echo "==> $target ($ssh_target)"
      skip "$target" "cannot reach $ssh_target (powered off, or no ssh key?)"
      continue
    fi
    if [[ $DRY_RUN -eq 0 ]]; then
      arch="$(device_arch "$ssh_target")"
      if [[ "$arch" != "$(uname -m)" ]]; then
        echo "==> $target ($ssh_target)"
        skip "$target" "it reports $arch and this build is $(uname -m)"
        continue
      fi
    fi
  fi
  case "$target" in
    pistomp)  deploy_pistomp  "$bundle" ;;
    zynthian) deploy_zynthian "$bundle" ;;
    local)    deploy_local    "$bundle" ;;
  esac
  DONE+=("$target")
done

echo
echo "==> Summary"
[[ ${#DONE[@]} -eq 0 ]] || printf '    deployed: %s\n' "${DONE[*]}"
if [[ ${#SKIPPED[@]} -gt 0 ]]; then
  echo "    skipped:"
  printf '      %s\n' "${SKIPPED[@]}"
  exit 1
fi
echo "    nothing skipped"
