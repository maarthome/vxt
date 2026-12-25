#!/usr/bin/env bash
# Build VXT (the Roland V-Synth XT emulator) as an LV2 for the Raspberry Pi devices.
# Build only - nothing is copied to a device here; deploy-vxt.sh does that.
#
# Usage (run from anywhere):
#   ./build-vxt.sh                update the checkout and build for the Pi 5 (cortex-a76)
#   ./build-vxt.sh --ui           ... with the X11 editor window as well (a much longer build)
#   ./build-vxt.sh --pi4          build for the Pi 4 (cortex-a72) instead
#   ./build-vxt.sh --pi5 --pi4    build both in one run
#   ./build-vxt.sh -?             this help
#
# Options:
#   --pi5            build for the Pi 5 (cortex-a76): pi-Stomp, Zynthian, dev Pi. The default.
#   --pi4            build for the Pi 4 (cortex-a72). No VXT device is a Pi 4 - the emulator
#                    only just keeps up on a Pi 5 - so this is for a Pi 4 of your own.
#   --generic        build untuned aarch64 code that runs on any 64-bit Pi
#   --ui             build the LV2 with the X11 editor (nih-plug, egui and baseview too)
#   --standalone     also build upstream's JACK standalone binary
#   --no-lv2         skip the LV2 (use together with --standalone)
#   --no-update      skip the git pull
#   --clean          remove this tuning's build folder first
#   --deps           apt-install the build dependencies
#   --rust           install or update the rustup toolchain (trixie's rustc is too old)
#   --no-swap        don't create the temporary swap file
#   -?, -h, --help   this help
#
# Environment:
#   JOBS=4           parallel cargo jobs (default: all cores)
#   SWAP_GB=6        size of the temporary swap file (default 6)
#   VXT_LTO=thin     fat | thin | off. Default: thin below 8 GB of RAM, else fat.
#
# Build folders, one per tuning, so two tunings never overwrite each other:
#   Pi 5      target-a76/release       bundle in dist-lv2-a76/VXT.lv2
#   Pi 4      target-a72/release       bundle in dist-lv2-a72/VXT.lv2
#   generic   target-generic/release   bundle in dist-lv2-generic/VXT.lv2
#
# Cargo prints its own progress bar and names each crate as it compiles it. The first
# build of a tuning compiles Cranelift and asmjit and takes a long time; later ones
# only redo what changed.
#
# A temporary swap file is created for the build and always removed again when the
# script ends (also on error or Ctrl+C). Needs sudo. The linker is where a 3 GB Pi
# runs out of memory, and a fat LTO link is the worst of it.

set -euo pipefail

BRANCH="My_Changes"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LV2_DIR="$REPO_DIR/crates/lv2"
PLUGIN_DIR="$REPO_DIR/crates/plugin"
BUNDLE_SRC="$LV2_DIR/bundle"
BUNDLE_NAME="VXT.lv2"
PLUGIN_URI="https://github.com/maarthome/vxt#lv2"
MIN_RUST="1.97"

JOBS="${JOBS:-$(nproc)}"
SWAP_GB="${SWAP_GB:-6}"
SWAP_FILE="/var/swap-vxt-build"
SWAP_ACTIVE=0

DO_UPDATE=1
DO_CLEAN=0
DO_DEPS=0
DO_RUST=0
DO_SWAP=1
BUILD_LV2=1
BUILD_STANDALONE=0
BUILD_UI=0
TUNINGS=()

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  arg="$1"; shift
  case "$arg" in
    --pi5)        TUNINGS+=(a76) ;;
    --pi4)        TUNINGS+=(a72) ;;
    --generic)    TUNINGS+=(generic) ;;
    --ui)         BUILD_UI=1 ;;
    --standalone) BUILD_STANDALONE=1 ;;
    --no-lv2)     BUILD_LV2=0 ;;
    --no-update)  DO_UPDATE=0 ;;
    --clean)      DO_CLEAN=1 ;;
    --deps)       DO_DEPS=1 ;;
    --rust)       DO_RUST=1 ;;
    --no-swap)    DO_SWAP=0 ;;
    '-?'|-h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; echo "Try: $(basename "$0") -?" >&2; exit 1 ;;
  esac
done

[[ ${#TUNINGS[@]} -gt 0 ]] || TUNINGS=(a76)
[[ $BUILD_LV2 -eq 1 || $BUILD_STANDALONE -eq 1 ]] || { echo "--no-lv2 without --standalone leaves nothing to build." >&2; exit 1; }

cpu_of()      { case "$1" in a76) echo cortex-a76 ;; a72) echo cortex-a72 ;; *) echo "" ;; esac; }
targetdir_of() { echo "$REPO_DIR/target-$1"; }
distdir_of()   { echo "$REPO_DIR/dist-lv2-$1"; }
device_of()   { case "$1" in a76) echo "pi-Stomp, Zynthian, dev Pi" ;; a72) echo "a Pi 4 of your own" ;; *) echo "any 64-bit Pi" ;; esac; }

cd "$REPO_DIR"

ARCH="$(uname -m)"
[[ "$ARCH" == "aarch64" ]] || echo "WARNING: this machine is $ARCH, not aarch64; these builds are for the Pi." >&2

MEM_GB=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0) / 1024 / 1024 ))
if [[ -n "${VXT_LTO:-}" ]]; then
  LTO="$VXT_LTO"
elif (( MEM_GB < 8 )); then
  LTO="thin"
else
  LTO="fat"
fi

# --------------------------------------------------------------------- deps

if [[ $DO_DEPS -eq 1 ]]; then
  echo "==> Installing build dependencies (the list the project's CI uses, plus a C++ toolchain for asmjit)"
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    build-essential pkg-config curl git rsync \
    libasound2-dev libgl-dev libjack-dev \
    libx11-xcb-dev libxcb1-dev libxcb-dri2-0-dev libxcb-icccm4-dev libxcursor-dev \
    libxkbcommon-dev libxcb-shape0-dev libxcb-xfixes0-dev libwayland-dev
fi

# --------------------------------------------------------------------- rust

if [[ $DO_RUST -eq 1 ]]; then
  if command -v rustup >/dev/null 2>&1; then
    echo "==> Updating the rustup toolchain"
    rustup update stable
  else
    echo "==> Installing rustup (trixie's packaged rustc is older than $MIN_RUST)"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  fi
fi

# shellcheck disable=SC1091
[[ -f "$HOME/.cargo/env" ]] && . "$HOME/.cargo/env"
command -v cargo >/dev/null 2>&1 || { echo "No cargo on PATH. Run: ./build-vxt.sh --rust" >&2; exit 1; }
RUSTV="$(rustc -V | awk '{print $2}')"
if [[ "$(printf '%s\n%s\n' "$MIN_RUST" "$RUSTV" | sort -V | head -1)" != "$MIN_RUST" ]]; then
  echo "rustc $RUSTV is older than the $MIN_RUST this tree needs. Run: ./build-vxt.sh --rust" >&2
  exit 1
fi

# -------------------------------------------------------------------- update

if [[ $DO_UPDATE -eq 1 ]]; then
  echo "==> Updating local checkout ($BRANCH)"
  if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "Local uncommitted changes found; stashing them first."
    git stash push -m "build-vxt autostash $(date +%F_%T)"
  fi
  git fetch origin
  git checkout "$BRANCH"
  git pull --ff-only origin "$BRANCH"
  if [[ -f .gitmodules ]]; then
    echo "==> Updating submodules"
    git submodule sync --recursive
    git submodule update --init --recursive
  fi
fi

# ---------------------------------------------------------------------- swap

remove_swap() {
  [[ $SWAP_ACTIVE -eq 1 ]] || return 0
  SWAP_ACTIVE=0
  echo "==> Removing the temporary swap file"
  sudo swapoff "$SWAP_FILE" 2>/dev/null || true
  sudo rm -f "$SWAP_FILE"
}

make_swap() {
  [[ $DO_SWAP -eq 1 ]] || return 0
  grep -qx "$SWAP_FILE" < <(swapon --show=NAME --noheadings 2>/dev/null) && return 0
  sudo rm -f "$SWAP_FILE"

  local free_gb fits
  free_gb=$(( $(df --output=avail -k "$(dirname "$SWAP_FILE")" | tail -1) / 1024 / 1024 ))
  # Keep 2 GB of the card free. If the asked-for size does not fit, use what does
  # rather than refusing: a smaller swap still helps the link, and the build is the
  # point of the run. Below 2 GB there is nothing worth making.
  if (( free_gb < SWAP_GB + 2 )); then
    fits=$(( free_gb - 2 ))
    if (( fits < 2 )); then
      echo "Only ${free_gb} GB free on $(dirname "$SWAP_FILE"): not enough for a swap file worth making." >&2
      echo "Free some space, or use --no-swap and accept that the link may be OOM-killed." >&2
      exit 1
    fi
    echo "==> ${free_gb} GB free, so making a ${fits} GB swap file instead of ${SWAP_GB} GB"
    SWAP_GB="$fits"
  fi

  echo "==> Creating temporary ${SWAP_GB} GB swap file $SWAP_FILE"
  trap remove_swap EXIT
  trap "exit 130" INT TERM
  if ! sudo fallocate -l "${SWAP_GB}G" "$SWAP_FILE" 2>/dev/null; then
    sudo dd if=/dev/zero of="$SWAP_FILE" bs=1M count=$(( SWAP_GB * 1024 )) status=progress
  fi
  sudo chmod 600 "$SWAP_FILE"
  sudo mkswap "$SWAP_FILE" >/dev/null
  sudo swapon "$SWAP_FILE"
  SWAP_ACTIVE=1
  free -h
}

# --------------------------------------------------------------------- build

build_one() {
  local tuning="$1"
  local target_dir dist_dir bundle cpu cpu_flags="" rust_flags="" so bin start elapsed
  target_dir="$(targetdir_of "$tuning")"
  dist_dir="$(distdir_of "$tuning")"
  bundle="$dist_dir/$BUNDLE_NAME"
  cpu="$(cpu_of "$tuning")"

  if [[ -n "$cpu" ]]; then
    cpu_flags="-mcpu=$cpu"
    # asmjit and the other C/C++ bits are built by cc; check it takes the flag before using it
    if ! echo 'int main(){return 0;}' | cc -x c "$cpu_flags" -o /dev/null - 2>/dev/null; then
      echo "    the compiler rejects $cpu_flags, building this tuning untuned"
      cpu_flags=""
    else
      rust_flags="-C target-cpu=$cpu"
    fi
  fi

  echo
  echo "==> Building for $tuning (${cpu:-untuned}) - $(device_of "$tuning")"
  echo "    commit      $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
  echo "    rustc       $RUSTV"
  echo "    jobs        $JOBS"
  echo "    tuning      ${cpu_flags:-<none>}"
  echo "    lto         $LTO"
  echo "    editor      $([[ $BUILD_UI -eq 1 ]] && echo 'X11 (--ui)' || echo 'none, MOD GUI only')"
  echo "    memory      ${MEM_GB} GB RAM"
  echo "    target dir  $target_dir"

  if [[ $DO_CLEAN -eq 1 ]]; then
    echo "    removing $target_dir and $dist_dir"
    rm -rf "$target_dir" "$dist_dir"
  fi

  start="$(date +%s)"

  # Each tuning gets its own target folder: cargo would otherwise rebuild the whole tree
  # every time the flags change, and the two sets of objects would overwrite each other.
  # The settings go on the cargo call itself, not into this shell, so building two
  # tunings in one run cannot carry one tuning's flags into the other.
  local -a cargo_env=(
    "CARGO_TARGET_DIR=$target_dir"
    "CARGO_PROFILE_RELEASE_LTO=$LTO"
  )
  [[ "$LTO" == "fat" ]] || cargo_env+=("CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4")
  if [[ -n "$cpu_flags" ]]; then
    cargo_env+=(
      "CFLAGS=${CFLAGS:-} $cpu_flags"
      "CXXFLAGS=${CXXFLAGS:-} $cpu_flags"
      "RUSTFLAGS=${RUSTFLAGS:-} $rust_flags"
    )
  fi

  so="$target_dir/release/libvxt_lv2.so"
  bin="$target_dir/release/vxt-standalone"

  if [[ $BUILD_LV2 -eq 1 ]]; then
    if [[ $BUILD_UI -eq 1 ]]; then
      echo "    compiling the LV2 with the X11 editor (nih-plug, egui and baseview as well)"
      ( cd "$LV2_DIR" && env "${cargo_env[@]}" cargo build --release -j "$JOBS" --features ui )
    else
      echo "    compiling the LV2"
      ( cd "$LV2_DIR" && env "${cargo_env[@]}" cargo build --release -j "$JOBS" )
    fi
    [[ -f "$so" ]] || { echo "the build finished but $so is missing" >&2; exit 1; }

    # Assemble the bundle: the shared object next to the Turtle files and the MOD GUI.
    rm -rf "$bundle"
    mkdir -p "$bundle"
    cp "$so" "$bundle/vxt_lv2.so"
    cp "$BUNDLE_SRC/manifest.ttl" "$BUNDLE_SRC/vxt.ttl" "$bundle/"
    # The MOD GUI: the pi-Stomp's MOD-UI reads it, other hosts ignore it.
    cp -R "$BUNDLE_SRC/modgui" "$bundle/"
    # Only declare the X11 editor when it was actually built into the binary.
    if [[ $BUILD_UI -eq 1 ]]; then
      cp "$BUNDLE_SRC/ui.ttl" "$bundle/"
      printf '\n<%s> <http://www.w3.org/2000/01/rdf-schema#seeAlso> <ui.ttl> .\n' "$PLUGIN_URI" >> "$bundle/manifest.ttl"
      echo "    the bundle declares the X11 editor"
    fi
    # What deploy-vxt.sh prints when it picks this bundle up.
    {
      echo "tuning=$tuning"
      echo "cpu=${cpu:-generic}"
      echo "ui=$BUILD_UI"
      echo "commit=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
      echo "built=$(date -Is)"
    } > "$dist_dir/.built-with"
    echo "    bundle $bundle"
    if command -v lv2ls >/dev/null 2>&1 && grep -q "maarthome/vxt" < <(LV2_PATH="$dist_dir" lv2ls 2>/dev/null); then
      echo "    lilv reads the bundle and finds the plugin"
    fi
  fi

  if [[ $BUILD_STANDALONE -eq 1 ]]; then
    echo "    compiling vxt-standalone (upstream's JACK build)"
    ( cd "$PLUGIN_DIR" && env "${cargo_env[@]}" cargo build --release -j "$JOBS" --bin vxt-standalone )
    [[ -x "$bin" ]] || { echo "the build finished but $bin is missing" >&2; exit 1; }
    echo "    binary $bin"
  fi

  elapsed=$(( $(date +%s) - start ))
  printf '    built in %dm %02ds\n' $(( elapsed / 60 )) $(( elapsed % 60 ))
}

if (( MEM_GB < 8 )) && [[ "$LTO" == "fat" ]]; then
  echo "WARNING: fat LTO on ${MEM_GB} GB: the linker may be OOM-killed. VXT_LTO=thin or JOBS=2 if it is." >&2
fi

make_swap

for tuning in "${TUNINGS[@]}"; do
  build_one "$tuning"
done

echo
echo "==> Summary"
for tuning in "${TUNINGS[@]}"; do
  if [[ -d "$(distdir_of "$tuning")/$BUNDLE_NAME" ]]; then
    printf '    %-8s %s\n' "$tuning" "$(distdir_of "$tuning")/$BUNDLE_NAME"
  fi
done
echo
echo "    Install it with ./deploy-vxt.sh (every device), or --pistomp, --zynthian, --local."
echo
echo "    Watch the plugin's speed output: it is the emulator's throughput against the"
echo "    hardware's 240 MHz CPU. At or below 1.0 the Pi cannot out-run the synth it is"
echo "    emulating. dropouts counts the gaps the host heard, and status goes 0 starting,"
echo "    1 booting, 2 loading, 3 ready, 4 failed, 5 compiling (the code cache filling"
echo "    after an update; the boot output carries its percentage too)."
