#!/usr/bin/env bash
#
# Build VXT on a Raspberry Pi 5 (aarch64, Debian trixie).
#
# Phase 1 (now): the upstream project has no LV2 wrapper, so this builds the JACK
# standalone, `vxt-standalone`, which is what answers the only question that matters
# first: can a Pi 5 run the emulation at real time? See MY_CHANGES.md.
#
# Phase 2 (later, only if phase 1 keeps up): an LV2 around `vxt-engine`, plus the
# MOD GUI for the pi-Stomp and a Zynthian widget. Until then --zynthian and
# --pistomp send the standalone, which neither device can list as an engine.
#
# Usage:
#   ./build-lv2-pi.sh --deps          # apt packages (once)
#   ./build-lv2-pi.sh --rust          # rustup toolchain, trixie's rustc is too old (once)
#   JOBS=4 ./build-lv2-pi.sh          # build the standalone
#   JOBS=4 ./build-lv2-pi.sh --run    # build, then run it on JACK
#   JOBS=4 ./build-lv2-pi.sh --zynthian   # build, then send it to the Zynthian
#   JOBS=4 ./build-lv2-pi.sh --pistomp    # ... or to the pi-Stomp (--deploy for both)
#
# Environment:
#   JOBS        parallel cargo jobs (default 4)
#   CPU_TUNE    compiler tuning flags (default -mcpu=native; --no-tune clears it)
#   VXT_LTO     fat | thin | off. Default: thin below 8 GB of RAM, else fat.
#               Upstream's release profile is fat LTO with one codegen unit, which
#               is what the linker needs ~6 GB for on this tree.
#   VXT_PACKAGE path to the Roland OS zip, needed to run or deploy. Unset, the script
#               takes the first zip in ROM/ next to this script.
#   ZYNTHIAN    ssh target for --zynthian (default root@zynthian.local)
#   PISTOMP     ssh target for --pistomp  (default pistomp@pistomp.local)
#
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$REPO_DIR/crates/plugin"

JOBS="${JOBS:-4}"
CPU_TUNE="${CPU_TUNE--mcpu=native}"
DO_DEPS=0
DO_RUST=0
DO_CLEAN=0
DO_RUN=0
DO_DUMMY=0
DO_ZYN=0
DO_PISTOMP=0
MIN_RUST="1.97"
ZYNTHIAN="${ZYNTHIAN:-root@zynthian.local}"
ZYN_BIN_DIR="${ZYN_BIN_DIR:-/usr/local/bin}"
PISTOMP="${PISTOMP:-pistomp@pistomp.local}"
PISTOMP_BIN_DIR="${PISTOMP_BIN_DIR:-bin}"

RED=$'\033[31m'; GRN=$'\033[32m'; YEL=$'\033[33m'; BLD=$'\033[1m'; OFF=$'\033[0m'
say()  { printf '%s==>%s %s\n' "$BLD" "$OFF" "$*"; }
warn() { printf '%s==> %s%s\n' "$YEL" "$*" "$OFF" >&2; }
die()  { printf '%s==> %s%s\n' "$RED" "$*" "$OFF" >&2; exit 1; }

usage() {
	sed -n '3,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
	exit 0
}

while [ $# -gt 0 ]; do
	case "$1" in
		--deps)      DO_DEPS=1 ;;
		--rust)      DO_RUST=1 ;;
		--clean)     DO_CLEAN=1 ;;
		--run)       DO_RUN=1 ;;
		--dummy)     DO_RUN=1; DO_DUMMY=1 ;;
		--no-tune)   CPU_TUNE="" ;;
		--zynthian|--zyn) DO_ZYN=1 ;;
		--pistomp)   DO_PISTOMP=1 ;;
		--deploy)    DO_ZYN=1; DO_PISTOMP=1 ;;
		--x11)
			die "$1 belongs to the LV2 phase, which does not exist yet. See MY_CHANGES.md." ;;
		-h|--help)   usage ;;
		*)           die "unknown option: $1 (try --help)" ;;
	esac
	shift
done

# ---------------------------------------------------------------- environment

ARCH="$(uname -m)"
[ "$ARCH" = "aarch64" ] || warn "architecture is $ARCH, not aarch64: this script is written for the Pi 5."

MEM_KB="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
MEM_GB=$(( MEM_KB / 1024 / 1024 ))
SWAP_KB="$(awk '/^SwapTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
SWAP_GB=$(( SWAP_KB / 1024 / 1024 ))

# The Roland OS zip: VXT_PACKAGE wins, otherwise the first zip in ROM/ (git-ignored),
# which is where I keep it. It is Roland's and never goes in the repository.
if [ -z "${VXT_PACKAGE:-}" ]; then
	for _zip in "$REPO_DIR"/ROM/*.zip; do
		[ -f "$_zip" ] || continue
		VXT_PACKAGE="$_zip"
		export VXT_PACKAGE
		say "package: $VXT_PACKAGE"
		break
	done
fi

if [ -n "${VXT_LTO:-}" ]; then
	LTO="$VXT_LTO"
elif [ "$MEM_GB" -lt 8 ]; then
	LTO="thin"
else
	LTO="fat"
fi

# ------------------------------------------------------------------ apt deps

if [ "$DO_DEPS" = 1 ]; then
	say "installing build dependencies (the list the project's CI uses, plus a C++ toolchain for asmjit)"
	sudo apt-get update
	sudo apt-get install -y --no-install-recommends \
		build-essential pkg-config curl git \
		libasound2-dev libgl-dev libjack-dev \
		libx11-xcb-dev libxcb1-dev libxcb-dri2-0-dev libxcb-icccm4-dev libxcursor-dev \
		libxkbcommon-dev libxcb-shape0-dev libxcb-xfixes0-dev libwayland-dev
	say "dependencies installed"
fi

# ---------------------------------------------------------------------- rust

if [ "$DO_RUST" = 1 ]; then
	if command -v rustup >/dev/null 2>&1; then
		say "updating the rustup toolchain"
		rustup update stable
	else
		say "installing rustup (trixie's packaged rustc is older than $MIN_RUST)"
		curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
	fi
	# shellcheck disable=SC1091
	[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
fi

# shellcheck disable=SC1091
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
command -v cargo >/dev/null 2>&1 || die "no cargo on PATH. Run: ./build-lv2-pi.sh --rust"

RUSTV="$(rustc -V | awk '{print $2}')"
if [ "$(printf '%s\n%s\n' "$MIN_RUST" "$RUSTV" | sort -V | head -1)" != "$MIN_RUST" ]; then
	die "rustc $RUSTV is older than the $MIN_RUST this tree needs. Run: ./build-lv2-pi.sh --rust"
fi

# --------------------------------------------------------------------- build

say "VXT build"
printf '    repo      %s\n'    "$REPO_DIR"
printf '    commit    %s\n'    "$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
printf '    rustc     %s\n'    "$RUSTV"
printf '    jobs      %s\n'    "$JOBS"
printf '    tuning    %s\n'    "${CPU_TUNE:-<none>}"
printf '    lto       %s\n'    "$LTO"
printf '    memory    %s GB RAM, %s GB swap\n' "$MEM_GB" "$SWAP_GB"

if [ "$LTO" = "fat" ] && [ "$MEM_GB" -lt 8 ]; then
	warn "fat LTO on $MEM_GB GB: the linker may be OOM-killed. VXT_LTO=thin or JOBS=2 if it is."
fi
if [ "$MEM_GB" -lt 8 ] && [ "$SWAP_GB" -lt 2 ]; then
	warn "less than 2 GB of swap: raise it (/etc/dphys-swapfile, CONF_SWAPSIZE) before a long link."
fi

if [ -n "$CPU_TUNE" ]; then
	if ! echo 'int main(){return 0;}' | cc -x c $CPU_TUNE -o /dev/null - 2>/dev/null; then
		warn "the compiler rejects $CPU_TUNE, building untuned"
		CPU_TUNE=""
	fi
fi

cd "$PLUGIN_DIR"

if [ "$DO_CLEAN" = 1 ]; then
	say "cargo clean"
	cargo clean
fi

export CARGO_PROFILE_RELEASE_LTO="$LTO"
[ "$LTO" = "fat" ] || export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4
if [ -n "$CPU_TUNE" ]; then
	export CFLAGS="${CFLAGS:-} $CPU_TUNE"
	export CXXFLAGS="${CXXFLAGS:-} $CPU_TUNE"
	export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
fi

say "building vxt-standalone (first build pulls the crates and compiles Cranelift and asmjit: expect a long one)"
START="$(date +%s)"
cargo build --release -j "$JOBS" --bin vxt-standalone
ELAPSED=$(( $(date +%s) - START ))

BIN="$PLUGIN_DIR/target/release/vxt-standalone"
[ -x "$BIN" ] || die "the build finished but $BIN is missing"

printf '%s==>%s built in %dm %02ds: %s\n' "$GRN" "$OFF" $(( ELAPSED / 60 )) $(( ELAPSED % 60 )) "$BIN"

# -------------------------------------------------------------------- deploy
#
# There is no LV2 yet, so both devices get the standalone. Each runs JACK already,
# which is enough to run it and read its speed. Neither can list it as an engine:
# the Zynthian's engine list and the pi-Stomp's MOD-UI both need the LV2 of phase 2.

# deploy_standalone <ssh target> <remote dir> <display name> <display hint>
deploy_standalone() {
	local target="$1" dir="$2" name="$3" hint="$4"
	local arch missing pkg_name run_path

	say "sending the standalone to $name ($target)"
	ssh -o ConnectTimeout=10 "$target" true || die "cannot reach $target over ssh"

	arch="$(ssh "$target" uname -m)"
	[ "$arch" = "$ARCH" ] || die "$name is $arch and this build is $ARCH"

	ssh "$target" "mkdir -p '$dir'"
	scp -q "$BIN" "$target:$dir/vxt-standalone"
	ssh "$target" "chmod +x '$dir/vxt-standalone'"

	case "$dir" in
		/*) run_path="$dir/vxt-standalone" ;;
		*)  run_path="~/$dir/vxt-standalone" ;;
	esac
	say "installed $run_path on $name"

	missing="$(ssh "$target" "ldd '$dir/vxt-standalone' 2>/dev/null | grep 'not found' || true")"
	if [ -n "$missing" ]; then
		warn "$name is missing shared libraries:"
		printf '%s\n' "$missing" >&2
		warn "install them there, for example: apt install libjack-jackd2-0 libgl1 libxcb1 libxkbcommon0"
	else
		say "every shared library it needs is present on $name"
	fi

	# The package, and the config file that points at it, so the binary finds it there too.
	if [ -n "${VXT_PACKAGE:-}" ] && [ -f "$VXT_PACKAGE" ]; then
		pkg_name="$(basename "$VXT_PACKAGE")"
		say "copying $pkg_name to $name and writing its config.txt"
		scp -q "$VXT_PACKAGE" "$target:$pkg_name"
		ssh "$target" "mkdir -p \"\$HOME/.local/share/VXT Emulator\" && printf 'package = %s\n' \"\$HOME/$pkg_name\" > \"\$HOME/.local/share/VXT Emulator/config.txt\""
	else
		warn "VXT_PACKAGE is not set, so the Roland zip was not copied; $name needs its own copy."
	fi

	# A boot snapshot costs minutes to make; copy this machine's if it has one.
	LOCAL_CACHE="${XDG_DATA_HOME:-$HOME/.local/share}/VXT Emulator/cache"
	if [ -d "$LOCAL_CACHE" ] && [ -n "$(ls -A "$LOCAL_CACHE" 2>/dev/null)" ]; then
		if command -v rsync >/dev/null 2>&1; then
			say "copying the boot snapshot cache, so $name skips the cold boot"
			ssh "$target" "mkdir -p \"\$HOME/.local/share/VXT Emulator/cache\""
			rsync -a "$LOCAL_CACHE/" "$target:'.local/share/VXT Emulator/cache/'"
		else
			warn "no rsync here, so the snapshot cache was not copied ($name will boot the OS once itself)"
		fi
	fi

	cat <<EOF

On $name, with JACK already running:

  ssh $target 'bash -lc "$hint $run_path --backend jack"'

Connect its outputs in the patchbay, then read the speed and the dropout count off
the status strip once it says READY.

EOF
}

if [ "$DO_ZYN" = 1 ] || [ "$DO_PISTOMP" = 1 ]; then
	[ -z "$CPU_TUNE" ] || say "built with $CPU_TUNE: fine between Pi 5s, not for a Pi 4 (--no-tune for that)"
fi

# :1 is the Zynthian's VNC X server, the one its plugins' native GUIs already use.
[ "$DO_ZYN" = 1 ] && deploy_standalone "$ZYNTHIAN" "$ZYN_BIN_DIR" "the Zynthian" "DISPLAY=:1"

# The pi-Stomp runs MOD-UI headless, so the window needs a display: :0 if one is
# running, otherwise ssh -X from here, or start a VNC server there.
[ "$DO_PISTOMP" = 1 ] && deploy_standalone "$PISTOMP" "$PISTOMP_BIN_DIR" "the pi-Stomp" "DISPLAY=:0"

# ----------------------------------------------------------------------- run

if [ "$DO_RUN" = 1 ]; then
	if [ "$DO_DUMMY" = 0 ] && [ -z "${VXT_PACKAGE:-}" ] && [ ! -f "$HOME/.config/VXT Emulator/config.txt" ]; then
		warn "VXT_PACKAGE is not set. Point it at your Roland OS zip, for example:"
		warn "  VXT_PACKAGE=\$HOME/VSYNTHXTv202.zip $0 --run"
	fi
	BACKEND="jack"
	[ "$DO_DUMMY" = 1 ] && BACKEND="dummy"
	say "starting vxt-standalone on the $BACKEND backend"
	say "the first boot of the OS has no snapshot yet and takes minutes on a Pi; later starts load the cache"
	say "watch the status strip: READY shows the speed and the dropout count. Below 1.0x it cannot keep up."
	exec "$BIN" --backend "$BACKEND" ${VXT_STANDALONE_ARGS:-}
fi

cat <<EOF

Next:

  VXT_PACKAGE=\$HOME/VSYNTHXTv202.zip $0 --run
  $BIN --help

EOF
