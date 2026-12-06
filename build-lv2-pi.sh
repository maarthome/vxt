#!/usr/bin/env bash
#
# Build VXT on a Raspberry Pi 5 (aarch64, Debian trixie).
#
# Phase 1 (now): the upstream project has no LV2 wrapper, so this builds the JACK
# standalone, `vxt-standalone`, which is what answers the only question that matters
# first: can a Pi 5 run the emulation at real time? See MY_CHANGES.md.
#
# Phase 2 (later, only if phase 1 keeps up): an LV2 around `vxt-engine`, plus the
# MOD GUI for the pi-Stomp and a Zynthian widget. The --deploy/--zynthian flags are
# reserved for that and refuse politely until then.
#
# Usage:
#   ./build-lv2-pi.sh --deps          # apt packages (once)
#   ./build-lv2-pi.sh --rust          # rustup toolchain, trixie's rustc is too old (once)
#   JOBS=4 ./build-lv2-pi.sh          # build the standalone
#   JOBS=4 ./build-lv2-pi.sh --run    # build, then run it on JACK
#
# Environment:
#   JOBS        parallel cargo jobs (default 4)
#   CPU_TUNE    compiler tuning flags (default -mcpu=native; --no-tune clears it)
#   VXT_LTO     fat | thin | off. Default: thin below 8 GB of RAM, else fat.
#               Upstream's release profile is fat LTO with one codegen unit, which
#               is what the linker needs ~6 GB for on this tree.
#   VXT_PACKAGE path to your Roland OS zip (VSYNTHXTv202.zip), needed only to run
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
MIN_RUST="1.97"

RED=$'\033[31m'; GRN=$'\033[32m'; YEL=$'\033[33m'; BLD=$'\033[1m'; OFF=$'\033[0m'
say()  { printf '%s==>%s %s\n' "$BLD" "$OFF" "$*"; }
warn() { printf '%s==> %s%s\n' "$YEL" "$*" "$OFF" >&2; }
die()  { printf '%s==> %s%s\n' "$RED" "$*" "$OFF" >&2; exit 1; }

usage() {
	sed -n '3,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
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
		--deploy|--pistomp|--zynthian|--zyn-enable|--x11)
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
