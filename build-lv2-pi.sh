#!/usr/bin/env bash
#
# Build VXT on a Raspberry Pi 5 (aarch64, Debian trixie) and install it on the Zynthian
# and the pi-Stomp.
#
# Default build is the LV2 instrument (crates/lv2), which is this fork's own work: upstream
# ships VST3, CLAP and an Audio Unit through nih-plug, which has no LV2 target. The JACK
# standalone upstream does build is still available with --standalone.
#
# Usage:
#   ./build-lv2-pi.sh --deps              # apt packages (once)
#   ./build-lv2-pi.sh --rust              # rustup toolchain, trixie's rustc is too old (once)
#   JOBS=4 ./build-lv2-pi.sh              # build the LV2
#   JOBS=4 ./build-lv2-pi.sh --deploy     # build it and install on both devices
#   JOBS=4 ./build-lv2-pi.sh --zynthian   # ... the Zynthian only
#   JOBS=4 ./build-lv2-pi.sh --pistomp    # ... the pi-Stomp only
#   JOBS=4 ./build-lv2-pi.sh --ui         # with the X11 editor (nih-plug + egui: a long build)
#   JOBS=4 ./build-lv2-pi.sh --standalone --run   # upstream's JACK standalone, run here
#
# Environment:
#   JOBS        parallel cargo jobs (default 4)
#   CPU_TUNE    compiler tuning flags (default -mcpu=native; --no-tune clears it)
#   VXT_LTO     fat | thin | off. Default: thin below 8 GB of RAM, else fat.
#   VXT_PACKAGE path to the Roland OS zip. Unset, the script takes the first zip in ROM/.
#   ZYNTHIAN    ssh target for --zynthian (default root@zynthian.local)
#   PISTOMP     ssh target for --pistomp  (default pistomp@pistomp.local)
#
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$REPO_DIR/crates/plugin"
LV2_DIR="$REPO_DIR/crates/lv2"
BUNDLE_SRC="$REPO_DIR/crates/lv2/bundle"
BUNDLE_NAME="VXT.lv2"
STAGE_DIR="$REPO_DIR/target/$BUNDLE_NAME"

JOBS="${JOBS:-4}"
CPU_TUNE="${CPU_TUNE--mcpu=native}"
DO_DEPS=0
DO_RUST=0
DO_CLEAN=0
DO_RUN=0
DO_DUMMY=0
DO_ZYN=0
DO_PISTOMP=0
BUILD_LV2=1
BUILD_STANDALONE=0
BUILD_UI=0
MIN_RUST="1.97"
ZYNTHIAN="${ZYNTHIAN:-root@zynthian.local}"
ZYN_LV2_DIR="${ZYN_LV2_DIR:-/usr/local/lib/lv2}"
ZYN_BIN_DIR="${ZYN_BIN_DIR:-/usr/local/bin}"
PISTOMP="${PISTOMP:-pistomp@pistomp.local}"
PISTOMP_LV2_DIR="${PISTOMP_LV2_DIR:-.lv2}"
PISTOMP_BIN_DIR="${PISTOMP_BIN_DIR:-bin}"

RED=$'\033[31m'; GRN=$'\033[32m'; YEL=$'\033[33m'; BLD=$'\033[1m'; OFF=$'\033[0m'
say()  { printf '%s==>%s %s\n' "$BLD" "$OFF" "$*"; }
warn() { printf '%s==> %s%s\n' "$YEL" "$*" "$OFF" >&2; }
die()  { printf '%s==> %s%s\n' "$RED" "$*" "$OFF" >&2; exit 1; }

usage() {
	sed -n '3,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
	exit 0
}

while [ $# -gt 0 ]; do
	case "$1" in
		--deps)       DO_DEPS=1 ;;
		--rust)       DO_RUST=1 ;;
		--clean)      DO_CLEAN=1 ;;
		--run)        DO_RUN=1; BUILD_STANDALONE=1 ;;
		--dummy)      DO_RUN=1; DO_DUMMY=1; BUILD_STANDALONE=1 ;;
		--standalone) BUILD_STANDALONE=1 ;;
		--ui)         BUILD_UI=1 ;;
		--lv2-only)   BUILD_STANDALONE=0 ;;
		--no-lv2)     BUILD_LV2=0 ;;
		--no-tune)    CPU_TUNE="" ;;
		--zynthian|--zyn) DO_ZYN=1 ;;
		--pistomp)    DO_PISTOMP=1 ;;
		--deploy)     DO_ZYN=1; DO_PISTOMP=1 ;;
		-h|--help)    usage ;;
		*)            die "unknown option: $1 (try --help)" ;;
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
		build-essential pkg-config curl git rsync \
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
printf '    targets   %s\n'    "$([ "$BUILD_LV2" = 1 ] && printf 'lv2 '; [ "$BUILD_STANDALONE" = 1 ] && printf 'standalone'; echo)"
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

# The root workspace's release profile has no LTO of its own; the plugin workspace asks for
# fat. Both are set here instead, so a 4 GB Pi can fall back to thin.
export CARGO_PROFILE_RELEASE_LTO="$LTO"
[ "$LTO" = "fat" ] || export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4
if [ -n "$CPU_TUNE" ]; then
	export CFLAGS="${CFLAGS:-} $CPU_TUNE"
	export CXXFLAGS="${CXXFLAGS:-} $CPU_TUNE"
	export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
fi

SO="$LV2_DIR/target/release/libvxt_lv2.so"
BIN="$PLUGIN_DIR/target/release/vxt-standalone"
START="$(date +%s)"

if [ "$DO_CLEAN" = 1 ]; then
	say "cargo clean"
	( cd "$LV2_DIR" && cargo clean )
	( cd "$PLUGIN_DIR" && cargo clean )
fi

if [ "$BUILD_LV2" = 1 ]; then
	if [ "$BUILD_UI" = 1 ]; then
		say "building the LV2 with the X11 editor (nih-plug, egui and baseview as well: a long one)"
		( cd "$LV2_DIR" && cargo build --release -j "$JOBS" --features ui )
	else
		say "building the LV2 (first build compiles Cranelift and asmjit: expect a long one)"
		( cd "$LV2_DIR" && cargo build --release -j "$JOBS" )
	fi
	[ -f "$SO" ] || die "the build finished but $SO is missing"

	# Assemble the bundle: the shared object next to the two Turtle files.
	rm -rf "$STAGE_DIR"
	mkdir -p "$STAGE_DIR"
	cp "$SO" "$STAGE_DIR/vxt_lv2.so"
	cp "$BUNDLE_SRC/manifest.ttl" "$BUNDLE_SRC/vxt.ttl" "$STAGE_DIR/"
	# The MOD GUI: the pi-Stomp's MOD-UI reads it, other hosts ignore it.
	cp -r "$BUNDLE_SRC/modgui" "$STAGE_DIR/"
	# The X11 editor is only declared when it was actually built into the binary.
	if [ "$BUILD_UI" = 1 ]; then
		cp "$BUNDLE_SRC/ui.ttl" "$STAGE_DIR/"
		printf '\n<https://github.com/maarthome/vxt#lv2> <http://www.w3.org/2000/01/rdf-schema#seeAlso> <ui.ttl> .\n' >> "$STAGE_DIR/manifest.ttl"
		say "the bundle declares the X11 editor"
	fi
	say "bundle $STAGE_DIR"
	command -v lv2ls >/dev/null 2>&1 && LV2_PATH="$REPO_DIR/target" lv2ls 2>/dev/null | grep -q "maarthome/vxt" \
		&& say "lilv reads the bundle and finds the plugin"
fi

if [ "$BUILD_STANDALONE" = 1 ]; then
	say "building vxt-standalone"
	( cd "$PLUGIN_DIR" && cargo build --release -j "$JOBS" --bin vxt-standalone )
	[ -x "$BIN" ] || die "the build finished but $BIN is missing"
	say "binary $BIN"
fi

ELAPSED=$(( $(date +%s) - START ))
printf '%s==>%s built in %dm %02ds\n' "$GRN" "$OFF" $(( ELAPSED / 60 )) $(( ELAPSED % 60 ))

# -------------------------------------------------------------------- deploy

# The package and the snapshot cache the plugin needs on the device. The LV2 runs inside the
# host's process, which exports no environment of its own, so the path has to be on disk
# there: ~/.local/share/VXT Emulator/config.txt, the same place the nih-plug build uses.
deploy_support() {
	local target="$1" name="$2" pkg_name local_cache

	if [ -n "${VXT_PACKAGE:-}" ] && [ -f "$VXT_PACKAGE" ]; then
		pkg_name="$(basename "$VXT_PACKAGE")"
		say "copying $pkg_name to $name and writing its config.txt"
		scp -q "$VXT_PACKAGE" "$target:$pkg_name"
		ssh "$target" "mkdir -p \"\$HOME/.local/share/VXT Emulator\" && printf 'package = %s\n' \"\$HOME/$pkg_name\" > \"\$HOME/.local/share/VXT Emulator/config.txt\""
	else
		warn "VXT_PACKAGE is not set and ROM/ holds no zip, so $name has no OS package: the plugin will load and stay silent."
	fi

	local_cache="${XDG_DATA_HOME:-$HOME/.local/share}/VXT Emulator/cache"
	if [ -d "$local_cache" ] && [ -n "$(ls -A "$local_cache" 2>/dev/null)" ]; then
		if command -v rsync >/dev/null 2>&1; then
			say "copying the boot snapshot cache, so $name skips the cold boot"
			ssh "$target" "mkdir -p \"\$HOME/.local/share/VXT Emulator/cache\""
			rsync -a "$local_cache/" "$target:'.local/share/VXT Emulator/cache/'"
		else
			warn "no rsync here, so the snapshot cache was not copied ($name boots the OS once itself)"
		fi
	fi
}

# deploy_lv2 <ssh target> <lv2 dir> <display name>
deploy_lv2() {
	local target="$1" dir="$2" name="$3" arch missing

	say "installing $BUNDLE_NAME on $name ($target:$dir)"
	ssh -o ConnectTimeout=10 "$target" true || die "cannot reach $target over ssh"
	arch="$(ssh "$target" uname -m)"
	[ "$arch" = "$ARCH" ] || die "$name is $arch and this build is $ARCH"

	ssh "$target" "mkdir -p '$dir'"
	if command -v rsync >/dev/null 2>&1; then
		# No quotes around the remote path: it has no spaces, and quoting it would make an
		# absolute path relative to the remote home.
		rsync -a --delete "$STAGE_DIR/" "$target:$dir/$BUNDLE_NAME/"
	else
		ssh "$target" "rm -rf '$dir/$BUNDLE_NAME'"
		scp -qr "$STAGE_DIR" "$target:$dir/"
	fi

	missing="$(ssh "$target" "ldd '$dir/$BUNDLE_NAME/vxt_lv2.so' 2>/dev/null | grep 'not found' || true")"
	if [ -n "$missing" ]; then
		warn "$name is missing shared libraries:"
		printf '%s\n' "$missing" >&2
	else
		say "every shared library it needs is present on $name"
	fi

	deploy_support "$target" "$name"
}

if [ "$DO_ZYN" = 1 ] || [ "$DO_PISTOMP" = 1 ]; then
	[ -z "$CPU_TUNE" ] || say "built with $CPU_TUNE: fine between Pi 5s, not for a Pi 4 (--no-tune for that)"
fi

if [ "$DO_ZYN" = 1 ]; then
	[ "$BUILD_LV2" = 1 ] && deploy_lv2 "$ZYNTHIAN" "$ZYN_LV2_DIR" "the Zynthian"
	if [ "$BUILD_STANDALONE" = 1 ]; then
		ssh "$ZYNTHIAN" "mkdir -p '$ZYN_BIN_DIR'"
		scp -q "$BIN" "$ZYNTHIAN:$ZYN_BIN_DIR/vxt-standalone"
		ssh "$ZYNTHIAN" "chmod +x '$ZYN_BIN_DIR/vxt-standalone'"
		say "installed $ZYN_BIN_DIR/vxt-standalone on the Zynthian"
	fi
	cat <<EOF

The Zynthian keeps the type it gave a plugin the first time it saw it, so a new plugin has to
be scanned before it shows up as a MIDI Synth:

  ssh $ZYNTHIAN 'cd /zynthian/zynthian-ui && ZYNTHIAN_CONFIG_DIR=/zynthian/config ZYNTHIAN_SYS_DIR=/zynthian/zynthian-sys python3 zyngine/zynthian_lv2.py engines'
  ssh $ZYNTHIAN 'systemctl restart zynthian'

EOF
fi

if [ "$DO_PISTOMP" = 1 ]; then
	[ "$BUILD_LV2" = 1 ] && deploy_lv2 "$PISTOMP" "$PISTOMP_LV2_DIR" "the pi-Stomp"
	if [ "$BUILD_STANDALONE" = 1 ]; then
		ssh "$PISTOMP" "mkdir -p '$PISTOMP_BIN_DIR'"
		scp -q "$BIN" "$PISTOMP:$PISTOMP_BIN_DIR/vxt-standalone"
		ssh "$PISTOMP" "chmod +x '$PISTOMP_BIN_DIR/vxt-standalone'"
		say "installed ~/$PISTOMP_BIN_DIR/vxt-standalone on the pi-Stomp"
	fi
	if [ "$BUILD_LV2" = 1 ]; then
		say "restarting mod-ui so it rescans"
		ssh "$PISTOMP" 'sudo systemctl restart mod-ui' || warn "could not restart mod-ui; do it on the pi-Stomp yourself"
	fi
fi

# ----------------------------------------------------------------------- run

if [ "$DO_RUN" = 1 ]; then
	BACKEND="jack"
	[ "$DO_DUMMY" = 1 ] && BACKEND="dummy"
	say "starting vxt-standalone on the $BACKEND backend"
	say "the first boot has no snapshot yet and takes minutes on a Pi; later starts load the cache"
	exec "$BIN" --backend "$BACKEND" ${VXT_STANDALONE_ARGS:-}
fi

if [ "$BUILD_LV2" = 1 ] && [ "$DO_ZYN" = 0 ] && [ "$DO_PISTOMP" = 0 ]; then
	cat <<EOF

Install it with --deploy (both devices), --zynthian or --pistomp.

Watch the plugin's **speed** output: it is the emulator's throughput against the hardware's
240 MHz CPU. At or below 1.0 the Pi cannot out-run the synth it is emulating. **dropouts**
counts the gaps the host heard, and **status** goes 0 starting, 1 booting, 2 loading, 3 ready,
4 failed, 5 compiling (the code cache filling after an update; the **boot** output carries its
percentage too).

EOF
fi
