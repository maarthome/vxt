# My changes

Fork of [zerosize-audio/vxt](https://github.com/zerosize-audio/vxt) (Roland V-Synth XT emulator).
Branch `My_Changes`, the fork's default. Upstream `main` is the `upstream` remote.

Target: a Raspberry Pi 5 (aarch64, Debian trixie) as the development machine, and from there a
pi-Stomp (MOD-UI) and a Zynthian, the same route as my surge, shortcircuit-xt and reflecticon
forks.

## What is here so far

- `build-lv2-pi.sh` — aarch64 build script for the Pi 5, with `--zynthian` / `--pistomp`
  deployment of the standalone.

That is deliberately all of it. Upstream builds VST3, CLAP and (on macOS) an Audio Unit through
nih-plug, which has no LV2 target, so the LV2 is new code. Before writing it, the fork has to
answer a cheaper question.

## The question: does a Pi 5 run this at real time?

VXT is not a DSP plugin. It emulates the XT's SH-4 CPU and its ESP effect chips and boots Roland's
own OS inside them, so the host CPU has to out-run the hardware:

| | |
| --- | --- |
| real time | ~240 M emulated SH-4 cycles/s (a 32-frame block at 44.1 kHz is 174,150 cycles, `docs/jit.md`), plus the ESP chips on top |
| upstream's SH-4 JIT, play screen | 380–446 M cycles/s |
| upstream's SH-4 JIT, DSP-heavy snapshot | 210 M cycles/s |
| upstream's ESP Cranelift kernel | 40 M clocks/s against a 300 M target, "not met" (`crates/esp-jit/README.md`) |

Those numbers are from upstream's own machine, an Apple-silicon Mac — about 1.6–1.9x real time at
the play screen, and under 1x on the heavy snapshot. A Cortex-A76 at 2.4 GHz is roughly 3x slower
per core on JIT-generated integer code, which puts the Pi 5 somewhere near half of real time.

Buffering does not rescue this: SETUP → BUFFER (93 / 46 / 23 ms) hides jitter, but the average
throughput still has to beat real time.

What is *not* a problem: aarch64 is upstream's own development architecture (the SH-4 JIT is
portable Cranelift; the ESP engine is gearmulator's C++ with asmjit's a64 backend). Only Linux
x86-64 is built in CI, so this is the first aarch64 Linux build, but it is a build, not a port.

## Phase 1: measure it

```sh
./build-lv2-pi.sh --deps      # apt packages, once
./build-lv2-pi.sh --rust      # rustup; trixie's rustc is older than the 1.97 this tree needs
JOBS=4 ./build-lv2-pi.sh
JOBS=4 ./build-lv2-pi.sh --run
```

The Roland OS is not in this repository and must not be: download **V-Synth XT System Update
Version 2.02 (PC)** from Roland and keep the zip as it is, unzipped. I keep mine in `ROM/` next
to the script, which is git-ignored; the script picks up the first zip it finds there, so
`VXT_PACKAGE` only has to be set when the zip lives somewhere else.

The standalone's status strip shows `READY` with a **speed** figure and a dropout count. That
figure is the decision:

- **above ~1.2x, dropouts stable** — phase 2 is worth doing.
- **near or below 1.0x** — stop. No LV2 wrapper, buffer setting or MOD GUI fixes a host CPU that
  cannot out-run the emulated one.

### Sending it to the Zynthian and the pi-Stomp

```sh
JOBS=4 ./build-lv2-pi.sh --deploy
```

`--zynthian` sends it to `root@zynthian.local:/usr/local/bin`, `--pistomp` to
`pistomp@pistomp.local:~/bin`, and `--deploy` does both. Each one checks that the device is
aarch64, checks for missing shared libraries with `ldd`, copies the Roland zip and writes the
`~/.local/share/VXT Emulator/config.txt` that points at it, and copies this machine's boot
snapshot cache so the device skips the cold boot.

Both devices run JACK already, so the binary runs there — but neither can *list* it: the
Zynthian's engine list and the pi-Stomp's MOD-UI both need the LV2 of phase 2. It is a JACK
client you start over ssh and wire up in the patchbay. The window needs an X display: on the
Zynthian that is `:1`, the VNC server its plugins' native GUIs already use; the pi-Stomp runs
MOD-UI headless, so use `:0` if a session is running there, `ssh -X`, or a VNC server.

The binary is built with `-mcpu=native`, which is fine across your Pi 5s and wrong for a Pi 4
(`--no-tune` for a portable build).

Notes for the Pi:
- The first boot builds the OS snapshot from scratch (46–51 s on upstream's Mac, minutes here).
  Later starts load the cached snapshot from `~/.config/VXT Emulator/cache`.
- The first note of a session costs about 2 s on upstream's machine while the emulated code path
  is JIT-compiled, and scales with the rest.
- Upstream's release profile is fat LTO with one codegen unit. On a 4 GB Pi the linker can be
  OOM-killed; the script falls back to thin LTO below 8 GB of RAM (`VXT_LTO=fat` overrides).

## Phase 2: the LV2 (not started)

Only if phase 1 keeps up. The seam is clean: `crates/engine` (`vxt-engine`) is a headless engine
that runs the board on a worker thread and streams stereo audio, exposing `Engine`, `EngineHandle`,
`AudioPort`, `MidiTap`, `Framebuffer` and `HostResampler` — the same shape as the wrapper in my
nord-stage-4-emulator fork.

1. LV2 plugin around `vxt-engine`: MIDI in, stereo out, input/output level and the C1, C2, Pad X,
   Pad Y and Beam controls upstream exposes as host parameters, the package path as plugin state,
   and the boot and patch loading on the worker extension.
2. X11 GUI. The HD editor is egui on baseview with an OpenGL context; either parent it into an
   LV2 X11UI, or run it over VNC with jalv as I do with Aether.
3. MOD GUI for the pi-Stomp and a Zynthian widget, following mdin_shimmer and shortcircuit-xt.

## Licence

Upstream is GPL-3.0 (the ESP engine comes from gearmulator), so this fork is too. No Roland code,
data or artwork is in this repository.
