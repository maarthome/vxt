# My changes

Fork of [zerosize-audio/vxt](https://github.com/zerosize-audio/vxt) (Roland V-Synth XT emulator).
Branch `My_Changes`, the fork's default. Upstream `main` is the `upstream` remote.

Target: a Raspberry Pi 5 (aarch64, Debian trixie) as the development machine, and from there a
pi-Stomp (MOD-UI) and a Zynthian, the same route as my surge, shortcircuit-xt and reflecticon
forks.

## What is here

- **`crates/lv2`** — VXT as an LV2 instrument. Upstream ships VST3, CLAP and (on macOS) an Audio
  Unit through nih-plug, which has no LV2 target, so this is new code: a hand-written LV2 C ABI
  around `vxt-engine`, with no bindings crate, so it builds with nothing but the engine's own
  dependencies.
- **`crates/lv2/bundle`** — `manifest.ttl` and `vxt.ttl`. The plugin is declared
  `lv2:InstrumentPlugin`, which is what makes the Zynthian file it as a MIDI Synth.
- **`crates/lv2/src/ui.rs`** — the X11 editor, behind the `ui` cargo feature: upstream's own HD
  pages (HOME, PATCHES, OSC, FILTER, AMP, FX, MATRIX) hosted in an LV2 X11UI.
- **`crates/lv2/bundle/modgui`** — the MOD GUI the pi-Stomp's MOD-UI draws.
- **`crates/plugin/vendor/baseview`** — two changes on top of the vendored revision, for the
  X11 editor over a forwarded X connection. `get_fb_config_and_visual` now asks for the
  framebuffer config egui wants and then gives up one requirement at a time (sRGB, then
  multisampling, then the alpha channel, then stencil and depth), taking the first that
  matches: an X server reached over ssh, or Xvfb, or llvmpipe, advertises none of the
  sRGB-capable configs a local GPU driver does, so the strict request matched nothing and
  the editor could not open at all. And the failure is returned as an error instead of
  `expect`ed, because this runs inside the host's process, where a panic aborts the host.
- **`build-vxt.sh`** — aarch64 build for the Pi 5 (`--pi4` for a Cortex-A72 one), each tuning
  in its own folder. Builds only.
- **`deploy-vxt.sh`** — installs the bundle on the pi-Stomp, the Zynthian and this dev Pi 5,
  with the Roland zip, its `config.txt` and the boot snapshot cache. Deploys only.

## The LV2

URI `https://github.com/maarthome/vxt#lv2`, bundle `VXT.lv2`, binary `vxt_lv2.so`.

The engine does the hard part already: it runs the emulated board on its own worker thread and
streams 44.1 kHz stereo through a wait-free port. The audio thread in this crate only moves
frames, stamps MIDI and reads meters, so nothing in `run()` waits or allocates.

| # | Port | |
| --- | --- | --- |
| 0 | `midi_in` | atom sequence, MIDI |
| 1, 2 | `in_l`, `in_r` | audio in, optional — the V-Synth's `ExtIn` and the VC-2 vocoder use it |
| 3, 4 | `out_l`, `out_r` | audio out |
| 5, 6 | `input_level`, `output_level` | −12…+12 dB |
| 7–11 | `c1`, `c2`, `pad_x`, `pad_y`, `beam` | the five performance controllers the XT rack lacks, sent as CC20–24 on channel 1 |
| 12 | `latency` | `lv2:latency`: the engine's fill plus the resampler |
| 13 | `status` | 0 starting, 1 booting, 2 loading, 3 ready, 4 failed, 5 compiling |
| 14 | `boot` | boot progress, % |
| 15 | `speed` | **emulator throughput against the hardware's 240 MHz CPU** |
| 16 | `dropouts` | gaps the host heard |

`speed` is the number this fork exists to find out. It is emulated cycles per *busy* worker
second over 240 MHz, so it measures the machine, not the host's load. At or below 1.0 the Pi
cannot out-run the synth it is emulating and the audio breaks up; buffering cannot fix that.

**The Roland OS package** is never bundled and never committed. The plugin looks for it in this
order: the path saved in the host's plugin state, `VXT_PACKAGE`, the `package = …` line in
`~/.local/share/VXT Emulator/config.txt`, the first zip in that folder, then the first zip in the
plugin's own bundle. A host exports no environment of its own, so on the devices the config file
is what does it — and `deploy-vxt.sh` writes it. The path the plugin ends up
with is saved and restored through `state:interface`, so a pedalboard or snapshot remembers it.

Other environment: `VXT_CARD=vsynth|vc1|vc2` picks the internal OS or V-Card at load time, and
`VXT_FILL` overrides the engine's queue in frames (4096 ≈ 93 ms, which is the default and the
plugin's reported latency).

Because there is no GUI yet, the plugin also writes a line to stderr every five seconds, from
its own thread (never the audio thread):

```
VXT LV2: ready 100% speed 0.62x dropouts 3
```

`VXT_LOG=0` turns it off, `VXT_LOG=30` slows it down. On the Zynthian it lands in
`journalctl -fu zynthian`, on the pi-Stomp in the mod-host/mod-ui journal. `jalv.gtk3` over VNC
also draws the output ports in its generic UI, which is the other way to watch the speed.

## The two GUIs

### The X11 editor (jalv, so the Zynthian) — `--ui`, first draft

Upstream's HD editor is about 9,000 lines of egui in `crates/plugin/src/native_ui`, so this does
not redraw it: `native_ui::draw` renders the whole 640x480 editor given an `egui::Ui`, a
`NativeUiState` and the synth catalog, and hands back a list of `NativeAction`. The LV2 editor
opens an egui window with baseview, parents it into the host's window, and calls that each frame.

**Scaling.** The editor is laid out against a fixed 640x480 in points, so on a big window it
used to draw at its old pixel size in one corner and read as tiny. Now the window's size sets
egui's points-per-pixel and the editor is handed the whole window: everything grows together and
the pages spread into whatever room is left. The scale that makes 640x480 fill the window is the
default, which is the largest readable type; a smaller scale set by hand trades type size for
layout area, which is the only trade there is. The setup panel has − / + / Fit, Ctrl − / Ctrl + /
Ctrl 0 do the same, `VXT_UI_SCALE` sets the size the window opens at (1.5 by default) and
`VXT_UI_ZOOM` pins a fixed scale.

**The setup panel** behind the gear carries what a plugin can offer of the standalone's SETUP:
the package with a restart, the V-Card (V-Synth / VC-1 / VC-2, which reboots the emulator), the
buffer (93 / 46 / 23 ms), the engine's readouts and the scale controls. It names the four rows
that cannot follow: SKIN and BACKLIGHT belong to the LCD skin, DAW SYNC needs the host transport
wired to the synth, and a plugin has no business checking for its own releases.

It reaches the engine through the **instance-access** feature rather than through ports, which is
how the pages get `SynthState` and can send SysEx straight to the firmware. Knob moves on the
screens come back as ordinary control-port writes, queued and flushed on the host's thread in
`idle`, since writing a port from the editor's own thread is not allowed.

Because nih-plug, egui and baseview are a heavy dependency tree — and nih-plug's alsa cannot be
resolved alongside the main workspace's cpal — `crates/lv2` is now its own workspace, as
`crates/plugin` is, and the editor is an **optional feature that is off by default**. A plugin
built without `--ui` has none of it, and the bundle only declares a UI when one was built.

```sh
JOBS=4 ./build-vxt.sh --ui
./deploy-vxt.sh
```

Two upstream files changed for this: `crates/plugin/src/lib.rs` makes `controller` and `gain`
public (their types already appear in the public `NativeAction`), and the root `Cargo.toml` no
longer lists `crates/lv2` as a member.

**This is a first draft that has never been compiled**, because nih-plug, egui and baseview are
not reachable from the machine it was written on. Expect a compile round or two; the plugin
itself is unaffected either way, which is what the feature flag is for.

### The MOD GUI (pi-Stomp)

`modgui/` in the bundle: the pedal face, the two levels and five controllers as knobs, and a
readout plate wired to the monitored outputs, so the speed figure is visible on the pi-Stomp
without a native GUI. MOD-UI is the only thing that renders this and it is not on the dev Pi, so
it is also untested; the controls are positioned in pixels of the 1120x400 face in
`icon-vxt.html`, which makes nudging them a one-line edit.

MOD-UI has no way to receive the emulated LCD, so the pedal face carries controls and meters
only. The screens are a jalv/Zynthian thing.

### Not done yet

- **No Zynthian widget** (`zyngui:widget`), so the Zynthian's own control pages show the ports.
- **No SysEx in.** Only 1–3 byte MIDI messages are passed; the engine's own SysEx path is not
  wired to the atom port.
- **Presets** are not exported as LV2 presets.
- **Not yet compiled against the real engine.** The crate is type-checked and unit-tested
  against a signature-faithful stub of `vxt-engine`; the first real build is on the Pi.

## Build and install

```sh
./build-vxt.sh --deps       # apt packages, once
./build-vxt.sh --rust       # rustup; trixie's rustc is older than the 1.97 this tree needs
JOBS=4 ./build-vxt.sh       # build for the Pi 5
./deploy-vxt.sh             # install on every device
```

`deploy-vxt.sh` installs the bundle on every device: `/usr/local/lib/lv2/VXT.lv2` on the
Zynthian, `~/.lv2/VXT.lv2` on the pi-Stomp, where it restarts `mod-host` and `mod-ui`, and
`~/.lv2/VXT.lv2` here. It checks the device is aarch64, reports anything `ldd` cannot resolve
there, copies the Roland zip with a `config.txt` pointing at it, and copies this machine's boot
snapshot cache so the device skips the cold boot. `--zynthian`, `--pistomp` and `--local` do one
device, `--dry-run` shows what would happen and copies nothing, and a device that is off is
skipped with the others still done. `build-vxt.sh --standalone` also builds upstream's JACK
standalone, in `target-a76/release/vxt-standalone`; run it yourself from there.

The Roland OS is not in this repository and must not be: download **V-Synth XT System Update
Version 2.02 (PC)** from Roland and keep the zip as it is, unzipped. I keep mine in `ROM/` next
to the script, which is git-ignored; the script picks up the first zip it finds there.

The Zynthian stores a plugin's type the first time it scans it, so after the first install:

```sh
ssh root@zynthian.local 'cd /zynthian/zynthian-ui && ZYNTHIAN_CONFIG_DIR=/zynthian/config ZYNTHIAN_SYS_DIR=/zynthian/zynthian-sys python3 zyngine/zynthian_lv2.py engines'
ssh root@zynthian.local 'systemctl restart zynthian'
```

Notes for the Pi:
- The first boot builds the OS snapshot from scratch (46–51 s on upstream's Mac, minutes here).
  Later starts load the cached snapshot from `~/.local/share/VXT Emulator/cache`.
- The first note of a session costs about 2 s on upstream's machine while the emulated code path
  is JIT-compiled, and scales with the rest.
- Upstream's release profile is fat LTO with one codegen unit. On a 4 GB Pi the linker can be
  OOM-killed; the script falls back to thin LTO below 8 GB of RAM (`VXT_LTO=fat` overrides).
- The build is tuned with `-mcpu=native`, which is right across my Pi 5s and wrong for a Pi 4
  (`--no-tune` for a portable build).

## Can a Pi 5 keep up?

VXT emulates the XT's SH-4 CPU and its ESP effect chips and boots Roland's own OS inside them,
so the host CPU has to out-run the hardware:

| | |
| --- | --- |
| real time | ~240 M emulated SH-4 cycles/s (a 32-frame block at 44.1 kHz is 174,150 cycles, `docs/jit.md`), plus the ESP chips on top |
| upstream's SH-4 JIT, play screen | 380–446 M cycles/s |
| upstream's SH-4 JIT, DSP-heavy snapshot | 210 M cycles/s |
| upstream's ESP Cranelift kernel | 40 M clocks/s against a 300 M target, "not met" (`crates/esp-jit/README.md`) |

Those are upstream's figures on an Apple-silicon Mac: about 1.6–1.9x real time at the play
screen, under 1x on the heavy snapshot. A Cortex-A76 at 2.4 GHz is roughly 3x slower per core on
JIT-generated integer code, so the Pi 5 may well land near half of real time. The `speed` port
settles it on the hardware rather than on paper.

What is *not* a problem: aarch64 is upstream's own development architecture (the SH-4 JIT is
portable Cranelift; the ESP engine is gearmulator's C++ with asmjit's a64 backend). Only Linux
x86-64 is built in CI, so this is the first aarch64 Linux build, but it is a build, not a port.

## Licence

Upstream is GPL-3.0 (the ESP engine comes from gearmulator), so this fork is too, `crates/lv2`
included. No Roland code, data or artwork is in this repository.
