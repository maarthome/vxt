# Changelog

Each release's notes. The section of a version also goes into its GitHub release.

## Unreleased

### New

- Your own samples. SETUP → SOUNDS → LOAD SAMPLES… takes WAV and AIFF files (mono or stereo, 16 or 24 bit, 44.1 or 48 kHz, several at once) and imports them through the synth's own Disk screens, into the project the synth has open. The tab shows the numbers and names they got. They are saved with your DAW project; SAVE TO DISK also writes them to the synth's disk. The oscillator's wave picker lists them, with the samples a project or the synth's own sampling brought in.
- Presets. SAVE PRESET… writes the current patch and the samples it plays to a folder (`Name.prj/Patch/001 Name.p00` and `Name.prj/Wave/…`). LOAD PRESET… loads such a `.p00` into the patch number you choose and brings its samples along at free sample numbers, so your other samples stay where they are.
- Projects. SAVE PROJECT… writes all 512 patches and the samples to a `.prj` folder; LOAD PROJECT… loads one back, replacing the patches and samples in the synth (it asks first).
- A PC card. NEW CARD… makes a card image file on your computer (128 MB to 2 GB, 256 MB by default), CHOOSE… inserts an existing one, EJECT takes it out. The synth sees it as a CompactFlash card in its PC card slot, so its own Disk screens can save and load projects on it. The DAW project remembers where the file is, not what is on it: keep the card file with your project.
- RESET TO FACTORY… returns an instance to the package's own disk and patches. The card file is kept.
- SETUP is split into GENERAL, SOUNDS, DISPLAY and ENGINE tabs, and remembers the last one.
- New instances start with your settings. The window size of each skin, the skin, the backlight, BUFFER and DAW sync you set last are kept on your computer and used by every new instance. A DAW project still opens with the values saved in it.
- Your work survives an emulator update. The DAW project now also keeps a copy of your patches: the patch you are playing with its unsaved edits, every user patch you changed, and the original files of the samples you loaded. When the saved synth state can't be used (it was saved by another emulator version, or for another OS package), the instance starts fresh and then rebuilds that work on its own, and SETUP says what came back. If something can't come back, the copy stays in the project as it was, so nothing is lost by opening it. Samples that came from the synth's own Disk screens or a PC card are copied from the synth's internal disk once saved there; SOUNDS lists the rest as "not in the saved copy".

### Changed

- The PATCHES row (LOAD .SYX, LOAD .P00) is gone from SETUP → SOUNDS. LOAD PRESET… and LOAD PROJECT… load `.p00` files.
- The output is silent while samples, a preset or a project load.
- Opening SETUP closes the other panels open over the synth.

### Fixed

- User samples play. The synth used to stop when a patch played one.
- `.p00` patches load as the synth saved them. Before, they could play wrong or almost silent.
- An instance saved while samples were imported or a project loaded no longer comes back silent. Such a save now waits for the load to end, and an instance already saved that way goes back to the patch screen when it opens.
- A DAW project or preset saved right after you choose a patch reopens on that patch. Before, the save could hold the patch from up to 30 seconds earlier, so a preset made on 008 could open on 006. The plugin now takes its state about a second after a change, never while you play (a held note, the running transport, a note in the last two seconds), and gives way at once to a note or a knob that comes while it takes it, so saving can't cause a dropout. Taking the state pauses the synth for a moment, so the plugin first queues enough audio to play on through that pause: at the larger BUFFER settings it has enough already, at LOWEST it gets up to 100 ms further ahead (about 20 ms once it has seen how long its pauses take). This holds at any block size the host sends. A note played in that moment can sound that much later, but nothing cuts out. On a computer too busy to keep up, a save that gave way tries again a second later, and waits longer each time it can't finish, never more than 30 s, so the saved state doesn't fall behind for long. A synth that still sounds without being played (a release tail, a patch that is never quite silent) no longer keeps the change from being saved.
- Notes sound at the latency the plugin reports. Before, each dropout added the audio it lacked to the latency, with no limit, and that came off only 6 ms every 15 s: the dropouts while the synth warms up after loading usually added up to 50 ms on top of the BUFFER setting for the first two minutes, on a busy computer we measured notes half a second late, any later dropout added up to 30 ms for over a minute, and at host rates other than 44.1 kHz the plugin reported 11 ms less than notes took. Warm-up dropouts no longer add latency, a later dropout's extra margin is gone within a few seconds (only dropouts that keep coming keep it longer), and the reported latency includes the sample-rate converter. While the latency is above the setting, the LATENCY readout shows the higher value. Measured at 48 kHz on a busy computer, notes now sound within 3 ms of the reported latency at every BUFFER setting: 41 ms at LOWEST, 65 ms at LOW, 111 ms at NORMAL.
- Loading samples, presets and projects, and the synth's own panel, keep working while the computer can't keep up with the audio. Before, while the audio was dropping out the plugin didn't pass on screen taps or knob moves and didn't run disk operations, so a load could fail with "the synth's disk or card stayed busy for 10 s" (seen with two instances loading at once on a busy machine).

### Limits

- The internal disk has 18.7 MB free on a fresh instance. Sizes are counted as the synth's Disk screens count them, so the plugin and the synth show the same numbers.
- A PC card holds 128 MB to 2 GB (256 MB by default).
- Sample memory is 22.9 MB whatever the disk size: 272.7 s of mono audio at 44.1 kHz, about half that in stereo.
- A load that doesn't fit (disk full, sample memory full, no free sample numbers, a file the synth can't read) stops with an error message on the SOUNDS tab and changes nothing.
