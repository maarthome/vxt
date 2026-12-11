# Changelog

Each release's notes. The section of a version also goes into its GitHub release.

## Unreleased

### New

- Your own samples. SETUP → SOUNDS → LOAD SAMPLES… takes WAV and AIFF files (mono or stereo, 16 or 24 bit, 44.1 or 48 kHz, several at once) and imports them through the synth's own Disk screens, into the project the synth has open. The tab shows the numbers and names they got. They are saved with your DAW project; SAVE TO DISK also writes them to the synth's disk.
- Presets. SAVE PRESET… writes the current patch and the samples it plays to a folder (`Name.prj/Patch/001 Name.p00` and `Name.prj/Wave/…`). LOAD PRESET… loads such a `.p00` into the patch number you choose and brings its samples along at free sample numbers, so your other samples stay where they are.
- Projects. SAVE PROJECT… writes all 512 patches and the samples to a `.prj` folder; LOAD PROJECT… loads one back, replacing the patches and samples in the synth (it asks first).
- A PC card. NEW CARD… makes a card image file on your computer (128 MB to 2 GB, 256 MB by default), CHOOSE… inserts an existing one, EJECT takes it out. The synth sees it as a CompactFlash card in its PC card slot, so its own Disk screens can save and load projects on it. The DAW project remembers where the file is, not what is on it: keep the card file with your project.
- RESET TO FACTORY… returns an instance to the package's own disk and patches. The card file is kept.
- SETUP is split into GENERAL, SOUNDS, DISPLAY and ENGINE tabs, and remembers the last one.

### Changed

- The PATCHES row (LOAD .SYX, LOAD .P00) is gone from SETUP → SOUNDS. LOAD PRESET… and LOAD PROJECT… load `.p00` files.

### Fixed

- User samples play. The synth used to stop when a patch played one.
- `.p00` patches load as the synth saved them. Before, they could play wrong or almost silent.
- An instance saved while samples were imported or a project loaded no longer comes back silent. Such a save now waits for the load to end, and an instance already saved that way goes back to the patch screen when it opens.

### Limits

- The internal disk has 18.7 MB free on a fresh instance. Sizes are counted as the synth's Disk screens count them, so the plugin and the synth show the same numbers.
- A PC card holds 128 MB to 2 GB (256 MB by default).
- Sample memory is 22.9 MB whatever the disk size: 272.7 s of mono audio at 44.1 kHz, about half that in stereo.
- A load that doesn't fit (disk full, sample memory full, no free sample numbers, a file the synth can't read) stops with an error message on the SOUNDS tab and changes nothing.
