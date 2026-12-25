//! The skin's embedded fonts and the RGBA image type the faceplate is rasterized into. The LCD skin's faceplate is drawn in code by
//! [`super::xt_chassis`], so no image file is embedded.

/// `JetBrains Mono` Medium, for the live readouts. Its licence is in `assets/fonts`.
pub const JETBRAINS_MONO: &[u8] = include_bytes!("../../assets/fonts/JetBrainsMono-Medium.ttf");
/// Roboto Condensed Regular and Bold: the loading screen's text.
pub const ROBOTO_CONDENSED: &[u8] = include_bytes!("../../assets/fonts/RobotoCondensed-Regular.ttf");
pub const ROBOTO_CONDENSED_BOLD: &[u8] = include_bytes!("../../assets/fonts/RobotoCondensed-Bold.ttf");

/// A decoded image: 8-bit RGBA, straight alpha.
pub struct Rgba {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}
