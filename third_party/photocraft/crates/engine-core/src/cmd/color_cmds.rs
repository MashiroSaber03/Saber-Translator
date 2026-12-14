//! Colour management commands and helpers: document profiles (Edit › Assign / Convert to
//! Profile), CMS-based Image › Mode conversions, soft proofing (View › Proof Setup / Proof
//! Colors / Gamut Warning) and the display transform the canvas applies.
//!
//! Document space: `Document::icc_profile` holds the document's ICC bytes (kept byte-exact
//! from PSD resource 1039 / PNG iCCP / JPEG APP2 / TIFF). `None` means untagged: RGB and gray
//! documents are then taken in the working space of Color Settings ([`ColorState::working`],
//! sRGB and the default working gray unless the settings say otherwise, #14224), the other modes
//! in the mode's built-in default (the built-in coated CMYK, Lab D50).
//!
//! Compositing stays in document space for RGB and gray documents. CMYK and Lab documents are
//! composited in sRGB after a per-layer conversion with the built-in profiles (see
//! `photocraft_color::convert`), so their [`composite_profile`] is sRGB; documents tagged with
//! a different CMYK profile therefore display approximately until compositing is mode-native.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use craft_cms::{Builtin, ColorSpace, GamutCheck, Intent, Lut3d, Profile, SampleKind, Transform};
use photocraft_color::{Color, ColorMode, PixelFormat, SampleType};
use photocraft_doc::{DocId, Document, Duotone, Effect, Fill, FxPaint, Layer, LayerContent, TextStyles};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

#[cfg(test)]
mod convert_profile_fogra39_tests;
#[cfg(test)]
mod convert_profile_same_tests;
mod profile_dither;

// ------------------------------------------------------------------ state

/// View › Proof Setup settings.
#[derive(Clone, Debug, PartialEq, craft_ui_macros::PlainData)]
pub struct ProofSetup {
    /// What the user asked for (built-in id or path), for display.
    pub name: String,
    #[plain_data(assume = "craft-cms profile: parsed tables and bytes, no interior mutability")]
    pub profile: Arc<Profile>,
    #[plain_data(assume = "craft-cms rendering intent: a fieldless enum")]
    pub intent: Intent,
    pub bpc: bool,
    /// Simulate paper colour (absolute colorimetric proof → display, black ink simulated).
    pub simulate_paper: bool,
    /// What is simulated: the profile itself, one or more of its plates, an RGB display or a
    /// colour vision deficiency (see `proof_sim`).
    pub kind: crate::proof_sim::ProofKind,
}

impl Default for ProofSetup {
    fn default() -> Self {
        // One shared copy of the built-in profile: every proof-state read of a document without its own setup makes a
        // default, and copying the profile each time costs about half a millisecond.
        static COATED_CMYK: std::sync::OnceLock<Arc<Profile>> = std::sync::OnceLock::new();
        ProofSetup {
            name: "working-cmyk".into(),
            profile: Arc::clone(COATED_CMYK.get_or_init(|| Arc::new(Builtin::CoatedCmyk.profile().clone()))),
            intent: Intent::RelativeColorimetric,
            bpc: true,
            simulate_paper: false,
            kind: crate::proof_sim::ProofKind::Profile,
        }
    }
}

/// Per-document proofing state the UI reads (see [`ColorState::proof`]).
#[derive(Clone, Debug, Default, PartialEq, craft_ui_macros::PlainData)]
pub struct ProofView {
    pub setup: ProofSetup,
    /// View › Proof Colors.
    pub enabled: bool,
    /// View › Gamut Warning.
    pub gamut_warning: bool,
    pub gamut_threshold: f32,
}

type DisplayKey = (u64, u64, Option<(u64, Intent, bool, bool)>);

/// Colour management policy for documents whose embedded profile differs from the working
/// space (Edit › Color Settings).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Policy {
    /// Keep the embedded profile.
    #[default]
    Preserve,
    /// Convert the pixels to the working space.
    Convert,
    /// Discard the embedded profile (the document is assumed to be in the working space).
    Off,
}

impl Policy {
    pub fn id(self) -> &'static str {
        match self {
            Policy::Preserve => "preserve",
            Policy::Convert => "convert",
            Policy::Off => "off",
        }
    }
    pub fn parse(s: &str) -> Option<Policy> {
        match s {
            "preserve" | "preserveEmbedded" => Some(Policy::Preserve),
            "convert" | "convertToWorking" => Some(Policy::Convert),
            "off" => Some(Policy::Off),
            _ => None,
        }
    }
}

/// Edit › Color Settings: working spaces, colour management policies and conversion options.
/// Honoured when files are opened ([`ColorExt::open_document`](crate::color_cmds::ColorExt::open_document)), by Image › Mode conversions
/// and by "working" profile specs (Convert to Profile, Proof Setup). An untagged RGB or Grayscale
/// document is taken in the working space as well, on screen and in conversions (#14224).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "camelCase", remote = "Self")]
pub struct ColorSettings {
    /// Working spaces: built-in profile ids (see `edit.profileInfo`) or `.icc` paths.
    pub working_rgb: String,
    pub working_cmyk: String,
    pub working_gray: String,
    pub policy_rgb: Policy,
    pub policy_cmyk: Policy,
    pub policy_gray: Policy,
    /// Ask what to do when an opened file's embedded profile differs from the working space.
    pub ask_on_mismatch: bool,
    pub ask_on_paste: bool,
    /// Ask when an opened file has no profile.
    pub ask_on_missing: bool,
    /// Conversion options: rendering intent and black point compensation.
    pub intent: String,
    pub bpc: bool,
    pub dither: bool,
    /// Advanced › "Blend Text Colors Using Gamma": the field's value, 1.00 to 3.00 (Photoshop's
    /// default 1.45). While [`blend_text_gamma_on`](Self::blend_text_gamma_on) is set, type layers
    /// mix anti-aliased edges in this gamma ([`text_gamma`](Self::text_gamma),
    /// `photocraft_compose::psblend::set_text_gamma`); the field keeps it while the box is off.
    pub blend_text_gamma: f32,
    /// Advanced › the "Blend Text Colors Using Gamma" checkbox (on by default).
    pub blend_text_gamma_on: bool,
    /// Working Spaces › Spot: the dot gain, in percent at a 50 % dot, that previews of spot
    /// channels add (Photoshop's default Dot Gain 20 %; its menu offers 10–30 % and custom
    /// values). Lives in the compositor too (`photocraft_compose::multichannel::set_spot_dot_gain`).
    pub spot_dot_gain: f32,
    /// Monitor profile the canvas is displayed in: `auto` (the main display's profile when the
    /// platform supplies it, else sRGB), a built-in RGB profile id or an `.icc` path.
    pub monitor_profile: String,
    /// The Settings menu: the named setup these values come from (one of
    /// [`COLOR_SETTINGS_PRESETS`]), or [`CUSTOM_SETTINGS`] once anything differs (#14229).
    pub preset: String,
}

impl Default for ColorSettings {
    fn default() -> Self {
        Self {
            working_rgb: Builtin::Srgb.id().into(),
            working_cmyk: Builtin::CoatedCmyk.id().into(),
            // Photoshop's default working gray is Dot Gain 20 %.
            working_gray: Builtin::DotGain20Compat.id().into(),
            policy_rgb: Policy::Preserve,
            policy_cmyk: Policy::Preserve,
            policy_gray: Policy::Preserve,
            ask_on_mismatch: true,
            ask_on_paste: true,
            ask_on_missing: false,
            intent: Intent::RelativeColorimetric.id().into(),
            bpc: true,
            dither: true,
            blend_text_gamma: photocraft_compose::psblend::TEXT_GAMMA,
            blend_text_gamma_on: true,
            spot_dot_gain: photocraft_compose::multichannel::SPOT_DOT_GAIN,
            monitor_profile: "auto".into(),
            // PhotoCraft's defaults match none of the named setups.
            preset: CUSTOM_SETTINGS.into(),
        }
    }
}

/// The Settings menu's entry for values that match no named setup.
pub const CUSTOM_SETTINGS: &str = "Custom";

/// The named setups of Color Settings' Settings menu, in menu order (#14229).
pub const COLOR_SETTINGS_PRESETS: [&str; 13] = [
    "Europe General Purpose 3",
    "Europe Prepress 3",
    "Europe Web/Internet 2",
    "Monitor Color",
    "Japan Color for Newspaper",
    "Japan General Purpose 2",
    "Japan Magazine Advertisement Color",
    "Japan Prepress 2",
    "Japan Web/Internet",
    "North America General Purpose 2",
    "North America Newspaper",
    "North America Prepress 2",
    "North America Web/Internet",
];

/// The named setup whose working RGB follows the monitor profile.
const MONITOR_COLOR: &str = "Monitor Color";

/// The RGB entry of "Monitor Color": the monitor profile (see [`ColorState::monitor_rgb_for`]).
const MONITOR_RGB: &str = "monitor";

/// What one named setup sets. Spaces PhotoCraft doesn't ship stand in for the closest built-in:
/// the wide-gamut RGB is `adobe-rgb-compat`; Coated FOGRA39 is `coated-fogra39`, every other
/// press (SWOP, Japan Color, Japan Web Coated (Ad), US Newsprint) the generic `coated-cmyk`
/// (#3499); Dot Gain 15 % and 25 % gray the Dot Gain 20 %-compatible gray. Spot dot gains are exact.
struct SettingsPreset {
    name: &'static str,
    rgb: &'static str,
    cmyk: &'static str,
    gray: &'static str,
    spot: f32,
    /// RGB, CMYK, Gray.
    policies: [Policy; 3],
    /// Ask When Opening (mismatch), Ask When Pasting, Missing Profiles: Ask When Opening.
    ask: [bool; 3],
    intent: Intent,
}

/// A row of [`SETTINGS_PRESETS`], in the table's column order.
#[allow(clippy::too_many_arguments)]
const fn preset(
    name: &'static str,
    rgb: &'static str,
    cmyk: &'static str,
    gray: &'static str,
    spot: f32,
    policies: [Policy; 3],
    ask: [bool; 3],
    intent: Intent,
) -> SettingsPreset {
    SettingsPreset { name, rgb, cmyk, gray, spot, policies, ask, intent }
}

const SETTINGS_PRESETS: [SettingsPreset; 13] = {
    use Intent::{Perceptual as PER, RelativeColorimetric as REL};
    use Policy::{Convert as C, Off, Preserve as P};
    const SRGB: &str = "srgb";
    const WIDE: &str = "adobe-rgb-compat";
    const FOGRA39: &str = "coated-fogra39";
    const COATED: &str = "coated-cmyk";
    const DOT_GAIN: &str = "dot-gain-20-compat";
    const GAMMA_22: &str = "gray-gamma-2.2";
    [
        preset("Europe General Purpose 3", SRGB, FOGRA39, DOT_GAIN, 15.0, [P, P, P], [false, false, false], REL),
        preset("Europe Prepress 3", WIDE, FOGRA39, DOT_GAIN, 15.0, [P, P, P], [true, true, true], REL),
        preset("Europe Web/Internet 2", SRGB, FOGRA39, GAMMA_22, 15.0, [C, P, P], [true, true, false], REL),
        preset("Monitor Color", MONITOR_RGB, COATED, GAMMA_22, 20.0, [Off, Off, Off], [true, false, false], REL),
        preset("Japan Color for Newspaper", WIDE, COATED, DOT_GAIN, 25.0, [P, P, P], [true, true, true], PER),
        preset("Japan General Purpose 2", SRGB, COATED, DOT_GAIN, 15.0, [P, P, P], [false, false, false], PER),
        preset("Japan Magazine Advertisement Color", WIDE, COATED, DOT_GAIN, 15.0, [P, P, P], [true, true, true], PER),
        preset("Japan Prepress 2", WIDE, COATED, DOT_GAIN, 15.0, [P, P, P], [true, true, true], PER),
        preset("Japan Web/Internet", SRGB, COATED, GAMMA_22, 15.0, [C, P, P], [true, true, false], PER),
        preset("North America General Purpose 2", SRGB, COATED, DOT_GAIN, 20.0, [P, P, P], [false, false, false], REL),
        preset("North America Newspaper", WIDE, COATED, DOT_GAIN, 25.0, [P, P, P], [true, true, true], PER),
        preset("North America Prepress 2", WIDE, COATED, DOT_GAIN, 20.0, [P, P, P], [true, true, true], REL),
        preset("North America Web/Internet", SRGB, COATED, GAMMA_22, 20.0, [C, P, P], [true, true, false], REL),
    ]
};

/// `from` with the named setup `name` applied (#14229): its working spaces, policies, Ask
/// boxes, intent, and Black Point Compensation and Dither on; Blend Text Colors Using Gamma on
/// at 1.45, as a scripted preset sets it. "Monitor Color" takes `monitor_rgb` as its working RGB.
/// `None` for a name that isn't one of [`COLOR_SETTINGS_PRESETS`].
pub fn preset_setup(from: &ColorSettings, name: &str, monitor_rgb: &str) -> Option<ColorSettings> {
    let p = SETTINGS_PRESETS.iter().find(|p| p.name == name)?;
    let rgb = if p.rgb == MONITOR_RGB { monitor_rgb } else { p.rgb };
    let [policy_rgb, policy_cmyk, policy_gray] = p.policies;
    let [ask_on_mismatch, ask_on_paste, ask_on_missing] = p.ask;
    Some(ColorSettings {
        working_rgb: rgb.into(),
        working_cmyk: p.cmyk.into(),
        working_gray: p.gray.into(),
        policy_rgb,
        policy_cmyk,
        policy_gray,
        ask_on_mismatch,
        ask_on_paste,
        ask_on_missing,
        intent: p.intent.id().into(),
        bpc: true,
        dither: true,
        blend_text_gamma: photocraft_compose::psblend::TEXT_GAMMA,
        blend_text_gamma_on: true,
        spot_dot_gain: p.spot,
        preset: p.name.into(),
        // The rest (the monitor profile) is not part of a setup. A setting a setup does
        // set belongs above, and in `same_setup`.
        ..from.clone()
    })
}

/// Is `name` an entry of the Settings menu (a named setup or Custom)?
pub fn is_settings_preset(name: &str) -> bool {
    name == CUSTOM_SETTINGS || COLOR_SETTINGS_PRESETS.contains(&name)
}

/// Do `a` and `b` agree on everything a named setup sets? (Blend Text Colors Using Gamma and the
/// monitor profile are not part of it.)
fn same_setup(a: &ColorSettings, b: &ColorSettings) -> bool {
    (&a.working_rgb, &a.working_cmyk, &a.working_gray, a.spot_dot_gain.to_bits())
        == (&b.working_rgb, &b.working_cmyk, &b.working_gray, b.spot_dot_gain.to_bits())
        && (a.policy_rgb, a.policy_cmyk, a.policy_gray) == (b.policy_rgb, b.policy_cmyk, b.policy_gray)
        && (a.ask_on_mismatch, a.ask_on_paste, a.ask_on_missing) == (b.ask_on_mismatch, b.ask_on_paste, b.ask_on_missing)
        && (&a.intent, a.bpc, a.dither) == (&b.intent, b.bpc, b.dither)
}

/// The lowest text blending gamma the field takes; 1 also mixes the encoded values, as the box off does.
pub const MIN_TEXT_GAMMA: f32 = 1.0;

impl serde::Serialize for ColorSettings {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        ColorSettings::serialize(self, serializer)
    }
}

impl<'de> serde::Deserialize<'de> for ColorSettings {
    /// Reads the settings, and settings saved before the checkbox (#14243): those held one number,
    /// `blendTextGamma`, with 1 meaning off. A 1 there loads as the box off with 1.45 in the
    /// field, any other number as the box on with that number (one out of range is then reported
    /// by the saved-preferences check, as in the new format).
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = Value::deserialize(deserializer)?;
        let legacy = raw.as_object().is_some_and(|m| m.contains_key("blendTextGamma") && !m.contains_key("blendTextGammaOn"));
        let mut settings = ColorSettings::deserialize(raw).map_err(serde::de::Error::custom)?;
        if legacy && settings.blend_text_gamma == MIN_TEXT_GAMMA {
            settings.blend_text_gamma = photocraft_compose::psblend::TEXT_GAMMA;
            settings.blend_text_gamma_on = false;
        }
        Ok(settings)
    }
}

impl ColorSettings {
    /// The gamma type layers blend their colours in: the field's value while the box is on, else 1
    /// (a mix of the encoded values).
    pub fn text_gamma(&self) -> f32 {
        if self.blend_text_gamma_on { self.blend_text_gamma } else { 1.0 }
    }

    pub fn intent(&self) -> Intent {
        Intent::parse(&self.intent).unwrap_or(Intent::RelativeColorimetric)
    }
    /// Policy for documents in `mode`'s colour space (Lab documents are never converted).
    pub fn policy(&self, mode: ColorMode) -> Policy {
        match mode_space(mode) {
            ColorSpace::Cmyk => self.policy_cmyk,
            ColorSpace::Gray => self.policy_gray,
            ColorSpace::Rgb => self.policy_rgb,
            _ => Policy::Preserve,
        }
    }
    fn working_spec(&self, space: ColorSpace) -> Option<&str> {
        Some(match space {
            ColorSpace::Rgb => &self.working_rgb,
            ColorSpace::Cmyk => &self.working_cmyk,
            ColorSpace::Gray => &self.working_gray,
            _ => return None,
        })
    }
}

/// Check that each working space resolves to the right colour space and RGB can be both a
/// source and editing destination for the configured rendering intent.
pub fn validate_settings(c: &ColorSettings) -> std::result::Result<(), String> {
    let g = c.blend_text_gamma;
    if !(g.is_finite() && (MIN_TEXT_GAMMA..=photocraft_compose::psblend::MAX_TEXT_GAMMA).contains(&g)) {
        return Err(format!("`blendTextGamma` {g} is not in {MIN_TEXT_GAMMA:.2}..{:.2}", photocraft_compose::psblend::MAX_TEXT_GAMMA));
    }
    for (space, spec) in [(ColorSpace::Rgb, &c.working_rgb), (ColorSpace::Cmyk, &c.working_cmyk), (ColorSpace::Gray, &c.working_gray)] {
        let p = resolve_profile(spec, None, space_mode(space)).map_err(|e| e.to_string())?;
        if p.color_space != space {
            return Err(format!("working space `{spec}` is {:?}, not {space:?}", p.color_space));
        }
        if space == ColorSpace::Rgb {
            p.pcs_to_device(c.intent()).map_err(|e| format!("working RGB space `{spec}` cannot be a destination for {}: {e}", c.intent().id()))?;
            p.device_to_pcs(c.intent()).map_err(|e| format!("working RGB space `{spec}` cannot be a source for {}: {e}", c.intent().id()))?;
        }
    }
    let m = c.monitor_profile.as_str();
    if !(m.is_empty() || m == "auto") {
        let p = resolve_profile(m, None, Some(ColorMode::Rgb)).map_err(|e| e.to_string())?;
        if p.color_space != ColorSpace::Rgb {
            return Err(format!("monitor profile `{m}` is {:?}, not RGB", p.color_space));
        }
    }
    if Intent::parse(&c.intent).is_none() {
        return Err(format!("unknown intent `{}` (perceptual|relative|saturation|absolute)", c.intent));
    }
    if !(c.spot_dot_gain.is_finite() && (0.0..=photocraft_compose::multichannel::MAX_SPOT_DOT_GAIN).contains(&c.spot_dot_gain)) {
        return Err(format!("spot dot gain must be 0..{} %", photocraft_compose::multichannel::MAX_SPOT_DOT_GAIN));
    }
    if !is_settings_preset(&c.preset) {
        return Err(format!("unknown preset `{}` ({CUSTOM_SETTINGS}, {})", c.preset, COLOR_SETTINGS_PRESETS.join(", ")));
    }
    Ok(())
}

/// Session-wide colour settings and caches ([`ColorExt::color`]).
#[derive(Default)]
pub struct ColorState {
    /// Edit › Color Settings (persisted with the preferences).
    pub settings: ColorSettings,
    proofs: craft_tracked::Tracked<HashMap<DocId, ProofView>>,
    /// The displays and their ICC profiles as read by the platform, primary (menu-bar) display
    /// first (used when Color Settings › Monitor Profile is `auto`; none = sRGB display).
    pub displays: Vec<crate::display_color::Display>,
    /// Whether `displays` was read, or why not (see [`ColorState::set_displays`]).
    pub monitor_detection: crate::display_color::MonitorDetection,
    /// The display showing the main window (set by the UI each frame; `None` = unknown, the
    /// primary display). Other windows pass their own display to the `*_for` methods.
    pub main_display: Option<u32>,
    display_cache: Mutex<HashMap<DisplayKey, Arc<Transform>>>,
    pub(crate) display: crate::display_color::DisplayCaches,
    /// View › 32-bit Preview Options per document.
    pub hdr: HashMap<DocId, crate::proof_sim::HdrPreview>,
}

impl ColorState {
    /// The working profile of a mode from Color Settings (the built-in default when the
    /// setting does not resolve or cannot be both an RGB source and editing destination).
    pub fn working(&self, mode: ColorMode) -> Arc<Profile> {
        let space = mode_space(mode);
        self.settings
            .working_spec(space)
            .and_then(|spec| resolve_profile(spec, None, Some(mode)).ok())
            .filter(|p| {
                p.color_space == space
                    && (space != ColorSpace::Rgb || (p.pcs_to_device(self.settings.intent()).is_ok() && p.device_to_pcs(self.settings.intent()).is_ok()))
            })
            .unwrap_or_else(|| working_profile(mode))
    }

    /// The working RGB "Monitor Color" sets, with Monitor Profile at `monitor_profile`: that
    /// profile when it names one; for `auto`, the built-in matching the main display's profile,
    /// sRGB when none does (a display profile is only bytes here, so it can't be a working
    /// space spec).
    pub fn monitor_rgb_for(&self, monitor_profile: &str) -> String {
        if !(monitor_profile.is_empty() || monitor_profile == "auto") {
            return monitor_profile.to_string();
        }
        let display = self.main_display.and_then(|id| self.displays.iter().find(|d| d.id == id)).or(self.displays.first());
        let description = display.and_then(|d| d.icc.as_deref()).and_then(|b| Profile::parse(b).ok()).map(|p| p.description);
        description
            .and_then(|n| Builtin::from_profile_name(&n))
            .filter(|b| b.profile().color_space == ColorSpace::Rgb)
            .unwrap_or(Builtin::Srgb)
            .id()
            .to_string()
    }

    /// `from` with the named setup `name` applied (see [`preset_setup`]), its Monitor RGB that
    /// of `from`'s Monitor Profile ([`ColorState::monitor_rgb_for`]).
    pub fn preset_settings(&self, from: &ColorSettings, name: &str) -> Option<ColorSettings> {
        preset_setup(from, name, &self.monitor_rgb_for(&from.monitor_profile))
    }

    /// Resolve a profile spec, reading "working…" specs from Color Settings.
    pub fn resolve(&self, spec: &str, doc: Option<&Document>, mode: Option<ColorMode>) -> Result<Arc<Profile>> {
        match spec {
            "working" | "default" => Ok(self.working(mode.or(doc.map(|d| d.mode)).unwrap_or(ColorMode::Rgb))),
            "working-cmyk" | "workingCmyk" => Ok(self.working(ColorMode::Cmyk)),
            "working-rgb" | "workingRgb" => Ok(self.working(ColorMode::Rgb)),
            "working-gray" | "workingGray" => Ok(self.working(ColorMode::Grayscale)),
            _ => resolve_profile(spec, doc, mode),
        }
    }

    /// The profile an untagged document is taken in: Color Settings' working space for the two
    /// modes #14224 measures, otherwise the mode's built-in default, as [`working_profile`] gives.
    pub fn untagged_profile(&self, doc: &Document) -> Arc<Profile> {
        match doc.mode {
            ColorMode::Rgb | ColorMode::Grayscale => self.working(doc.mode),
            _ => working_profile(doc.mode),
        }
    }

    /// The document's profile as this session sees it: [`document_profile`], except that an
    /// untagged RGB or Grayscale document falls back to Color Settings' working space instead of
    /// the mode's built-in default (#14224). A tagged document, and every other mode, resolve
    /// exactly as the free function does.
    pub fn document_profile(&self, doc: &Document) -> Arc<Profile> {
        embedded_profile(doc).unwrap_or_else(|| self.untagged_profile(doc))
    }

    /// [`composite_profile`] as this session sees it: an untagged document's composite is
    /// described by the working space it is shown in (#14224).
    pub fn composite_profile(&self, doc: &Document) -> Arc<Profile> {
        match mode_space(doc.mode) {
            ColorSpace::Rgb => self.document_profile(doc),
            ColorSpace::Gray => {
                let p = self.document_profile(doc);
                // sGray is a TRC profile, so its RGB view always exists; sRGB is the last resort.
                p.gray_as_rgb().or_else(|| Builtin::SGray.profile().gray_as_rgb()).map(Arc::new).unwrap_or_else(|| Arc::new(Builtin::Srgb.profile().clone()))
            }
            _ => Arc::new(Builtin::Srgb.profile().clone()),
        }
    }

    /// The working-space spec Color Settings holds for `mode`, with the intent that spec is
    /// validated against: the cheap stand-in for [`Self::working`] in the display cache key,
    /// which runs on every frame and would otherwise clone the profile's tables (or read its
    /// `.icc` file) each time (#14224).
    pub fn working_space_spec(&self, mode: ColorMode) -> Option<&str> {
        self.settings.working_spec(mode_space(mode))
    }

    /// [`gamut_mask`] as this session sees `doc`: the composite is judged in the profile the canvas
    /// shows it in, so the Gamut Warning count and Color Range › Out of Gamut agree with the pixels
    /// the canvas marks (#14224).
    pub fn gamut_mask(&self, doc: &Document, setup: &ProofSetup, threshold: f32) -> Result<(Vec<u8>, usize)> {
        gamut_mask_against(doc, &self.composite_profile(doc), setup, threshold)
    }

    /// Apply the colour management policy to a document being opened. Returns what happened
    /// (`action`: kept|converted|discarded|assigned|untagged) and whether to ask the user.
    ///
    /// An RGB file with no embedded profile whose EXIF ColorSpace tag says sRGB (as cameras write)
    /// is opened as sRGB, as in Photoshop; `ignore_exif` (Preferences › File Handling › Ignore
    /// EXIF Profile Tag) treats it as untagged instead. The report then has `exif: true`.
    pub fn open_policy(&self, doc: &mut Document, ignore_exif: bool) -> Value {
        let space = mode_space(doc.mode);
        if !matches!(space, ColorSpace::Rgb | ColorSpace::Cmyk | ColorSpace::Gray) {
            return json!({"action": "kept"});
        }
        let exif_srgb = space == ColorSpace::Rgb
            && !ignore_exif
            && doc.icc_profile.is_none()
            && doc.metadata.exif.as_deref().and_then(|e| photocraft_codecs::exif_color_space(e)) == Some(photocraft_codecs::EXIF_COLOR_SPACE_SRGB);
        if exif_srgb {
            doc.icc_profile = Some(Builtin::Srgb.profile().to_bytes());
        }
        let report = self.apply_open_policy(doc, space);
        if exif_srgb { merge(report, json!({"exif": true})) } else { report }
    }

    /// [`ColorState::open_policy`] once the document's profile is known.
    fn apply_open_policy(&self, doc: &mut Document, space: ColorSpace) -> Value {
        let working = self.working(doc.mode);
        let policy = self.settings.policy(doc.mode);
        let embedded = doc.icc_profile.as_ref().and_then(|b| profile_from_bytes(b).ok()).filter(|p| p.color_space == space);
        match embedded {
            Some(emb) => {
                // Compared by colour, not bytes: Photoshop's sRGB IEC61966-2.1 is our working sRGB.
                let mismatch = !emb.same_colors(&working);
                let base = json!({"embedded": emb.description, "working": working.description, "mismatch": mismatch, "policy": policy.id()});
                // 32-bit linear images (EXR/HDR are tagged linear sRGB or linear gray on import)
                // stay linear, as Photoshop keeps 32-bit documents in a linear version of the
                // working space.
                let linear_hdr = doc.depth == SampleType::F32
                    && (emb.same_colors(Builtin::LinearSrgb.profile())
                        || emb.same_colors(craft_cms::builtin::linear_gray())
                        || is_linear_variant_of(&emb, &working));
                if !mismatch || linear_hdr {
                    return merge(base, json!({"action": "kept"}));
                }
                // An input-only profile can't be the document's space: nothing could be
                // composited into it (#3876). Preserve converts it to the working space instead.
                let input_only = !emb.can_be_destination();
                let action = match policy {
                    Policy::Preserve if !input_only => "kept",
                    Policy::Off => {
                        doc.icc_profile = None;
                        "discarded"
                    }
                    Policy::Preserve | Policy::Convert => match convert_document(doc, &working, self.settings.intent(), self.settings.bpc) {
                        Ok(()) => "converted",
                        Err(_) => "kept",
                    },
                };
                let report = merge(base, json!({"action": action, "ask": self.settings.ask_on_mismatch}));
                if input_only { merge(report, json!({"inputOnly": true})) } else { report }
            }
            None => {
                // Untagged files are assumed to be in the working space; tag them when it is not
                // the built-in default so they display (and save) as intended.
                let default = working_profile(doc.mode);
                let assign = policy != Policy::Off && working.content_hash() != default.content_hash();
                if assign {
                    doc.icc_profile = Some(working.to_bytes());
                }
                json!({"action": if assign { "assigned" } else { "untagged" }, "working": working.description, "policy": policy.id(), "ask": self.settings.ask_on_missing, "missing": true})
            }
        }
    }

    /// Whether opening `doc` asks about its profile first (Ask When Opening, for a mismatched or
    /// missing profile), and if so what the prompt shows: the report [`Self::open_policy`]
    /// would give, with `ask: true` and `action` the answer the policy suggests. Nothing is
    /// changed: the answer is applied with [`Self::resolve_open`] before the document opens.
    pub fn open_question(&self, doc: &Document) -> Option<Value> {
        let space = mode_space(doc.mode);
        if !matches!(space, ColorSpace::Rgb | ColorSpace::Cmyk | ColorSpace::Gray) {
            return None;
        }
        let working = self.working(doc.mode);
        let policy = self.settings.policy(doc.mode);
        let embedded = embedded_profile(doc);
        match embedded {
            Some(emb) => {
                let linear_hdr = doc.depth == SampleType::F32
                    && (emb.same_colors(Builtin::LinearSrgb.profile())
                        || emb.same_colors(craft_cms::builtin::linear_gray())
                        || is_linear_variant_of(&emb, &working));
                if !self.settings.ask_on_mismatch || emb.same_colors(&working) || linear_hdr {
                    return None;
                }
                let action = match policy {
                    Policy::Preserve => "preserve",
                    Policy::Off => "discard",
                    Policy::Convert => "convert",
                };
                Some(
                    json!({"embedded": emb.description, "working": working.description, "mismatch": true, "policy": policy.id(), "action": action, "ask": true}),
                )
            }
            None if self.settings.ask_on_missing => {
                Some(json!({"working": working.description, "policy": policy.id(), "missing": true, "action": "preserve", "ask": true}))
            }
            None => None,
        }
    }

    /// Applies the answer to an [`Self::open_question`] to a document not opened yet:
    /// `preserve` (keep the embedded profile, or leave an untagged file as is), `convert` to the
    /// working space, `discard` the embedded profile, or `assignWorking` (untagged files).
    pub fn resolve_open(&self, doc: &mut Document, action: &str) -> Result<()> {
        match action {
            "preserve" | "useEmbedded" => Ok(()),
            // An untagged document already lives in the working space, so converting it to that
            // space keeps its samples and only tags it (#14224); a tagged one converts from its
            // embedded profile as before.
            "convert" | "convertToWorking" => {
                let untagged = self.untagged_profile(doc);
                convert_document_from(doc, &untagged, &self.working(doc.mode), self.settings.intent(), self.settings.bpc)
            }
            "discard" | "off" => {
                doc.icc_profile = None;
                Ok(())
            }
            "assignWorking" => {
                doc.icc_profile = Some(self.working(doc.mode).to_bytes());
                Ok(())
            }
            other => Err(EngineError::Other(format!("unknown answer `{other}` (preserve|convert|discard|assignWorking)"))),
        }
    }

    /// Proofing state of a document (defaults: coated CMYK, relative colorimetric + BPC, off).
    pub fn proof(&self, doc: DocId) -> ProofView {
        self.proofs.get(&doc).cloned().unwrap_or_else(|| ProofView { gamut_threshold: craft_cms::gamut::DEFAULT_THRESHOLD, ..Default::default() })
    }

    /// The revision of every document's proofing state: it moves with each change to one.
    pub fn proofs_revision(&self) -> craft_tracked::Revision {
        self.proofs.revision()
    }

    /// Borrow the document's proofing state without cloning its profile or allocating defaults.
    /// `None` means the unchanged defaults documented by [`Self::proof`].
    pub fn proof_ref(&self, doc: DocId) -> Option<&ProofView> {
        self.proofs.get(&doc)
    }

    pub(crate) fn proof_mut(&mut self, doc: DocId) -> &mut ProofView {
        self.proofs.entry(doc).or_insert_with(|| ProofView { gamut_threshold: craft_cms::gamut::DEFAULT_THRESHOLD, ..Default::default() })
    }

    /// Transform from the canvas texture values (the composite, `CanvasDisplay::source`) to
    /// the monitor, including the soft proof when View › Proof Colors is on. Cached per
    /// profile pair and proof settings.
    pub fn display_transform(&self, doc: &Document) -> Result<Arc<Transform>> {
        self.display_transform_for(doc, self.main_display)
    }

    /// [`ColorState::display_transform`] to `display`'s monitor profile.
    pub fn display_transform_for(&self, doc: &Document, display: Option<u32>) -> Result<Arc<Transform>> {
        let src = self.canvas_display_for(doc, display)?.source.clone();
        let dst = self.monitor_for(display);
        // Borrowed: the canvas asks per frame, and the default proof state allocates a profile.
        let pv = self.proof_ref(doc.id).filter(|pv| pv.enabled);
        let proof = pv.map(|pv| (pv.setup.profile.content_hash(), pv.setup.intent, pv.setup.bpc, pv.setup.simulate_paper));
        let key = (src.content_hash(), dst.content_hash(), proof);
        if let Some(t) = self.display_cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Ok(t.clone());
        }
        let t = match pv {
            Some(pv) => Transform::proof(&src, &pv.setup.profile, &dst, pv.setup.intent, pv.setup.bpc, pv.setup.simulate_paper),
            None => Transform::new(&src, &dst, crate::display_color::DISPLAY_INTENT, crate::display_color::DISPLAY_BPC),
        }
        .map_err(cms_err)?;
        let t = Arc::new(t);
        let mut c = self.display_cache.lock().unwrap_or_else(|e| e.into_inner());
        if c.len() > 32 {
            c.clear();
        }
        c.insert(key, t.clone());
        Ok(t)
    }

    /// The display transform as an `size³` RGBA 3D LUT (upload with
    /// [`Lut3d::to_rgba16f_bytes`] and apply in the canvas shader).
    pub fn display_lut(&self, doc: &Document, size: usize) -> Result<Lut3d> {
        self.display_lut_with(doc, size, true, self.main_display)
    }

    /// [`ColorState::display_lut`], with or without the 32-bit preview (exposure/gamma), for
    /// `display`.
    fn display_lut_with(&self, doc: &Document, size: usize, hdr: bool, display: Option<u32>) -> Result<Lut3d> {
        if let Some(lut) = crate::proof_sim::display_lut_with(self, doc, size, hdr, display)? {
            return Ok(lut);
        }
        let t = self.display_transform_for(doc, display)?;
        Lut3d::from_transform(&t, size).map_err(cms_err)
    }

    /// View › 32-bit Preview Options of `doc` when they change the display (a 32-bit document
    /// with a non-default exposure or gamma).
    pub fn hdr_preview(&self, doc: &Document) -> Option<crate::proof_sim::HdrPreview> {
        if crate::proof_sim::hdr_active(self, doc) { self.hdr.get(&doc.id).copied() } else { None }
    }

    /// What the canvas should do for `doc`: `None` when the canvas values go to the screen
    /// unchanged (the document's display profile matches the monitor and neither Proof Colors,
    /// Gamut Warning nor a 32-bit preview is on), else an RGBA8 display LUT (`size`³, red fastest)
    /// mapping canvas texture values to the monitor, whose alpha is 255 where the colour is out
    /// of the proof gamut (only with Gamut Warning on).
    pub fn canvas_lut(&self, doc: &Document, size: usize) -> Result<Option<Vec<u8>>> {
        self.canvas_lut_with(doc, size, true, self.main_display)
    }

    /// [`ColorState::canvas_lut`] without the 32-bit preview, which the GPU canvas shader applies
    /// itself (see [`ColorState::hdr_preview`]) so that 32-bit values above 1.0, kept by its float
    /// texture, are exposed into range rather than clipped by the LUT's 0..1 domain.
    pub fn gpu_canvas_lut(&self, doc: &Document, size: usize) -> Result<Option<Vec<u8>>> {
        self.gpu_canvas_lut_for(doc, size, self.main_display)
    }

    /// [`ColorState::gpu_canvas_lut`] for a window on `display`.
    pub fn gpu_canvas_lut_for(&self, doc: &Document, size: usize, display: Option<u32>) -> Result<Option<Vec<u8>>> {
        self.canvas_lut_with(doc, size, false, display)
    }

    /// Accurate GPU representation of RGB matrix/TRC display transforms. Gamut warnings,
    /// proof simulations beyond profile conversion, and transforms containing a CLUT retain
    /// the existing 3D LUT path. The shader applies the 32-bit preview before this transform,
    /// just as it does before the display LUT.
    pub fn gpu_canvas_matrix_shaper_for(&self, doc: &Document, display: Option<u32>) -> Result<Option<craft_cms::GpuMatrixShaper>> {
        let proof = self.proof(doc.id);
        if proof.gamut_warning || (proof.enabled && proof.setup.kind != crate::proof_sim::ProofKind::Profile) {
            return Ok(None);
        }
        if !proof.enabled && self.canvas_display_for(doc, display)?.transform.is_none() {
            return Ok(None);
        }
        Ok(self.display_transform_for(doc, display)?.gpu_matrix_shaper())
    }

    fn canvas_lut_with(&self, doc: &Document, size: usize, hdr: bool, on: Option<u32>) -> Result<Option<Vec<u8>>> {
        let size = size.max(2);
        let pv = self.proof(doc.id);
        let display = self.canvas_display_for(doc, on)?;
        if !(pv.enabled || pv.gamut_warning || hdr && crate::proof_sim::hdr_active(self, doc)) {
            return display.transform.as_ref().map(|t| Lut3d::from_transform(t, size).map(|l| l.to_rgba8()).map_err(cms_err)).transpose();
        }
        let lut = self.display_lut_with(doc, size, hdr, on)?;
        let mut bytes = lut.to_rgba8();
        let check = if pv.gamut_warning { Some(GamutCheck::new(&display.source, &pv.setup.profile, pv.gamut_threshold).map_err(cms_err)?) } else { None };
        let s = (size - 1) as f32;
        for (i, px) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let rgb = [(i % size) as f32 / s, ((i / size) % size) as f32 / s, (i / (size * size)) as f32 / s];
            px[3] = if check.as_ref().is_some_and(|c| c.out_of_gamut(&rgb).unwrap_or(false)) { 255 } else { 0 };
        }
        Ok(Some(bytes))
    }
}

fn merge(mut a: Value, b: Value) -> Value {
    if let (Value::Object(a), Value::Object(b)) = (&mut a, b) {
        a.extend(b);
    }
    a
}

pub(crate) fn cms_err(e: craft_cms::CmsError) -> EngineError {
    EngineError::Other(format!("colour management: {e}"))
}

// ------------------------------------------------------------------ profiles

/// ICC colour space of a document mode.
pub fn mode_space(mode: ColorMode) -> ColorSpace {
    match mode {
        ColorMode::Grayscale | ColorMode::Bitmap | ColorMode::Duotone => ColorSpace::Gray,
        ColorMode::Cmyk => ColorSpace::Cmyk,
        ColorMode::Lab => ColorSpace::Lab,
        _ => ColorSpace::Rgb,
    }
}

fn space_mode(cs: ColorSpace) -> Option<ColorMode> {
    Some(match cs {
        ColorSpace::Rgb => ColorMode::Rgb,
        ColorSpace::Gray => ColorMode::Grayscale,
        ColorSpace::Cmyk => ColorMode::Cmyk,
        ColorSpace::Lab => ColorMode::Lab,
        _ => return None,
    })
}

/// Working (default) profile of a mode.
pub fn working_profile(mode: ColorMode) -> Arc<Profile> {
    Arc::new(craft_cms::builtin::default_for(mode_space(mode)).unwrap_or(Builtin::Srgb.profile()).clone())
}

/// Resolve an export copy's working profile under the session's existing profile-read gate.
/// The actual spec is authorized so an implicit working space cannot hide an ICC path.
pub(crate) fn export_working_profile(s: &Session, mode: ColorMode) -> Result<Arc<Profile>> {
    let _authorization = crate::jobs::render_authorization_scope(s.authorize);
    if let Some(spec) = s.color().settings.working_spec(mode_space(mode)) {
        crate::jobs::authorize_render_command("edit.profileInfo", &json!({"profile": spec}))?;
    }
    Ok(s.color().working(mode))
}

/// An explicit Artboards to Files profile request for a format that can carry these colours.
pub(crate) fn artboard_export_embeds_working_icc(p: &Value) -> bool {
    if p.get("iccProfile").and_then(Value::as_bool) != Some(true) {
        return false;
    }
    let format = p.get("format").and_then(Value::as_str).unwrap_or("png").trim_start_matches('.').to_ascii_lowercase();
    match format.as_str() {
        // The layered formats have their own writer. PNG-24 uses the ordinary PNG writer.
        "psd" | "psb" => true,
        "pdf" | "png8" | "png-8" => false,
        "png24" | "png-24" => photocraft_codecs::Format::Png.caps().write,
        // FileType::of allows a plain extension, not a filename or a path.
        ext if !ext.is_empty() && ext.bytes().all(|b| b.is_ascii_alphanumeric()) => photocraft_codecs::from_extension(ext).is_some_and(|format| {
            let caps = format.caps();
            caps.write && caps.icc
        }),
        _ => false,
    }
}

/// Refuse an export's implicit profile read before dispatch drops a floating selection.
pub(crate) fn check_export_working_profile(s: &Session, id: &str, p: &Value) -> Result<()> {
    if !matches!(id, "file.export.layersToFiles" | "file.export.artboardsToFiles" | "file.export.saveForWebLegacy" | "file.export.quickExport") {
        return Ok(());
    }
    let Some(st) = s.active() else { return Ok(()) };
    let doc = &st.doc;
    if doc.icc_profile.is_some() || !matches!(doc.mode, ColorMode::Rgb | ColorMode::Grayscale) {
        return Ok(());
    }
    let needed = match id {
        "file.export.layersToFiles" => p.get("iccProfile").and_then(Value::as_bool) == Some(true),
        "file.export.artboardsToFiles" => artboard_export_embeds_working_icc(p),
        "file.export.saveForWebLegacy" if doc.mode == ColorMode::Rgb => {
            let settings = crate::web_cmds::WebSettings::from_params(p, id)?;
            settings.embed_icc && !settings.convert_to_srgb
        }
        "file.export.quickExport" if doc.mode == ColorMode::Rgb => {
            let prefs = s.prefs().export.clone();
            let path =
                p.get("path").and_then(Value::as_str).filter(|path| !path.is_empty()).map(str::to_owned).or_else(|| crate::web_cmds::quick_export_target(s));
            let format = path.map(|path| {
                crate::file_cmds::extension(&path).unwrap_or_else(|| {
                    serde_json::to_value(prefs.quick_export_format).ok().and_then(|value| value.as_str().map(str::to_owned)).unwrap_or_default()
                })
            });
            !prefs.convert_to_srgb && format.as_deref() == Some("webp")
        }
        _ => false,
    };
    if needed {
        export_working_profile(s, doc.mode)?;
    }
    Ok(())
}

/// Parses ICC bytes, caching by allocation so repeated lookups for the same document are free.
pub fn profile_from_bytes(bytes: &Arc<Vec<u8>>) -> std::result::Result<Arc<Profile>, craft_cms::CmsError> {
    type Cache = Mutex<Vec<(Weak<Vec<u8>>, Arc<Profile>)>>;
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    {
        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
        c.retain(|(w, _)| w.strong_count() > 0);
        if let Some((_, p)) = c.iter().find(|(w, _)| w.as_ptr() == Arc::as_ptr(bytes)) {
            return Ok(p.clone());
        }
    }
    let p = Arc::new(Profile::parse(bytes)?);
    cache.lock().unwrap_or_else(|e| e.into_inner()).push((Arc::downgrade(bytes), p.clone()));
    Ok(p)
}

/// The document's embedded profile, when it parses and fits its mode.
pub(crate) fn embedded_profile(doc: &Document) -> Option<Arc<Profile>> {
    doc.icc_profile.as_ref().and_then(|b| profile_from_bytes(b).ok()).filter(|p| p.color_space == mode_space(doc.mode))
}

/// The document's profile: its embedded profile when it parses and matches the mode,
/// otherwise the mode's working profile.
pub fn document_profile(doc: &Document) -> Arc<Profile> {
    doc.icc_profile
        .as_ref()
        .and_then(|b| profile_from_bytes(b).ok())
        .filter(|p| p.color_space == mode_space(doc.mode))
        .unwrap_or_else(|| working_profile(doc.mode))
}

/// A swatch colour (straight RGB in the RGB working space, as the foreground and background hold
/// it) as the active document takes it. In a Grayscale document that is the colour's gray with the
/// sRGB tone curve (sGray), through `craft-cms` (relative colorimetric with black point
/// compensation), returned as equal R, G and B so the pixel conversion keeps it: RGB 0,200,0
/// becomes gray 172, as the reference paints it (173, measured), not its Rec.601 luma 117 (#11940).
/// The reference's swatch conversion doesn't follow the document's Dot Gain curve (that gives 153),
/// so pixel conversions such as Image › Mode › Grayscale keep using the document's profile. Other
/// modes, and a failed conversion, keep the colour. So do Grayscale documents outside the default
/// gray working space, which #11940 did not measure: a Working Gray other than Dot Gain 20 %, or a
/// document tagged with a gray profile other than that one. An 8-bit Monotone document (one ink)
/// takes the colour's gray with a gamma 2.2 curve instead, which fits the reference's values there
/// (RGB 200,30,30 / 30,30,200 / 140,140,140 become 104 / 64 / 139; sGray gives 104 / 61 / 140),
/// not its luma 81 (#17478). Duotones with more inks and 16-bit Duotones were not measured.
pub fn swatch_in_doc(s: &Session, c: [f32; 4]) -> [f32; 4] {
    let Some((st, target)) = s.active().and_then(|st| swatch_gray(&st.doc).map(|t| (st, t))) else { return c };
    let default_gray = Builtin::DotGain20Compat;
    if s.color().settings.working_gray != default_gray.id() || document_profile(&st.doc).content_hash() != default_gray.profile().content_hash() {
        return c;
    }
    swatch_to_gray(target, c).unwrap_or(c)
}

/// A swatch colour's gray with the sRGB tone curve (sGray), the conversion [`swatch_in_doc`] makes in a Grayscale
/// document, as equal R, G and B. None outside the default Working Gray (Dot Gain 20 %) or when the conversion fails.
pub fn swatch_sgray(s: &Session, c: [f32; 4]) -> Option<[f32; 4]> {
    if s.color().settings.working_gray != Builtin::DotGain20Compat.id() {
        return None;
    }
    swatch_to_gray(Builtin::SGray, c)
}

/// A swatch colour converted to the gray profile `target` (relative colorimetric with black point compensation), as
/// equal R, G and B; None when the conversion fails.
fn swatch_to_gray(target: Builtin, c: [f32; 4]) -> Option<[f32; 4]> {
    let opts = craft_cms::TransformOptions { intent: Intent::RelativeColorimetric, bpc: true, ..Default::default() };
    let t = craft_cms::cached(&working_profile(ColorMode::Rgb), &Arc::new(target.profile().clone()), opts).ok()?;
    let mut out = [0.0f32; 16];
    t.eval(&[c[0], c[1], c[2]], &mut out).ok()?;
    let g = out[0];
    g.is_finite().then(|| {
        let g = g.clamp(0.0, 1.0);
        [g, g, g, c[3]]
    })
}

/// The gray [`swatch_in_doc`] converts swatches to: sGray in Grayscale, gamma 2.2 in 8-bit Monotone.
fn swatch_gray(doc: &Document) -> Option<Builtin> {
    match doc.mode {
        ColorMode::Grayscale => Some(Builtin::SGray),
        ColorMode::Duotone if doc.depth == SampleType::U8 && doc.duotone.as_ref().is_some_and(|d| d.inks.len() == 1) => Some(Builtin::GrayGamma22),
        _ => None,
    }
}

/// Profile describing the compositor's RGB output for this document (see the module docs).
pub fn composite_profile(doc: &Document) -> Arc<Profile> {
    match mode_space(doc.mode) {
        ColorSpace::Rgb => document_profile(doc),
        ColorSpace::Gray => {
            let p = document_profile(doc);
            // sGray is a TRC profile, so its RGB view always exists; sRGB is the last resort.
            p.gray_as_rgb().or_else(|| Builtin::SGray.profile().gray_as_rgb()).map(Arc::new).unwrap_or_else(|| Arc::new(Builtin::Srgb.profile().clone()))
        }
        _ => Arc::new(Builtin::Srgb.profile().clone()),
    }
}

/// Resolves a profile parameter: a built-in id/alias/description, `"working"` (with `mode`),
/// `"document"`, or a path to an `.icc`/`.icm` file.
pub fn resolve_profile(spec: &str, doc: Option<&Document>, mode: Option<ColorMode>) -> Result<Arc<Profile>> {
    match spec {
        "working" | "default" => {
            let m = mode.or(doc.map(|d| d.mode)).unwrap_or(ColorMode::Rgb);
            return Ok(working_profile(m));
        }
        "working-cmyk" | "workingCmyk" => return Ok(working_profile(ColorMode::Cmyk)),
        "working-rgb" | "workingRgb" => return Ok(working_profile(ColorMode::Rgb)),
        "working-gray" | "workingGray" => return Ok(working_profile(ColorMode::Grayscale)),
        "document" => return doc.map(document_profile).ok_or(EngineError::NoDocument),
        _ => {}
    }
    if let Some(b) = Builtin::from_id(spec) {
        return Ok(Arc::new(b.profile().clone()));
    }
    let lower = spec.to_ascii_lowercase();
    if lower.ends_with(".icc") || lower.ends_with(".icm") || spec.contains('/') || spec.contains('\\') {
        // Regular files only: a device or FIFO path would be read until it ends, which it never does.
        let bytes = crate::file_cmds::read_file(spec).map_err(|e| EngineError::Other(format!("cannot read profile `{spec}`: {e}")))?;
        return Profile::parse(&bytes).map(Arc::new).map_err(cms_err);
    }
    let ids: Vec<&str> = Builtin::ALL.iter().map(|b| b.id()).collect();
    Err(EngineError::Other(format!("unknown profile `{spec}` (built-ins: {}, or a path to an .icc file)", ids.join(", "))))
}

fn intent_param(p: &Value) -> Result<Intent> {
    intent_or(p, Intent::RelativeColorimetric)
}

fn intent_or(p: &Value, default: Intent) -> Result<Intent> {
    match p.get("intent").and_then(Value::as_str) {
        None => Ok(default),
        Some(s) => Intent::parse(s).ok_or_else(|| EngineError::Other(format!("unknown intent `{s}` (perceptual|relative|saturation|absolute)"))),
    }
}

fn bool_param(p: &Value, k: &str, d: bool) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(d)
}

fn profile_json(p: &Profile) -> Value {
    json!({
        "description": p.description,
        "colorSpace": format!("{:?}", p.color_space),
        "class": format!("{:?}", p.class),
        "version": format!("{}.{}", p.version.0, p.version.1 >> 4),
        "bytes": p.to_bytes().len(),
        "lut": p.a2b.iter().any(Option::is_some),
        "intents": Intent::ALL.iter().filter(|i| p.supports_intent(**i, false)).map(|i| i.id()).collect::<Vec<_>>(),
    })
}

// ------------------------------------------------------------------ conversion

/// Converts one surface's colour channels with `t` into `to` (alpha copied). Surfaces whose
/// model is not `from` fall back to the generic per-pixel conversion.
pub fn convert_surface(s: &Surface, from: ColorMode, to: PixelFormat, t: &Transform) -> Surface {
    let sf = s.format();
    if sf.mode != from || t.inputs() != sf.mode.color_channels() || t.outputs() != to.mode.color_channels() || sf.alpha != to.alpha {
        return s.convert(to);
    }
    let (ss, ds) = (sf.channels(), to.channels());
    let to = PixelFormat { sample: sf.sample, ..to };
    // Default (untouched) pixel.
    let dp = s.default_pixel();
    let mut dpo = vec![0.0f32; ds];
    // The channel counts were matched to the transform above, so neither conversion below is refused.
    let _ = t.convert_f32(&dp, ss, &mut dpo, ds, true);
    let mut out = Surface::with_default(to, &dpo);
    // Convert every distinct tile once, in one parallel pass into a staging buffer, then store
    // them. Coordinates that share a tile (a filled background) share the converted one (#4531).
    let mut distinct: Vec<std::sync::Arc<photocraft_raster::Tile>> = Vec::new();
    let mut slot: std::collections::HashMap<*const photocraft_raster::Tile, usize> = std::collections::HashMap::new();
    let tiles: Vec<(photocraft_geom::TileCoord, usize)> = s
        .tiles()
        .map(|(c, tile)| {
            let i = *slot.entry(std::sync::Arc::as_ptr(tile)).or_insert_with(|| {
                distinct.push(tile.clone());
                distinct.len() - 1
            });
            (*c, i)
        })
        .collect();
    let tile_px = (photocraft_geom::TILE_SIZE * photocraft_geom::TILE_SIZE) as usize;
    let dst_len = tile_px * to.bytes_per_pixel();
    let kind = match sf.sample {
        SampleType::U8 => SampleKind::U8,
        SampleType::U16 => SampleKind::U16,
        SampleType::F32 => SampleKind::F32,
    };
    let mut converted = Vec::with_capacity(distinct.len());
    for batch in distinct.chunks(32) {
        let mut staging = vec![0u8; dst_len * batch.len()];
        {
            let sources: Vec<_> = batch.iter().map(|tile| tile.bytes()).collect();
            let jobs: Vec<(&[u8], &mut [u8])> = sources.iter().map(|bytes| &**bytes).zip(staging.chunks_mut(dst_len.max(1))).collect();
            let _ = t.convert_bytes_many(kind, jobs, ss, ds, true);
        }
        for bytes in staging.chunks(dst_len.max(1)) {
            let coord = photocraft_geom::TileCoord::new(0, 0);
            let mut surface = Surface::new(to);
            surface.tile_mut(coord).bytes_mut().copy_from_slice(bytes);
            converted.push(surface.tile(coord).cloned());
        }
    }
    for (coord, index) in tiles {
        if let Some(Some(tile)) = converted.get(index) {
            out.put_tiles([(coord, tile.clone())]);
        }
    }
    out
}

/// Converts a colour value that is in `from` (the document's old mode) to the new mode.
fn convert_color(c: &mut Color, from: ColorMode, to: ColorMode, t: &Transform) {
    if c.mode != from {
        return;
    }
    let n = from.color_channels();
    let mut o = [0.0f32; 16];
    // A transform that does not take this colour's channels leaves the colour as it is.
    if t.eval(&c.c[..n], &mut o).is_err() {
        return;
    }
    let m = to.color_channels();
    let mut nc = [0.0f32; 4];
    for (d, v) in nc.iter_mut().zip(&o[..m.min(4)]) {
        *d = v.clamp(0.0, 1.0);
    }
    c.mode = to;
    c.c = nc;
}

fn convert_fill(f: &mut Fill, from: ColorMode, cc: &mut dyn FnMut(&mut Color)) {
    match f {
        Fill::Solid(c) => cc(c),
        Fill::Gradient { stops, opacity_stops, interpolation, .. } => convert_gradient(stops, opacity_stops, interpolation.as_deref_mut(), from, cc),
        Fill::Pattern { .. } => {}
    }
}

/// Converts a gradient's rendered stops and Photoshop's own gradient kept with them (#13557).
/// While the rendered stops are still that gradient baked, they are baked again from the
/// converted gradient, so a save still writes it: converting the dense baked stops one by one
/// does not give exactly the converted gradient baked. Otherwise (no kept gradient, or stops
/// edited since) both are converted as they are.
///
/// `from` is the document's old mode, the only one `cc` converts. Kept stops in another model
/// (Lab stops of a method other than Classic, which bake into stops in `from`) are first brought
/// into `from` as baking reads them, so the rendered stops baked again are converted too.
fn convert_gradient(
    stops: &mut Vec<(f32, Color)>,
    opacity: &[(f32, f32)],
    source: Option<&mut photocraft_doc::effects::GradientInterpolation>,
    from: ColorMode,
    cc: &mut dyn FnMut(&mut Color),
) {
    let Some(source) = source else {
        stops.iter_mut().for_each(|s| cc(&mut s.1));
        return;
    };
    let baked = photocraft_io::gradient_bake::interpolation_matches(source, stops, opacity);
    if baked && stops.iter().any(|s| s.1.mode == from) {
        source.stops.iter_mut().filter(|s| s.1.mode != from).for_each(|s| s.1 = s.1.in_mode(from));
    }
    source.stops.iter_mut().for_each(|s| cc(&mut s.1));
    if baked {
        *stops = photocraft_io::gradient_bake::bake_interpolation(source);
    } else {
        stops.iter_mut().for_each(|s| cc(&mut s.1));
    }
}

/// Applies `cc` to every colour value of `l` (fill, text, shape and effect colours), recursing
/// into groups. `from` is the mode whose colours `cc` converts.
fn convert_layer_colors(l: &mut Layer, from: ColorMode, cc: &mut dyn FnMut(&mut Color)) {
    let mut touched_fx = false;
    for e in &mut l.effects.items {
        touched_fx = true;
        match e {
            Effect::DropShadow(s) | Effect::InnerShadow(s) => cc(&mut s.color),
            Effect::OuterGlow(g) | Effect::InnerGlow(g) => paint_colors(&mut g.paint, cc),
            Effect::Stroke(s) => paint_colors(&mut s.paint, cc),
            Effect::ColorOverlay { color, .. } => cc(color),
            Effect::GradientOverlay { gradient, interpolation, .. } => {
                convert_gradient(&mut gradient.stops, &gradient.opacity_stops, interpolation.as_mut(), from, cc);
            }
            Effect::Satin(s) => cc(&mut s.color),
            Effect::BevelEmboss(b) => {
                cc(&mut b.highlight_color);
                cc(&mut b.shadow_color);
            }
            Effect::PatternOverlay { .. } => {}
        }
    }
    let _ = touched_fx;
    match &mut l.content {
        LayerContent::Fill(f) => convert_fill(f, from, cc),
        LayerContent::Text(tx) => {
            cc(&mut tx.color);
            for r in &mut tx.runs {
                cc(&mut r.style.color);
            }
        }
        LayerContent::Shape(sh) => {
            if let Some(f) = &mut sh.fill {
                convert_fill(f, from, cc);
            }
            if let Some(s) = &mut sh.stroke {
                convert_fill(&mut s.paint, from, cc);
            }
        }
        LayerContent::Group(g) => {
            for c in &mut g.children {
                convert_layer_colors(c, from, cc);
            }
        }
        _ => {}
    }
}

/// Applies `cc` to every colour a type style sets (character styles, paragraph styles and Basic
/// Paragraph), so type converted with its document still matches its styles instead of showing
/// a local override.
fn convert_style_colors(st: &mut TextStyles, cc: &mut dyn FnMut(&mut Color)) {
    let sets = st
        .character
        .iter_mut()
        .map(|c| &mut c.attrs)
        .chain(st.paragraph.iter_mut().chain([&mut st.basic]).flat_map(|p| [&mut p.para_attrs, &mut p.char_attrs]));
    for attrs in sets {
        for v in attrs.values_mut().filter(|v| v.is_object()) {
            let Ok(mut c) = serde_json::from_value::<Color>(v.clone()) else { continue };
            cc(&mut c);
            if let Ok(n) = serde_json::to_value(c) {
                *v = n;
            }
        }
    }
}

fn paint_colors(p: &mut FxPaint, cc: &mut dyn FnMut(&mut Color)) {
    match p {
        FxPaint::Color(c) => cc(c),
        FxPaint::Gradient(g) => g.stops.iter_mut().for_each(|s| cc(&mut s.1)),
        FxPaint::Pattern { .. } => {}
    }
}

/// Converts every pixel layer (and cached text/shape/smart pixels and fill caches) of `doc`
/// from its profile to `dst`, switching the mode to `dst`'s colour space. Masks, alpha
/// channels and the selection are untouched; fill, text, shape and effect colours are
/// converted. A Duotone document going to a colour space starts from its ink colours
/// ([`ink_duotone`]). The document is tagged with `dst`.
pub fn convert_document(doc: &mut Document, dst: &Profile, intent: Intent, bpc: bool) -> Result<()> {
    let untagged = working_profile(doc.mode);
    convert_document_from(doc, &untagged, dst, intent, bpc)
}

/// [`convert_document`] with the profile an untagged document is taken in given explicitly: for a
/// session that is Color Settings' working space, which the free function cannot know (#14224).
/// Only that fallback changes: a document with a usable embedded profile converts from it, read
/// after [`ink_duotone`] has turned a Duotone one into sRGB, exactly as [`convert_document`] does.
pub fn convert_document_from(doc: &mut Document, untagged: &Profile, dst: &Profile, intent: Intent, bpc: bool) -> Result<()> {
    let to_mode = space_mode(dst.color_space).ok_or_else(|| EngineError::Other(format!("cannot convert to a {:?} profile", dst.color_space)))?;
    if to_mode != ColorMode::Grayscale {
        ink_duotone(doc);
    }
    let embedded = embedded_profile(doc);
    let src: &Profile = embedded.as_deref().unwrap_or(untagged);
    let from_mode = doc.pixel_format().mode;
    let t = Transform::new(src, dst, intent, bpc).map_err(cms_err)?;
    let fmt = PixelFormat::new(to_mode, doc.depth, true);
    crate::image_cmds::for_each_surface(&mut doc.layers, false, &mut |surf, _| {
        let f = PixelFormat { alpha: surf.format().alpha, ..fmt };
        *surf = convert_surface(surf, from_mode, f, &t);
    });
    for l in &mut doc.layers {
        convert_layer_colors(l, from_mode, &mut |c| convert_color(c, from_mode, to_mode, &t));
        // Preserved PSD blocks describing colours in the old mode no longer apply.
    }
    convert_style_colors(&mut doc.text_styles, &mut |c| convert_color(c, from_mode, to_mode, &t));
    doc.mode = to_mode;
    doc.icc_profile = Some(dst.to_bytes());
    // Leaving Indexed / Duotone: the palette and inks no longer apply.
    doc.color_table = None;
    doc.duotone = None;
    Ok(())
}

/// Turns a Duotone document into the sRGB document it displays as: every gray pixel and colour
/// value becomes its printed ink colour ([`Duotone::render`], sRGB like the inks), so converting
/// to a colour mode keeps the inks' look, as Photoshop converts them to their equivalents.
/// Other documents (and Duotone without inks) are left alone.
fn ink_duotone(doc: &mut Document) {
    if doc.mode != ColorMode::Duotone {
        return;
    }
    let Some(d) = doc.duotone.take_if(|d| !d.inks.is_empty()) else { return };
    crate::image_cmds::for_each_surface(&mut doc.layers, false, &mut |surf, _| *surf = ink_surface(surf, &d));
    for l in &mut doc.layers {
        convert_layer_colors(l, ColorMode::Duotone, &mut |c| {
            if matches!(c.mode, ColorMode::Grayscale | ColorMode::Duotone) {
                let [r, g, b] = d.render(c.c[0]);
                *c = Color::rgba(r, g, b, c.alpha);
            }
        });
    }
    convert_style_colors(&mut doc.text_styles, &mut |c| {
        if matches!(c.mode, ColorMode::Grayscale | ColorMode::Duotone) {
            let [r, g, b] = d.render(c.c[0]);
            *c = Color::rgba(r, g, b, c.alpha);
        }
    });
    doc.mode = ColorMode::Rgb;
    doc.icc_profile = Some(Builtin::Srgb.profile().to_bytes());
}

/// The RGB surface of a gray surface's ink colours (same depth and alpha), one parallel pass
/// over the tiles. Non-gray surfaces are returned unchanged.
fn ink_surface(s: &Surface, d: &Duotone) -> Surface {
    use rayon::prelude::*;
    let sf = s.format();
    if sf.mode != ColorMode::Grayscale {
        return s.clone();
    }
    let to = PixelFormat { mode: ColorMode::Rgb, ..sf };
    let (ss, ds) = (sf.channels(), to.channels());
    let ink = |src: &[f32], out: &mut [f32]| {
        let [r, g, b] = d.render(src.first().copied().unwrap_or(0.0));
        for (o, v) in out.iter_mut().zip([r, g, b].into_iter().chain(src.get(1).copied())) {
            *o = v;
        }
    };
    let mut dp = vec![0.0f32; ds];
    ink(&s.default_pixel(), &mut dp);
    let mut out = Surface::with_default(to, &dp);
    let tiles: Vec<_> = s.tiles().map(|(c, t)| (*c, t.clone())).collect();
    let inked: Vec<Vec<u8>> = tiles
        .par_iter()
        .map(|(_, t)| {
            let src = t.bytes();
            let n = src.len() / sf.bytes_per_pixel().max(1);
            let mut dst = vec![0u8; n * to.bytes_per_pixel()];
            let (mut px, mut o) = ([0.0f32; 2], [0.0f32; 4]);
            for i in 0..n {
                for (k, v) in px.iter_mut().enumerate().take(ss) {
                    *v = photocraft_color::read_sample(&src, sf.sample, i * ss + k);
                }
                ink(&px[..ss], &mut o[..ds]);
                for (k, v) in o.iter().enumerate().take(ds) {
                    photocraft_color::write_sample(&mut dst, to.sample, i * ds + k, *v);
                }
            }
            dst
        })
        .collect();
    for ((c, _), bytes) in tiles.iter().zip(inked) {
        let mut tile = out.tile_mut(*c).bytes_mut();
        if tile.len() == bytes.len() {
            tile.copy_from_slice(&bytes);
        }
    }
    out
}

/// Image › Mode › RGB/Grayscale/CMYK/Lab through the CMS. Params: `profile` (destination,
/// default the mode's working profile; Indexed→RGB without an explicit profile instead expands
/// the already-RGB storage without changing its encoded samples or ICC bytes), `intent`
/// (default relative), `bpc` (default true).
pub fn convert_mode(s: &mut Session, mode: ColorMode, p: &Value) -> Result<Value> {
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    if doc.mode == ColorMode::Multichannel && mode != ColorMode::Multichannel {
        return crate::multichannel_cmds::convert_from(s, mode, p);
    }
    if doc.mode == mode && p.get("profile").is_none() {
        return Ok(Value::Null);
    }
    let preserve_indexed_rgb = p.get("profile").and_then(Value::as_str).is_none()
        && doc.mode == ColorMode::Indexed
        && mode == ColorMode::Rgb
        && doc.icc_profile.as_ref().is_none_or(|bytes| profile_from_bytes(bytes).ok().is_some_and(|p| p.color_space == ColorSpace::Rgb));
    let dst = match p.get("profile").and_then(Value::as_str) {
        Some(spec) => s.color().resolve(spec, Some(doc), Some(mode))?,
        // Indexed → RGB keeps its samples and its ICC bytes, so the space of the document that
        // results is its embedded profile, or the working space of Color Settings when it carries
        // none - the same space the canvas shows it in (#14224).
        None if preserve_indexed_rgb => embedded_profile(doc).unwrap_or_else(|| s.color().working(ColorMode::Rgb)),
        None => s.color().working(mode),
    };
    if space_mode(dst.color_space)
        != Some(match mode {
            ColorMode::Bitmap | ColorMode::Duotone => ColorMode::Grayscale,
            ColorMode::Indexed | ColorMode::Multichannel => ColorMode::Rgb,
            m => m,
        })
    {
        return Err(EngineError::Other(format!("profile `{}` is {:?}, not {mode:?}", dst.description, dst.color_space)));
    }
    let intent = intent_or(p, s.color().settings.intent())?;
    let bpc = bool_param(p, "bpc", s.color().settings.bpc);
    // An untagged document starts in Color Settings' working space, the space the canvas shows it
    // in, not in the mode's built-in default (#14224).
    let untagged = s.color().untagged_profile(doc);
    if preserve_indexed_rgb {
        s.edit("Mode Change", |doc, _| {
            doc.mode = ColorMode::Rgb;
            doc.color_table = None;
            doc.duotone = None;
            Ok(())
        })?;
    } else {
        s.edit("Mode Change", |doc, active| {
            if matches!(mode, ColorMode::Grayscale | ColorMode::Cmyk | ColorMode::Lab) && crate::image_cmds::has_rgb8_vibrance(doc) {
                if mode == ColorMode::Grayscale && crate::image_cmds::mode_change_flatten(p, "image.mode.grayscale")? {
                    flatten_for_conversion(doc, active, "image.mode.grayscale")?;
                } else {
                    crate::image_cmds::discard_mode_vibrance(doc, active);
                }
            }
            convert_document_from(doc, &untagged, &dst, intent, bpc)
        })?;
    }
    Ok(json!({ "profile": dst.description, "intent": intent.id(), "bpc": bpc }))
}

// ------------------------------------------------------------------ gamut

/// Out-of-gamut mask of the document composite against `setup`'s profile: one byte per
/// canvas pixel (255 = out of gamut, transparent pixels never are), plus the count. Judged in the
/// composite profile of the mode, as the free [`composite_profile`] describes it; a session judges
/// in [`ColorState::composite_profile`] instead, the space the canvas shows ([`ColorState::gamut_mask`],
/// #14224).
pub fn gamut_mask(doc: &Document, setup: &ProofSetup, threshold: f32) -> Result<(Vec<u8>, usize)> {
    gamut_mask_against(doc, &composite_profile(doc), setup, threshold)
}

fn gamut_mask_against(doc: &Document, source: &Profile, setup: &ProofSetup, threshold: f32) -> Result<(Vec<u8>, usize)> {
    let check = GamutCheck::new(source, &setup.profile, threshold).map_err(cms_err)?;
    let buf = photocraft_compose::flatten(doc);
    let mut mask = vec![0u8; buf.px.len()];
    let count = check.mask_rgba(&buf.px, &mut mask).map_err(cms_err)?;
    Ok((mask, count))
}

// ------------------------------------------------------------------ commands

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document open".into())
}

/// Edit > Convert to Profile: a document open, and not in Bitmap mode, where the reference
/// application greys it (#14263).
fn convert_profile_enabled(s: &Session) -> std::result::Result<(), String> {
    let doc = &s.active().ok_or("no document open")?.doc;
    if doc.mode == ColorMode::Bitmap {
        return Err("Convert to Profile is not available for Bitmap documents".into());
    }
    Ok(())
}

/// Assign Profile is greyed for Lab, Bitmap and Multichannel documents, as in the reference
/// application, and a script that runs it there fails (#14238). Convert to Profile is greyed
/// for Bitmap only ([`convert_profile_enabled`]): it stays enabled for Lab and Multichannel.
fn assign_profile_enabled(s: &Session) -> std::result::Result<(), String> {
    let doc = &s.active().ok_or_else(|| "no document open".to_string())?.doc;
    let mode = match doc.mode {
        ColorMode::Lab => "Lab",
        ColorMode::Bitmap => "Bitmap",
        ColorMode::Multichannel => "Multichannel",
        _ => return Ok(()),
    };
    Err(format!("not available in {mode} mode"))
}

fn always(_: &Session) -> std::result::Result<(), String> {
    Ok(())
}

fn assign_profile(s: &mut Session, p: &Value) -> Result<Value> {
    let spec =
        p.get("profile").and_then(Value::as_str).ok_or_else(|| EngineError::BadParams { cmd: "edit.assignProfile".into(), msg: "missing `profile`".into() })?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let bytes = if spec == "none" {
        None
    } else {
        let prof = s.color().resolve(spec, Some(doc), None)?;
        if prof.color_space != mode_space(doc.mode) {
            return Err(EngineError::Other(format!("profile `{}` is {:?}; the document is {:?}", prof.description, prof.color_space, doc.mode)));
        }
        if doc.depth == SampleType::F32 { Some(linear_variant(&prof)?) } else { Some(prof.to_bytes()) }
    };
    let desc = match &bytes {
        Some(b) => profile_from_bytes(b).map(|p| p.description.clone()).unwrap_or_default(),
        None => "none".into(),
    };
    s.edit("Assign Profile", |doc, _| {
        doc.icc_profile = bytes;
        Ok(())
    })?;
    Ok(json!({ "profile": desc }))
}

/// Whether a tone curve is linear: the identity, or any gamma, parametric or table form that evaluates as one
/// (`Curve::is_identity` is false for every parametric curve above type 0, even `[1, 1, 0, 1, 0, 0, 0]`).
fn curve_is_linear(c: &craft_cms::Curve) -> bool {
    use craft_cms::Curve;
    const EPS: f64 = 1e-9;
    match c {
        // Gamma 1, a type 0 curve with g = 1 and a table whose every entry is on the diagonal.
        Curve::Identity | Curve::Gamma(_) | Curve::Table(_) => c.is_identity(),
        Curve::Parametric { kind: 0, .. } => c.is_identity(),
        // Types 1-4 are two branches split at `d` (types 1 and 2 at -b/a): the upper `(a x + b)^g + e`, the lower
        // constant (1, 2) or `c x + f` (3, 4). Each branch that covers part of [0, 1] must itself be the identity; the
        // branches are checked from their parameters, not by probing the curve, so a short piece can't hide.
        Curve::Parametric { kind, p } => {
            let [g, a, b, cc, d, e, f] = *p;
            let (split, upper_offset) = match kind {
                1 => (if a != 0.0 { -b / a } else { f64::INFINITY }, 0.0),
                2 => (if a != 0.0 { -b / a } else { f64::INFINITY }, cc),
                3 => (d, 0.0),
                _ => (d, e),
            };
            let lower_len = split.clamp(0.0, 1.0);
            // The evaluator clamps a power base at or below zero, so `a x + b` must stay nonnegative over the branch
            // for the offsets to cancel: at its lower end, `a x + b` with `a = 1`.
            let upper_start = split.clamp(0.0, 1.0);
            // The evaluator takes the upper branch from the split on, inclusive, so a split at 1 still evaluates x = 1 on it.
            let upper_ok = split > 1.0 || ((g - 1.0).abs() < EPS && (a - 1.0).abs() < EPS && (b + upper_offset).abs() < EPS && upper_start + b >= -EPS);
            let lower_ok = lower_len <= 0.0 || (matches!(kind, 3 | 4) && (cc - 1.0).abs() < EPS && (if *kind == 4 { f } else { 0.0 }).abs() < EPS);
            upper_ok && lower_ok
        }
    }
}

/// Whether `emb` is the linear variant of the working profile `working` (what a 32-bit document is tagged with after
/// Assign Profile, #14239): such a document is kept as it is when reopened, not offered a conversion to the working space.
fn is_linear_variant_of(emb: &Profile, working: &Profile) -> bool {
    linear_variant(working).ok().and_then(|b| profile_from_bytes(&b).ok()).is_some_and(|v| emb.same_colors(&v))
}

/// The profile a 32-bit document is tagged with when `prof` is assigned (#14239): 32-bit samples are linear, so an
/// RGB or Gray matrix/TRC profile becomes its linear variant (same primaries and white point, tone curves of gamma
/// 1.0), named "<description> (Linear RGB Profile)" or "(Linear Grayscale Profile)". A profile that is already linear,
/// or of another colour space, is kept as it is; an RGB or Gray profile with only lookup tables (no tone curves)
/// can't be made linear and is refused.
fn linear_variant(prof: &Profile) -> Result<Arc<Vec<u8>>> {
    let suffix = match prof.color_space {
        ColorSpace::Rgb => "Linear RGB Profile",
        ColorSpace::Gray => "Linear Grayscale Profile",
        _ => return Ok(prof.to_bytes()),
    };
    // The shaper of the profile's own colour space: matrix and curves for RGB, the grey curve for Gray. A stray tag of
    // the other kind doesn't make a profile convertible (CodeRabbit on #16083).
    let shaper = match prof.color_space {
        ColorSpace::Rgb => prof.matrix.is_some() && prof.trc.is_some(),
        _ => prof.gray_trc.is_some(),
    };
    if !shaper {
        return Err(EngineError::Other(format!("profile `{}` is built from lookup tables and has no linear variant for a 32-bit document", prof.description)));
    }
    let curves: Vec<&craft_cms::Curve> = match prof.color_space {
        ColorSpace::Rgb => prof.trc.iter().flatten().collect(),
        _ => prof.gray_trc.iter().collect(),
    };
    // Already linear: kept as it is, unless lookup tables are present, which the conversion uses before the curves
    // and which are removed below.
    let has_tables = prof.a2b.iter().chain(prof.b2a.iter()).any(Option::is_some);
    if !has_tables && curves.into_iter().all(curve_is_linear) {
        return Ok(prof.to_bytes());
    }
    let mut linear = prof.clone();
    if let Some(trc) = linear.trc.as_mut() {
        *trc = std::array::from_fn(|_| craft_cms::Curve::Gamma(1.0));
    }
    if linear.gray_trc.is_some() {
        linear.gray_trc = Some(craft_cms::Curve::Gamma(1.0));
    }
    // Tables made for the gamma-encoded curves would no longer match: the variant is matrix/TRC only.
    linear.a2b = [None, None, None];
    linear.b2a = [None, None, None];
    linear.description = format!("{} ({suffix})", prof.description);
    let linear = linear.with_encoded_bytes();
    // The tables are gone, so the matrix has to carry both directions: a profile whose tables made it usable but whose
    // matrix is singular must be refused before the tag changes (CodeRabbit on #16083).
    let intent = Intent::RelativeColorimetric;
    if linear.pcs_to_device(intent).is_err() || linear.device_to_pcs(intent).is_err() {
        return Err(EngineError::Other(format!("profile `{}` has no usable linear variant for a 32-bit document", prof.description)));
    }
    Ok(linear.to_bytes())
}

/// Read opt-in destructive profile options without accepting malformed values as defaults.
fn profile_option(p: &Value, key: &str) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(value) => Err(EngineError::BadParams { cmd: "edit.convertToProfile".into(), msg: format!("`{key}` must be true or false, not {value}") }),
    }
}

/// Prepare displayed Smart pixels, refreshing only absent caches before a destructive edit.
pub(crate) fn prepare_profile_smart_layers(doc: &mut Document, rasterize: bool) -> Result<()> {
    let ids = {
        let mut pending = crate::allocation::capacity(doc.layers.len(), "preparing placed layers for profile conversion")?;
        pending.extend(doc.layers.iter().rev().map(|layer| (layer, true)));
        let mut ids = Vec::new();
        while let Some((layer, parent_visible)) = pending.pop() {
            let visible = parent_visible && layer.visible;
            if (rasterize || visible) && matches!(layer.content, LayerContent::Smart(_)) {
                ids.try_reserve(1).map_err(|_| EngineError::Other("not enough memory to prepare placed layers for profile conversion".into()))?;
                ids.push(layer.id);
            }
            if let Some(children) = layer.children() {
                pending
                    .try_reserve(children.len())
                    .map_err(|_| EngineError::Other("not enough memory to prepare placed layers for profile conversion".into()))?;
                pending.extend(children.iter().rev().map(|child| (child, visible)));
            }
        }
        ids
    };
    let format = doc.pixel_format();
    for id in ids {
        let mut layer = doc.layer(id).cloned().ok_or(EngineError::NoLayer(id))?;
        if matches!(&layer.content, LayerContent::Smart(smart) if smart.cache.is_none()) {
            crate::smart_cmds::refresh_layer(doc, &mut layer)?;
        }
        let LayerContent::Smart(smart) = &layer.content else { return Err(EngineError::NoLayer(id)) };
        let surface =
            smart.cache.clone().ok_or_else(|| EngineError::Other(format!("could not render placed layer `{}` for profile conversion", layer.name)))?;
        let target = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if rasterize {
            target.content = LayerContent::Raster(if surface.format() == format { surface } else { surface.convert(format) });
            target.psd_blocks.retain(|(key, _)| key != b"SoLd" && key != b"SoLE" && key != b"PlLd");
        } else {
            target.content = layer.content;
        }
    }
    Ok(())
}

/// Flatten in the source space so conversion preserves the composited appearance.
pub(crate) fn flatten_for_conversion(doc: &mut Document, active: &mut Option<photocraft_doc::LayerId>, cmd: &str) -> Result<()> {
    crate::file_cmds::check_flattenable(doc, cmd)?;
    prepare_profile_smart_layers(doc, false)?;
    let format = doc.pixel_format();
    let surface = photocraft_compose::flatten_to_surface(doc, format, Some([1.0, 1.0, 1.0]));
    let mut background = Layer::raster("Background", format);
    background.locks.transparency = true;
    background.locks.position = true;
    *crate::pixels_mut(&mut background)? = surface;
    *active = Some(background.id);
    doc.layers = vec![background].into();
    Ok(())
}

/// Whether the measured RGB8-to-Gray conversion needs the UI's adjustment-layer question.
/// Resolve the actual destination, including working spaces and installed profiles.
pub fn convert_profile_needs_adjustment_warning(s: &Session, p: &Value) -> Result<bool> {
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    if doc.mode != ColorMode::Rgb || doc.depth != SampleType::U8 || profile_option(p, "flatten")? {
        return Ok(false);
    }
    let spec = p
        .get("profile")
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::BadParams { cmd: "edit.convertToProfile".into(), msg: "missing `profile`".into() })?;
    let dst = s.color().resolve(spec, Some(doc), None)?;
    Ok(dst.color_space == ColorSpace::Gray && !profile_discarded_adjustments(doc)?.is_empty())
}

/// Iterate groups without adding a recursive traversal of input documents.
fn profile_discarded_adjustments(doc: &Document) -> Result<Vec<photocraft_doc::LayerId>> {
    let mut pending = crate::allocation::capacity(doc.layers.len(), "finding profile adjustment layers")?;
    pending.extend(doc.layers.iter());
    let mut ids = Vec::new();
    while let Some(layer) = pending.pop() {
        if matches!(
            layer.content,
            LayerContent::Adjustment(
                photocraft_doc::Adjustment::HueSaturation { .. }
                    | photocraft_doc::Adjustment::ColorBalance { .. }
                    | photocraft_doc::Adjustment::Vibrance { .. }
                    | photocraft_doc::Adjustment::BlackWhite { .. }
            )
        ) {
            ids.try_reserve(1).map_err(|_| EngineError::Other("not enough memory to find profile adjustment layers".into()))?;
            ids.push(layer.id);
        }
        if let Some(children) = layer.children() {
            pending.try_reserve(children.len()).map_err(|_| EngineError::Other("not enough memory to find profile adjustment layers".into()))?;
            pending.extend(children);
        }
    }
    Ok(ids)
}

/// Optionally discard measured adjustment layers, freeze placed pixels or flatten, in one edit.
fn convert_to_profile(s: &mut Session, p: &Value) -> Result<Value> {
    let spec = p
        .get("profile")
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::BadParams { cmd: "edit.convertToProfile".into(), msg: "missing `profile`".into() })?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    // Also for a caller that runs it without the enabled check (#14263).
    if doc.mode == ColorMode::Bitmap {
        return Err(EngineError::Other("Convert to Profile is not available for Bitmap documents".into()));
    }
    let dst = s.color().resolve(spec, Some(doc), None)?;
    let intent = intent_or(p, s.color().settings.intent())?;
    let bpc = bool_param(p, "bpc", s.color().settings.bpc);
    let flatten = profile_option(p, "flatten")?;
    let rasterize = profile_option(p, "rasterizePlaced")?;
    let dither = profile_option(p, "dither")?;
    let discard_adjustments = match p.get("adjustmentLayers") {
        None => false,
        Some(Value::String(choice)) if choice == "keep" => false,
        Some(Value::String(choice)) if choice == "discard" => true,
        _ => return Err(EngineError::BadParams { cmd: "edit.convertToProfile".into(), msg: "`adjustmentLayers` must be `keep` or `discard`".into() }),
    };
    // A document tagged with a profile of the same colours as the destination needs no colour
    // conversion (compared by colour, not bytes). Without Flatten or Rasterize it stays as it is,
    // with no history state, as in the reference application (#14261); with either, that still
    // runs as before. An untagged document is still converted and tagged, and an Indexed, Duotone
    // or Multichannel one still goes through the conversion that changes its mode; none of those
    // was measured (a Bitmap one is refused above). The embedded profile itself is compared, so one that can't be read
    // or doesn't fit the mode is still replaced.
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let measured = matches!(doc.mode, ColorMode::Rgb | ColorMode::Cmyk | ColorMode::Grayscale | ColorMode::Lab);
    let embedded = embedded_profile(doc);
    let same = measured && embedded.is_some_and(|p| p.same_colors(&dst));
    // The fallback for an untagged document is Color Settings' working space, the space it is
    // shown in (#14224); a tagged document keeps the embedded profile, as `document_profile` picks.
    let untagged = s.color().untagged_profile(doc);
    if same && !flatten && !rasterize {
        return Ok(json!({ "profile": dst.description, "mode": format!("{:?}", doc.mode), "intent": intent.id(), "bpc": bpc, "converted": false }));
    }
    // Only this measured path opts in to removing the measured color adjustments (#19228).
    // Other adjustment kinds, source/destination modes and depths retain existing behavior,
    // even with `discard`.
    let discard_measured_adjustments = discard_adjustments && doc.mode == ColorMode::Rgb && doc.depth == SampleType::U8 && dst.color_space == ColorSpace::Gray;
    s.edit("Convert to Profile", |doc, active| {
        if flatten {
            // Flatten consumes the displayed image; discarded hidden objects need no source read.
            flatten_for_conversion(doc, active, "edit.convertToProfile")?;
        } else {
            if discard_measured_adjustments {
                let ids = profile_discarded_adjustments(doc)?;
                if !ids.is_empty() {
                    let clips = crate::clip_group::Before::read(doc, &ids);
                    for id in ids {
                        doc.remove(id).ok_or(EngineError::NoLayer(id))?;
                    }
                    crate::clip_group::settle(doc, &[], &clips, false);
                    if doc.layers.is_empty() {
                        // Discard still converts an adjustment-only document; keep its required layer
                        // as transparent pixels, in this same edit, rather than cancelling conversion.
                        let layer = Layer::raster("Layer 1", doc.pixel_format());
                        *active = Some(layer.id);
                        doc.layers.push(layer);
                    }
                }
                if active.is_some_and(|id| doc.layer(id).is_none()) {
                    *active = doc.layers.last().map(|layer| layer.id);
                }
            }
            if rasterize {
                prepare_profile_smart_layers(doc, true)?;
            }
        }
        if same {
            // The colours stay, but the destination is the profile asked for: an embedded one of
            // the same colours with other bytes (another name, another date) is replaced, as the
            // conversion would have, so the reply's profile is the document's.
            doc.icc_profile = Some(dst.to_bytes());
            Ok(())
        } else if dither {
            profile_dither::convert(doc, &untagged, &dst, intent, bpc)
        } else {
            convert_document_from(doc, &untagged, &dst, intent, bpc)
        }
    })?;
    let d = &s.active().ok_or(EngineError::NoDocument)?.doc;
    Ok(json!({ "profile": dst.description, "mode": format!("{:?}", d.mode), "intent": intent.id(), "bpc": bpc, "converted": true }))
}

fn profile_info(s: &mut Session, p: &Value) -> Result<Value> {
    let builtins: Vec<Value> =
        Builtin::ALL.iter().map(|b| json!({ "id": b.id(), "description": b.description(), "colorSpace": format!("{:?}", b.profile().color_space) })).collect();
    let doc = s.active().map(|d| d.doc.clone());
    let info = match p.get("profile").and_then(Value::as_str) {
        Some(spec) => {
            let prof = resolve_profile(spec, doc.as_deref(), None)?;
            Some(profile_json(&prof))
        }
        None => doc.as_deref().map(|d| {
            let mut j = profile_json(&s.color().document_profile(d));
            j["embedded"] = json!(d.icc_profile.is_some());
            j
        }),
    };
    Ok(json!({ "profile": info, "builtins": builtins }))
}

fn proof_setup(s: &mut Session, p: &Value) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let (id, doc) = (st.doc.id, st.doc.clone());
    let name = p.get("profile").and_then(Value::as_str).unwrap_or("working-cmyk").to_string();
    let profile = s.color().resolve(&name, Some(&doc), Some(ColorMode::Cmyk))?;
    let intent = intent_param(p)?;
    let setup = ProofSetup {
        name,
        profile,
        intent,
        bpc: bool_param(p, "bpc", true),
        simulate_paper: bool_param(p, "simulatePaper", false),
        kind: crate::proof_sim::ProofKind::Profile,
    };
    let pv = s.color_mut().proof_mut(id);
    pv.setup = setup.clone();
    Ok(
        json!({ "profile": setup.profile.description, "intent": setup.intent.id(), "bpc": setup.bpc, "simulatePaper": setup.simulate_paper, "proofColors": pv.enabled }),
    )
}

fn proof_colors(s: &mut Session, p: &Value) -> Result<Value> {
    let id = s.active().ok_or(EngineError::NoDocument)?.doc.id;
    let pv = s.color_mut().proof_mut(id);
    pv.enabled = p.get("on").and_then(Value::as_bool).unwrap_or(!pv.enabled);
    Ok(json!({ "on": pv.enabled, "profile": pv.setup.profile.description }))
}

fn gamut_warning(s: &mut Session, p: &Value) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let doc = st.doc.clone();
    let pv = s.color_mut().proof_mut(doc.id);
    pv.gamut_warning = p.get("on").and_then(Value::as_bool).unwrap_or(!pv.gamut_warning);
    if let Some(t) = p.get("threshold").and_then(Value::as_f64) {
        pv.gamut_threshold = t.max(0.0) as f32;
    }
    let mut setup = pv.setup.clone();
    let (on, threshold) = (pv.gamut_warning, pv.gamut_threshold);
    if let Some(spec) = p.get("profile").and_then(Value::as_str) {
        setup.profile = resolve_profile(spec, Some(&doc), Some(ColorMode::Cmyk))?;
    }
    let (_, count) = s.color().gamut_mask(&doc, &setup, threshold)?;
    let total = doc.size.width as usize * doc.size.height as usize;
    Ok(json!({ "on": on, "profile": setup.profile.description, "threshold": threshold, "outOfGamut": count, "fraction": count as f64 / total.max(1) as f64 }))
}

/// Edit › Color Settings: read or change working spaces, policies and conversion options.
fn color_settings(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "edit.colorSettings";
    let mut next = s.color().settings.clone();
    if p.get("reset").and_then(Value::as_bool) == Some(true) {
        next = ColorSettings::default();
    }
    // Settings menu (#14229): a named setup loads its values; the params below then change
    // them, and the name stays only while they still match the setup.
    let preset = match p.get("preset") {
        None => None,
        Some(Value::String(name)) if is_settings_preset(name) => Some(name.as_str()),
        Some(v) => {
            return Err(EngineError::BadParams {
                cmd: cmd.into(),
                msg: format!("`preset` must be {CUSTOM_SETTINGS} or one of: {} (got {v})", COLOR_SETTINGS_PRESETS.join(", ")),
            });
        }
    };
    let setup = match preset {
        Some(name) if name != CUSTOM_SETTINGS => {
            // "Monitor Color" follows a Monitor Profile changed in the same call.
            let mut from = next.clone();
            if let Some(m) = p.get("monitorProfile").and_then(Value::as_str) {
                from.monitor_profile = m.to_string();
            }
            s.color().preset_settings(&from, name)
        }
        _ => None,
    };
    if let Some(setup) = &setup {
        next = setup.clone();
    }
    let str_of = |k: &str| p.get(k).and_then(Value::as_str).map(str::to_string);
    if let Some(v) = str_of("workingRgb") {
        next.working_rgb = v;
    }
    if let Some(v) = str_of("workingCmyk") {
        next.working_cmyk = v;
    }
    if let Some(v) = str_of("workingGray") {
        next.working_gray = v;
    }
    if let Some(v) = str_of("monitorProfile") {
        next.monitor_profile = v;
    }
    for (k, slot) in [("policyRgb", &mut next.policy_rgb), ("policyCmyk", &mut next.policy_cmyk), ("policyGray", &mut next.policy_gray)] {
        if let Some(v) = p.get(k).and_then(Value::as_str) {
            *slot = Policy::parse(v).ok_or_else(|| EngineError::BadParams { cmd: cmd.into(), msg: format!("`{k}` must be preserve|convert|off") })?;
        }
    }
    for (k, slot) in [
        ("askOnMismatch", &mut next.ask_on_mismatch),
        ("askOnPaste", &mut next.ask_on_paste),
        ("askOnMissing", &mut next.ask_on_missing),
        ("bpc", &mut next.bpc),
        ("dither", &mut next.dither),
    ] {
        if let Some(v) = p.get(k).and_then(Value::as_bool) {
            *slot = v;
        }
    }
    if let Some(v) = str_of("intent") {
        next.intent = Intent::parse(&v).map(|i| i.id().to_string()).unwrap_or(v);
    }
    // A bool is the checkbox alone (the field keeps its value); a number in range is the field's
    // value and checks the box, as typing into the field does. `blendTextGammaOn` sets the box
    // after that, so the dialog can send a value with the box off.
    let max = f64::from(photocraft_compose::psblend::MAX_TEXT_GAMMA);
    match p.get("blendTextGamma") {
        Some(Value::Bool(on)) => next.blend_text_gamma_on = *on,
        Some(v) => {
            let g = v
                .as_f64()
                .filter(|g| (f64::from(MIN_TEXT_GAMMA)..=max).contains(g))
                .ok_or_else(|| EngineError::BadParams { cmd: cmd.into(), msg: format!("`blendTextGamma` must be {MIN_TEXT_GAMMA:.2}..{max:.2} or a bool") })?;
            // Two decimals, as the field shows it.
            next.blend_text_gamma = ((g * 100.0).round() / 100.0) as f32;
            next.blend_text_gamma_on = true;
        }
        None => {}
    }
    match p.get("blendTextGammaOn") {
        Some(Value::Bool(on)) => next.blend_text_gamma_on = *on,
        Some(_) => return Err(EngineError::BadParams { cmd: cmd.into(), msg: "`blendTextGammaOn` must be a bool".into() }),
        None => {}
    }
    if let Some(v) = p.get("spotDotGain") {
        let max = f64::from(photocraft_compose::multichannel::MAX_SPOT_DOT_GAIN);
        let g = v
            .as_f64()
            .filter(|g| (0.0..=max).contains(g))
            .ok_or_else(|| EngineError::BadParams { cmd: cmd.into(), msg: format!("`spotDotGain` must be a dot gain of 0..{max} %") })?;
        next.spot_dot_gain = g as f32;
    }
    next.preset = match (preset, &setup) {
        (_, Some(setup)) if same_setup(&next, setup) => setup.preset.clone(),
        (Some(_), _) => CUSTOM_SETTINGS.into(),
        // No preset given: any change but the monitor profile makes the values Custom.
        (None, _) => {
            let old = &s.color().settings;
            let unchanged = ColorSettings { monitor_profile: old.monitor_profile.clone(), preset: old.preset.clone(), ..next.clone() } == *old;
            // "Monitor Color" takes its working RGB from the monitor profile, so a new monitor
            // profile keeps the name only while the setup still is what it would set now.
            let still_monitor_color = old.preset != MONITOR_COLOR || s.color().preset_settings(&next, MONITOR_COLOR).is_some_and(|m| same_setup(&next, &m));
            if unchanged && still_monitor_color && is_settings_preset(&old.preset) { old.preset.clone() } else { CUSTOM_SETTINGS.into() }
        }
    };
    validate_settings(&next).map_err(|msg| EngineError::BadParams { cmd: cmd.into(), msg })?;
    if next != s.color().settings {
        photocraft_compose::psblend::set_text_gamma(next.text_gamma());
        photocraft_compose::multichannel::set_spot_dot_gain(next.spot_dot_gain);
        s.color_mut().settings = next;
        // Persisted with the preferences.
        s.prefs.edit(|_| ());
    }
    let c = &s.color().settings;
    let desc = |m: ColorMode| s.color().working(m).description.clone();
    Ok(json!({
        "settings": c,
        "preset": c.preset,
        "working": {"rgb": desc(ColorMode::Rgb), "cmyk": desc(ColorMode::Cmyk), "gray": desc(ColorMode::Grayscale)},
        "monitor": s.color().monitor().description,
        "monitorDetected": !s.color().displays.is_empty(),
        "monitorStatus": s.color().monitor_status(),
        "displays": s.color().display_statuses(),
    }))
}

/// Resolve an embedded-profile mismatch reported when opening (the "Embedded Profile
/// Mismatch" dialog): keep the embedded profile, convert to the working space, or discard it.
fn profile_mismatch(s: &mut Session, p: &Value) -> Result<Value> {
    let action = p.get("action").and_then(Value::as_str).unwrap_or("preserve");
    let mode = s.active().ok_or(EngineError::NoDocument)?.doc.mode;
    match action {
        "preserve" | "useEmbedded" => Ok(json!({"action": "kept"})),
        "convert" | "convertToWorking" => {
            let dst = s.color().working(mode);
            let (intent, bpc) = (s.color().settings.intent(), s.color().settings.bpc);
            // An untagged document answers this dialog in its working space, not in the built-in
            // default (#14224); a tagged one keeps its embedded profile.
            let untagged = s.color().untagged_profile(&s.active().ok_or(EngineError::NoDocument)?.doc);
            s.edit("Convert to Working RGB", |doc, _| convert_document_from(doc, &untagged, &dst, intent, bpc))?;
            Ok(json!({"action": "converted", "profile": dst.description}))
        }
        "discard" | "off" => {
            s.edit("Discard Profile", |doc, _| {
                doc.icc_profile = None;
                Ok(())
            })?;
            Ok(json!({"action": "discarded"}))
        }
        "assignWorking" => {
            let w = s.color().working(mode);
            s.edit("Assign Profile", |doc, _| {
                doc.icc_profile = Some(w.to_bytes());
                Ok(())
            })?;
            Ok(json!({"action": "assigned", "profile": w.description}))
        }
        other => Err(EngineError::BadParams {
            cmd: "color.profileMismatch".into(),
            msg: format!("unknown action `{other}` (preserve|convert|discard|assignWorking)"),
        }),
    }
}

/// Colour management on a session: its [`ColorState`] (a session slot of this module) and opening
/// documents under the Color Settings policy.
pub trait ColorExt {
    /// Colour management state: proofing, monitor profiles, display transforms.
    fn color(&self) -> &ColorState;
    /// Colour management state, to change it.
    fn color_mut(&mut self) -> &mut ColorState;
    /// Add a document read from a file, applying the Color Settings policy first (preserve,
    /// convert to the working space, or discard the embedded profile). Returns the document
    /// index and a report (`action`, `mismatch`, `ask`) the UI can turn into a prompt.
    fn open_document(&mut self, doc: Document, path: Option<String>) -> (usize, Value);
}

impl ColorExt for Session {
    fn color(&self) -> &ColorState {
        self.slot_or_default::<ColorState>()
    }
    fn color_mut(&mut self) -> &mut ColorState {
        self.slot_or_default_mut::<ColorState>()
    }
    fn open_document(&mut self, mut doc: Document, path: Option<String>) -> (usize, Value) {
        let report = self.color().open_policy(&mut doc, self.prefs().file_handling.ignore_exif_profile_tag);
        (self.add_document(doc, path), report)
    }
}

macro_rules! spec {
    ($id:literal, $label:literal, [$($m:literal),*], $params:literal, $en:expr, $run:expr, $journal:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[$($m),*], shortcut: None, params: $params, enabled: $en, run: $run, journal: $journal }
    };
    ($id:literal, $label:literal, [$($m:literal),*], $params:literal, $en:expr, $run:expr, $journal:expr, $sc:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[$($m),*], shortcut: Some($sc), params: $params, enabled: $en, run: $run, journal: $journal }
    };
}

/// Colour management command specs.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!(
            "edit.assignProfile",
            "Assign Profile…",
            ["Edit"],
            r##"{"profile":"working|srgb|display-p3|adobe-rgb-compat|prophoto-compat|linear-srgb|rec2020|gray-gamma-2.2|sgray|dot-gain-20-compat|lab-d50|coated-cmyk|none" (or a path to an .icc file)}"##,
            assign_profile_enabled,
            assign_profile,
            true
        ),
        spec!(
            "edit.convertToProfile",
            "Convert to Profile…",
            ["Edit"],
            r##"{"profile":"srgb|display-p3|adobe-rgb-compat|prophoto-compat|linear-srgb|rec2020|gray-gamma-2.2|sgray|lab-d50|coated-cmyk|working" (or a path to an .icc file),"intent":"perceptual|relative|saturation|absolute"="relative","bpc":bool=true,"dither":bool=false (deterministic color quantization for 8-bit profile changes),"flatten":bool=false (flatten in the source profile before conversion),"rasterizePlaced":bool=false (freeze displayed Smart Object pixels; flatten takes precedence),"adjustmentLayers":"keep|discard"="keep" (discard Hue/Saturation, Color Balance, Vibrance and Black & White layers for RGB8-to-Gray; flatten takes precedence)}"##,
            convert_profile_enabled,
            convert_to_profile,
            true
        ),
        spec!(
            "edit.colorSettings",
            "Color Settings…",
            ["Edit"],
            r##"{"preset":"Custom|Europe General Purpose 3|Europe Prepress 3|Europe Web/Internet 2|Monitor Color|Japan Color for Newspaper|Japan General Purpose 2|Japan Magazine Advertisement Color|Japan Prepress 2|Japan Web/Internet|North America General Purpose 2|North America Newspaper|North America Prepress 2|North America Web/Internet","workingRgb":"srgb|display-p3|adobe-rgb-compat|prophoto-compat|linear-srgb|rec2020","workingCmyk":"coated-cmyk|coated-fogra39","workingGray":"dot-gain-20-compat|sgray|gray-gamma-2.2","policyRgb":"preserve|convert|off","policyCmyk":"preserve|convert|off","policyGray":"preserve|convert|off","askOnMismatch":bool=true,"askOnPaste":bool=true,"askOnMissing":bool=false,"intent":"relative|perceptual|saturation|absolute","blendTextGamma":1.0..3.0|bool=1.45,"blendTextGammaOn":bool=true,"spotDotGain":0..49=20,"bpc":bool=true,"dither":bool=true,"monitorProfile":"auto|srgb|display-p3|adobe-rgb-compat|prophoto-compat|rec2020","reset":bool=false} (preset = the Settings menu: a named setup sets the working spaces, policies, Ask boxes and intent, Black Point Compensation and Dither on and Blend Text Colors Using Gamma 1.45, then the other params change those values; the reply's `preset` is that name while the values still match it, else Custom, as after any change made without `preset`; spotDotGain = the Spot working space: the dot gain, in % at a 50 % dot, that spot channel previews add, as Photoshop's Spot menu (Dot Gain 10–30 %, or a custom value); working spaces and the monitor profile also accept .icc paths, including profiles copied into the app's Profiles folder by edit.importProfile; monitor `auto` = the main display's profile when the platform provides it, else sRGB; the reply's `monitorStatus` says which profile is in use and why: source auto|manual|fallback, reason)"##,
            always,
            color_settings,
            true,
            "Cmd+Shift+K"
        ),
        spec!(
            "color.profileMismatch",
            "Embedded Profile Mismatch",
            [],
            r##"{"action":"preserve|convert|discard|assignWorking"}"##,
            has_doc,
            profile_mismatch,
            true
        ),
        spec!("edit.profileInfo", "Profile Info", [], r##"{"profile":"<builtin id>|document|/path/to/profile.icc"=document}"##, always, profile_info, false),
        spec!(
            "view.proofSetup",
            "Proof Setup…",
            [],
            r##"{"profile":"working-cmyk|srgb|display-p3|adobe-rgb-compat|prophoto-compat|linear-srgb|rec2020|gray-gamma-2.2|sgray|lab-d50|coated-cmyk" (or a path to an .icc file, including one imported with edit.importProfile)="working-cmyk","intent":"perceptual|relative|saturation|absolute"="relative","bpc":bool=true,"simulatePaper":bool=false}"##,
            has_doc,
            proof_setup,
            false
        ),
        spec!("view.proofColors", "Proof Colors", ["View"], r##"{"on":bool=toggle}"##, has_doc, proof_colors, false, "Cmd+Y"),
        spec!(
            "view.gamutWarning",
            "Gamut Warning",
            ["View"],
            r##"{"on":bool=toggle,"threshold":deltaE=4,"profile":"<proof profile override>"}"##,
            has_doc,
            gamut_warning,
            false,
            "Cmd+Shift+Y"
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_geom::Rect;

    /// Image › Mode to CMYK keeps a filled background's shared tile shared (#4531): one
    /// converted tile for the whole grid, the same colour everywhere.
    #[test]
    fn mode_conversion_keeps_shared_tiles_shared() {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 2048, "height": 1024, "background": "white"})).unwrap();
        let distinct = |s: &Session| {
            let doc = &s.active().unwrap().doc;
            let surf = doc.layers[0].surface().unwrap();
            let mut seen: Vec<_> = surf.tiles().map(|(_, t)| std::sync::Arc::as_ptr(t)).collect();
            seen.sort();
            seen.dedup();
            (seen.len(), surf.tile_count())
        };
        let (before, count) = distinct(&s);
        s.execute("image.mode.cmyk", json!({})).unwrap();
        let (after, count_after) = distinct(&s);
        assert_eq!((after, count_after), (before, count), "{before} distinct of {count} before");
        let doc = &s.active().unwrap().doc;
        let surf = doc.layers[0].surface().unwrap();
        assert_eq!(surf.pixel(5, 5), surf.pixel(2000, 1000), "the same converted white everywhere");
    }

    fn session(mode: &str, depth: u32) -> Session {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 64, "height": 32, "mode": mode, "depth": depth})).unwrap();
        s
    }

    fn paint_rgb(s: &mut Session) {
        s.execute("layer.new.layer", json!({})).unwrap();
        s.edit("paint", |doc, active| {
            let l = doc.layer_mut(active.unwrap()).unwrap();
            let surf = l.surface_mut().unwrap();
            surf.fill_rect(Rect::new(0, 0, 16, 16), &[1.0, 0.0, 0.0, 1.0]);
            surf.fill_rect(Rect::new(16, 0, 32, 16), &[0.0, 0.0, 1.0, 1.0]);
            surf.fill_rect(Rect::new(32, 0, 48, 16), &[0.5, 0.5, 0.5, 0.5]);
            l.mask = Some(photocraft_doc::LayerMask::reveal_all());
            Ok(())
        })
        .unwrap();
    }

    fn doc(s: &Session) -> &Document {
        &s.active().unwrap().doc
    }

    #[test]
    fn mode_conversions_all_depths_with_undo() {
        for depth in [8, 16, 32] {
            let mut s = session("rgb", depth);
            paint_rgb(&mut s);
            let before = doc(&s).layers[1].surface().unwrap().pixel(40, 8);
            s.execute("image.mode.cmyk", json!({})).unwrap();
            let d = doc(&s);
            assert_eq!(d.mode, ColorMode::Cmyk);
            assert_eq!(d.icc_profile.as_deref(), Some(&*Builtin::CoatedCmyk.profile().to_bytes()), "tagged with the destination");
            let l = &d.layers[1];
            assert_eq!(l.surface().unwrap().format().mode, ColorMode::Cmyk);
            assert_eq!(l.mask.as_ref().unwrap().surface.format().mode, ColorMode::Grayscale, "masks untouched");
            let gray = l.surface().unwrap().pixel(40, 8);
            assert!((gray[4] - 0.5).abs() < 1e-2, "alpha kept: {gray:?}");
            assert!(gray[..4].iter().all(|v| (0.0..=1.0).contains(v)));
            // Red goes to M+Y heavy separation.
            let red = l.surface().unwrap().pixel(8, 8);
            assert!(red[1] > 0.7 && red[2] > 0.7 && red[0] < 0.2, "{depth}: {red:?}");
            // Background white → no ink.
            let bg = d.layers[0].surface().unwrap().pixel(60, 30);
            assert!(bg[..4].iter().all(|v| *v < 0.01), "{bg:?}");
            s.execute("image.mode.lab", json!({})).unwrap();
            let lab = doc(&s).layers[1].surface().unwrap().pixel(40, 8);
            assert!((lab[1] - 128.0 / 255.0).abs() < 0.03 && (lab[2] - 128.0 / 255.0).abs() < 0.03, "{lab:?}");
            s.execute("image.mode.grayscale", json!({"intent": "perceptual"})).unwrap();
            s.execute("image.mode.rgb", json!({})).unwrap();
            let after = doc(&s).layers[1].surface().unwrap().pixel(40, 8);
            assert!((after[0] - before[0]).abs() < 0.04 && (after[0] - after[2]).abs() < 0.01, "{depth}: {before:?} -> {after:?}");
            for _ in 0..4 {
                s.execute("edit.undo", json!({})).unwrap();
            }
            assert_eq!(doc(&s).mode, ColorMode::Rgb);
            assert_eq!(doc(&s).layers[1].surface().unwrap().pixel(40, 8), before);
        }
    }

    #[test]
    fn rgb_lab_rgb_roundtrip_16bit() {
        let mut s = session("rgb", 16);
        paint_rgb(&mut s);
        let before = doc(&s).layers[1].surface().unwrap().pixel(8, 8);
        s.execute("image.mode.lab", json!({})).unwrap();
        s.execute("image.mode.rgb", json!({})).unwrap();
        let after = doc(&s).layers[1].surface().unwrap().pixel(8, 8);
        for k in 0..3 {
            assert!((before[k] - after[k]).abs() < 1.0 / 255.0, "{before:?} -> {after:?}");
        }
    }

    #[test]
    fn assign_and_convert_profile() {
        let mut s = session("rgb", 8);
        paint_rgb(&mut s);
        s.execute("edit.assignProfile", json!({"profile": "display-p3"})).unwrap();
        assert_eq!(document_profile(doc(&s)).description, "Display P3");
        let px = doc(&s).layers[1].surface().unwrap().pixel(8, 8);
        assert_eq!(px, vec![1.0, 0.0, 0.0, 1.0], "assign does not change pixels");
        assert!(s.execute("edit.assignProfile", json!({"profile": "coated-cmyk"})).is_err(), "wrong colour space");
        s.execute("edit.convertToProfile", json!({"profile": "srgb", "intent": "relative"})).unwrap();
        let px = doc(&s).layers[1].surface().unwrap().pixel(8, 8);
        assert!(px[0] > 0.99 && px[1] < 0.01, "P3 red clips to sRGB red: {px:?}");
        s.execute("edit.convertToProfile", json!({"profile": "coated-cmyk", "intent": "perceptual"})).unwrap();
        assert_eq!(doc(&s).mode, ColorMode::Cmyk);
        s.execute("edit.assignProfile", json!({"profile": "none"})).unwrap();
        assert!(doc(&s).icc_profile.is_none());
        let info = s.execute("edit.profileInfo", json!({})).unwrap();
        assert_eq!(info["profile"]["colorSpace"], "Cmyk");
        assert!(info["builtins"].as_array().unwrap().len() >= 10);
        assert!(s.execute("edit.convertToProfile", json!({"profile": "nope"})).is_err());
    }

    #[test]
    fn fill_and_effect_colours_follow_the_mode() {
        let mut s = session("rgb", 8);
        s.edit("fill layer", |doc, _| {
            let mut l = Layer::new("Fill", LayerContent::Fill(Fill::Solid(Color::rgb(0.0, 0.0, 1.0))));
            l.effects.items.push(Effect::default_drop_shadow());
            doc.layers.push(l);
            Ok(())
        })
        .unwrap();
        s.execute("image.mode.cmyk", json!({})).unwrap();
        let l = &doc(&s).layers[1];
        let LayerContent::Fill(Fill::Solid(c)) = &l.content else { panic!() };
        assert_eq!(c.mode, ColorMode::Cmyk);
        assert!(c.c[0] > 0.6, "{c:?}");
        let Effect::DropShadow(sh) = &l.effects.items[0] else { panic!() };
        assert_eq!(sh.color.mode, ColorMode::Cmyk);
    }

    #[test]
    fn gpu_matrix_shaper_keeps_special_proof_simulations_on_the_lut_path() {
        let mut s = session("rgb", 8);
        let d = doc(&s).clone();
        // These valid synthetic RGB profiles make the ordinary profile-proof pipeline
        // separable. Thus the test cannot pass just because a typical proof happens to
        // contain unsupported stages; the simulation kind must be excluded explicitly.
        let mut proof = Builtin::LinearSrgb.profile().clone();
        proof.description = "Synthetic identity-matrix proof".into();
        proof.matrix = Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        proof.trc = Some([craft_cms::Curve::Identity, craft_cms::Curve::Identity, craft_cms::Curve::Identity]);
        let proof = proof.with_encoded_bytes();
        let mut monitor = proof.clone();
        monitor.description = "Synthetic identity-matrix gamma monitor".into();
        monitor.trc = Some(std::array::from_fn(|_| craft_cms::Curve::Gamma(2.2)));
        let monitor = monitor.with_encoded_bytes();
        s.color_mut().set_displays(Ok(vec![crate::display_color::Display {
            id: 1,
            name: "Synthetic monitor".into(),
            frame: [0.0, 0.0, 800.0, 600.0],
            profile_name: None,
            icc: Some(monitor.to_bytes()),
        }]));
        let pv = s.color_mut().proof_mut(d.id);
        pv.setup.profile = Arc::new(Profile::parse(&proof.to_bytes()).unwrap());
        pv.enabled = true;
        assert!(s.color().gpu_canvas_matrix_shaper_for(&d, Some(1)).unwrap().is_some(), "ordinary profile conversion is separable");
        for command in ["view.proofSetup.legacyMacintoshRgb", "view.proofSetup.colorBlindnessProtanopia", "view.proofSetup.colorBlindnessDeuteranopia"] {
            // These commands retain the previously selected custom profile.
            s.execute(command, json!({})).unwrap();
            assert!(s.color().display_transform_for(&d, Some(1)).unwrap().gpu_matrix_shaper().is_some(), "fixture must exercise the shortcut");
            assert!(s.color().gpu_canvas_matrix_shaper_for(&d, Some(1)).unwrap().is_none(), "{command} must retain its simulation");
            assert!(s.color().gpu_canvas_lut_for(&d, 9, Some(1)).unwrap().is_some(), "{command} still has its LUT fallback");
        }
        s.execute("view.proofColors", json!({"on": false})).unwrap();
        assert!(s.color().gpu_canvas_matrix_shaper_for(&d, Some(1)).unwrap().is_some(), "disabled simulations do not block ordinary display conversion");
    }

    #[test]
    fn proofing_state_and_gamut_warning() {
        let mut s = session("rgb", 8);
        paint_rgb(&mut s);
        let id = doc(&s).id;
        assert!(!s.color().proof(id).enabled);
        s.execute("view.proofSetup", json!({"profile": "coated-cmyk", "intent": "perceptual", "simulatePaper": true})).unwrap();
        let pv = s.color().proof(id);
        assert_eq!((pv.setup.intent, pv.setup.simulate_paper), (Intent::Perceptual, true));
        s.execute("view.proofColors", json!({})).unwrap();
        assert!(s.color().proof(id).enabled);
        let d = doc(&s).clone();
        let t = s.color().display_transform(&d).unwrap();
        let mut o = [0.0f32; 3];
        t.eval(&[1.0, 1.0, 1.0], &mut o).unwrap();
        assert!(o[0] < 0.97, "paper simulation: {o:?}");
        let lut = s.color().display_lut(&d, 17).unwrap();
        assert_eq!(lut.data().len(), 17 * 17 * 17);
        s.execute("view.proofColors", json!({"on": false})).unwrap();
        let t2 = s.color().display_transform(&d).unwrap();
        t2.eval(&[1.0, 1.0, 1.0], &mut o).unwrap();
        assert!(o.iter().all(|v| (v - 1.0).abs() < 1e-3), "no proof: identity-ish {o:?}");
        // Saturated sRGB blue is outside coated CMYK; mid gray and white are inside.
        let r = s.execute("view.gamutWarning", json!({"on": true})).unwrap();
        assert!(r["on"].as_bool().unwrap());
        let (mask, count) = gamut_mask(&d, &s.color().proof(id).setup, 4.0).unwrap();
        assert_eq!(r["outOfGamut"].as_u64().unwrap() as usize, count);
        let w = d.size.width as usize;
        assert_eq!(mask[8 * w + 20], 255, "blue out of gamut");
        assert_eq!(mask[8 * w + 40], 0, "gray in gamut");
        assert_eq!(mask[30 * w + 60], 0, "white in gamut");
    }

    #[test]
    fn gray_and_cmyk_composite_profiles() {
        let s = session("gray", 8);
        let p = composite_profile(doc(&s));
        assert_eq!(p.color_space, ColorSpace::Rgb);
        let t = s.color().display_transform(doc(&s)).unwrap();
        let mut o = [0.0f32; 3];
        t.eval(&[0.5, 0.5, 0.5], &mut o).unwrap();
        // The default working gray (Dot Gain 20 %-compatible, gamma 1.732) shows gray 0.5 as the
        // sRGB value of linear 0.5^1.732, as Photoshop does: lighter than sGray's 0.5.
        let want = photocraft_color::convert::linear_to_srgb(0.5f32.powf(1.732));
        assert!(o.iter().all(|v| (v - want).abs() < 2e-3), "Dot Gain 20 % gray displays as {want}: {o:?}");
        let s = session("cmyk", 8);
        assert_eq!(composite_profile(doc(&s)).description, "sRGB IEC61966-2.1");
    }

    /// `cargo test -p photocraft-engine --release -- --ignored bench_cmyk --nocapture`
    #[test]
    #[ignore]
    fn bench_cmyk_conversion_6016() {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 6016, "height": 6016, "mode": "rgb", "depth": 8})).unwrap();
        s.edit("noise", |doc, _| {
            let r = doc.bounds();
            let surf = doc.layers[0].surface_mut().unwrap();
            let mut bytes = vec![0u8; r.width() as usize * r.height() as usize * 4];
            let mut x = 1u32;
            for px in bytes.as_chunks_mut::<4>().0 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                px.copy_from_slice(&[x as u8, (x >> 8) as u8, (x >> 16) as u8, 255]);
            }
            surf.write_interleaved(r, &bytes);
            Ok(())
        })
        .unwrap();
        let mut d = (*s.active().unwrap().doc).clone();
        let t = std::time::Instant::now();
        convert_document(&mut d, Builtin::CoatedCmyk.profile(), Intent::RelativeColorimetric, true).unwrap();
        eprintln!("convert_document alone: {} ms", t.elapsed().as_millis());
        let t = std::time::Instant::now();
        s.execute("image.mode.cmyk", json!({})).unwrap();
        eprintln!("6016×6016 RGB8 → CMYK: {} ms", t.elapsed().as_millis());
    }
}

#[cfg(test)]
#[path = "assign_profile_enabled_modes_tests.rs"]
mod assign_profile_enabled_modes_tests;

#[cfg(test)]
#[path = "../color_settings_presets_tests.rs"]
mod color_settings_presets_tests;

#[cfg(test)]
#[path = "../color_settings_untagged_display_tests.rs"]
mod color_settings_untagged_display_tests;

#[cfg(test)]
mod settings_tests {
    use super::*;
    use crate::prefs::SavedPrefsExt;

    fn tagged(spec: &str) -> Document {
        let mut d = Document::with_background("t", photocraft_doc::Size::new(8, 8), ColorMode::Rgb, SampleType::U8, Color::rgba(0.2, 0.6, 0.9, 1.0));
        d.icc_profile = Some(Builtin::from_id(spec).unwrap().profile().to_bytes());
        d
    }

    fn desc(d: &Document) -> Option<String> {
        d.icc_profile.as_ref().map(|b| profile_from_bytes(b).unwrap().description.clone())
    }

    #[test]
    fn color_settings_validate_and_report() {
        let mut s = crate::session();
        let r = s.execute("edit.colorSettings", json!({})).unwrap();
        assert_eq!(r["settings"]["workingRgb"], "srgb");
        assert!(s.execute("edit.colorSettings", json!({"workingRgb": "coated-cmyk"})).is_err());
        assert!(s.execute("edit.colorSettings", json!({"policyRgb": "sometimes"})).is_err());
        assert!(s.execute("edit.colorSettings", json!({"intent": "vivid"})).is_err());
        let r = s.execute("edit.colorSettings", json!({"workingRgb": "adobe-rgb-compat", "intent": "perceptual", "bpc": false})).unwrap();
        assert!(r["working"]["rgb"].as_str().unwrap().starts_with("Adobe RGB"));
        assert_eq!(s.color().settings.intent(), Intent::Perceptual);
        // Settings travel with the preferences file.
        let mut t = crate::session();
        t.load_prefs_json(&s.prefs_to_json()).unwrap();
        assert_eq!(t.color().settings, s.color().settings);
    }

    // The Blend Text Colors Using Gamma test is `tests/text_gamma.rs`: it changes the
    // process-wide text gamma, which would race every unit test here that composites type.

    #[test]
    fn open_question_asks_only_when_set_and_resolve_open_applies_each_answer() {
        let mut s = crate::session();
        // Ask When Opening off: nothing to ask, mismatched or missing.
        s.execute("edit.colorSettings", json!({"askOnMismatch": false, "askOnMissing": false})).unwrap();
        assert!(s.color().open_question(&tagged("adobe-rgb-compat")).is_none());
        let mut untagged = tagged("srgb");
        untagged.icc_profile = None;
        assert!(s.color().open_question(&untagged).is_none());
        // On: a mismatch asks, suggesting the policy's answer; a matching profile never asks.
        s.execute("edit.colorSettings", json!({"askOnMismatch": true, "askOnMissing": true, "policyRgb": "convert"})).unwrap();
        let q = s.color().open_question(&tagged("adobe-rgb-compat")).unwrap();
        assert_eq!((q["mismatch"].as_bool(), q["action"].as_str()), (Some(true), Some("convert")));
        assert!(q["embedded"].as_str().unwrap().starts_with("Adobe RGB"));
        assert!(s.color().open_question(&tagged("srgb")).is_none());
        assert_eq!(s.color().open_question(&untagged).unwrap()["missing"], true);
        // Asking changes nothing; the answer is applied to the document.
        let mut d = tagged("adobe-rgb-compat");
        s.color().resolve_open(&mut d, "preserve").unwrap();
        assert!(desc(&d).unwrap().starts_with("Adobe RGB"));
        s.color().resolve_open(&mut d, "convert").unwrap();
        assert_eq!(desc(&d).as_deref(), Some("sRGB IEC61966-2.1"));
        s.color().resolve_open(&mut d, "discard").unwrap();
        assert_eq!(desc(&d), None);
        s.color().resolve_open(&mut d, "assignWorking").unwrap();
        assert_eq!(desc(&d).as_deref(), Some("sRGB IEC61966-2.1"));
        assert!(s.color().resolve_open(&mut d, "explode").is_err());
    }

    #[test]
    fn open_policies() {
        let mut s = crate::session();
        // Preserve (default): an Adobe RGB file keeps its profile and asks.
        let (_, r) = s.open_document(tagged("adobe-rgb-compat"), None);
        assert_eq!((r["action"].as_str(), r["mismatch"].as_bool(), r["ask"].as_bool()), (Some("kept"), Some(true), Some(true)));
        assert!(desc(&s.active().unwrap().doc).unwrap().starts_with("Adobe RGB"));
        // Matching profiles never ask.
        let (_, r) = s.open_document(tagged("srgb"), None);
        assert_eq!(r["mismatch"], false);
        // Nor does the same space in other bytes: sRGB as Photoshop embeds it (v2, 1024-entry
        // tables) is the working sRGB, even under Convert, and the file keeps its own profile.
        s.execute("edit.colorSettings", json!({"policyRgb": "convert"})).unwrap();
        let mut v2 = Builtin::Srgb.profile().clone();
        let trc = v2.trc.clone().unwrap();
        let table = |c: &craft_cms::Curve| craft_cms::Curve::Table((0..1024).map(|i| c.eval64(f64::from(i) / 1023.0) as f32).collect());
        v2.trc = Some([table(&trc[0]), table(&trc[1]), table(&trc[2])]);
        v2.version = (2, 0x10);
        let bytes = v2.with_encoded_bytes().to_bytes();
        assert_ne!(bytes, Builtin::Srgb.profile().to_bytes());
        let mut d = tagged("srgb");
        d.icc_profile = Some(bytes.clone());
        let (_, r) = s.open_document(d, None);
        assert_eq!((r["action"].as_str(), r["mismatch"].as_bool(), r.get("ask")), (Some("kept"), Some(false), None));
        assert_eq!(s.active().unwrap().doc.icc_profile.as_ref(), Some(&bytes));
        // A 32-bit document in Photoshop's linear sRGB (a v2 profile recording the D65 display
        // white) stays linear without asking, like one tagged with our own linear sRGB.
        let mut lin = Builtin::LinearSrgb.profile().clone();
        lin.version = (2, 0x10);
        lin.white_point = [0.95047, 1.0, 1.08905];
        let bytes = lin.with_encoded_bytes().to_bytes();
        assert_ne!(bytes, Builtin::LinearSrgb.profile().to_bytes());
        let mut d = Document::with_background("t", photocraft_doc::Size::new(8, 8), ColorMode::Rgb, SampleType::F32, Color::rgba(0.2, 0.6, 0.9, 1.0));
        d.icc_profile = Some(bytes.clone());
        let (_, r) = s.open_document(d, None);
        assert_eq!((r["action"].as_str(), r.get("ask")), (Some("kept"), None));
        assert_eq!(s.active().unwrap().doc.icc_profile.as_ref(), Some(&bytes));
        s.execute("edit.colorSettings", json!({"policyRgb": "preserve"})).unwrap();
        // Convert to working: pixels converted and the document tagged with sRGB.
        s.execute("edit.colorSettings", json!({"policyRgb": "convert"})).unwrap();
        let (_, r) = s.open_document(tagged("adobe-rgb-compat"), None);
        assert_eq!(r["action"], "converted");
        let d = &s.active().unwrap().doc;
        assert!(desc(d).unwrap().starts_with("sRGB"));
        assert!((d.layers[0].surface().unwrap().pixel(1, 1)[0] - 0.2).abs() > 0.01, "values changed by the conversion");
        // Off: the embedded profile is discarded.
        s.execute("edit.colorSettings", json!({"policyRgb": "off"})).unwrap();
        let (_, r) = s.open_document(tagged("display-p3"), None);
        assert_eq!(r["action"], "discarded");
        assert!(s.active().unwrap().doc.icc_profile.is_none());
        // Untagged files are assumed to be in a non-default working space and tagged with it.
        s.execute("edit.colorSettings", json!({"policyRgb": "preserve", "workingRgb": "display-p3"})).unwrap();
        let mut d = tagged("srgb");
        d.icc_profile = None;
        let (_, r) = s.open_document(d, None);
        assert_eq!(r["action"], "assigned");
        assert_eq!(desc(&s.active().unwrap().doc).as_deref(), Some("Display P3"));
    }

    /// Display P3 as an input profile with only an AToB table, like Apple's Wide Color Sharing
    /// Profile embedded in iPhone photos.
    fn input_only_p3() -> Profile {
        let p3 = Builtin::DisplayP3.profile();
        let t = Transform::new(p3, Builtin::LabD50.profile(), Intent::RelativeColorimetric, false).unwrap();
        let clut = craft_cms::Clut::sample(vec![9; 3], 3, |inp, out| t.eval(inp, out).unwrap()).unwrap();
        let ident = || craft_cms::pipeline::Stage::Curves(vec![craft_cms::Curve::Identity; 3]);
        let lut = craft_cms::profile::Lut {
            kind: craft_cms::profile::LutKind::Ab,
            inputs: 3,
            outputs: 3,
            stages: vec![ident(), craft_cms::pipeline::Stage::Clut(clut), ident()],
        };
        let mut p = p3.clone();
        p.class = craft_cms::ProfileClass::Input;
        p.pcs = craft_cms::Pcs::Lab;
        p.description = "Input-only P3".into();
        (p.matrix, p.trc) = (None, None);
        p.a2b = [Some(lut), None, None];
        p.b2a = [None, None, None];
        p.with_encoded_bytes()
    }

    #[test]
    fn input_only_profiles_are_converted_on_open() {
        // #3876: an iPhone photo's input-only profile was kept as the document's space, so
        // compositing anything into it failed with "RGB profile without matrix/TRC or BToA tags".
        let input = input_only_p3();
        assert!(Builtin::DisplayP3.profile().can_be_destination());
        assert!(!input.can_be_destination());
        let mut s = crate::session();
        let mut d = tagged("srgb");
        d.icc_profile = Some(input.to_bytes());
        let (photo, r) = s.open_document(d, None);
        assert_eq!((r["action"].as_str(), r["inputOnly"].as_bool(), r["ask"].as_bool()), (Some("converted"), Some(true), Some(true)));
        let doc = &s.active().unwrap().doc;
        assert!(desc(doc).unwrap().starts_with("sRGB"));
        // Converted from P3, not reinterpreted as sRGB.
        assert!((doc.layers[0].surface().unwrap().pixel(1, 1)[0] - 0.2).abs() > 0.01);
        let (other, _) = s.open_document(tagged("srgb"), None);
        s.execute("layer.copyToDocument", json!({"document": photo, "source": other})).unwrap();
        // Off still discards the profile, and profiles that can be a destination are still kept.
        s.execute("edit.colorSettings", json!({"policyRgb": "off"})).unwrap();
        let mut d = tagged("srgb");
        d.icc_profile = Some(input.to_bytes());
        let (_, r) = s.open_document(d, None);
        assert_eq!((r["action"].as_str(), r["inputOnly"].as_bool()), (Some("discarded"), Some(true)));
        s.execute("edit.colorSettings", json!({"policyRgb": "preserve"})).unwrap();
        let (_, r) = s.open_document(tagged("display-p3"), None);
        assert_eq!((r["action"].as_str(), r.get("inputOnly")), (Some("kept"), None));
    }

    /// A little-endian EXIF block whose Exif IFD holds ColorSpace = `space`.
    fn exif_color_space(space: u16) -> Vec<u8> {
        let mut b = b"Exif\0\0II\x2a\0\x08\0\0\0".to_vec();
        // IFD0: the Exif IFD pointer (LONG) to offset 26, then no next IFD.
        b.extend([1, 0, 0x69, 0x87, 4, 0, 1, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0]);
        // Exif IFD: ColorSpace (SHORT).
        b.extend([1, 0, 0x01, 0xA0, 3, 0, 1, 0, 0, 0]);
        b.extend(space.to_le_bytes());
        b.extend([0, 0, 0, 0, 0, 0]);
        b
    }

    fn untagged_camera_file(space: Option<u16>) -> Document {
        let mut d = tagged("srgb");
        d.icc_profile = None;
        d.metadata.exif = space.map(|v| Arc::new(exif_color_space(v)));
        d
    }

    /// The tag survives a real JPEG: written without an ICC profile, read back, opened as sRGB.
    #[test]
    fn exif_srgb_jpeg_round_trip() {
        let mut s = crate::session();
        s.execute("edit.colorSettings", json!({"workingRgb": "display-p3"})).unwrap();
        // Embed Color Profile off: an untagged document is otherwise tagged sRGB on export (#9325).
        let mut opts = photocraft_io::ExportOptions::default();
        opts.encode.embed_icc = false;
        let r = photocraft_io::export(&untagged_camera_file(Some(1)), "x.jpg", &opts).unwrap();
        let back = photocraft_io::import("x.jpg", &r.bytes).unwrap().document;
        assert!(back.icc_profile.is_none(), "no ICC profile in the file");
        let (_, r) = s.open_document(back, None);
        assert_eq!((r["action"].as_str(), r["exif"].as_bool()), (Some("kept"), Some(true)));
        assert!(desc(&s.active().unwrap().doc).unwrap().starts_with("sRGB"));
    }

    /// #204: a camera file with no ICC profile but EXIF ColorSpace = sRGB opens as sRGB, as in
    /// Photoshop; Ignore EXIF Profile Tag opens it untagged (the working space).
    #[test]
    fn exif_srgb_tag_unless_ignored() {
        let mut s = crate::session();
        // Working sRGB: tagged sRGB, nothing to ask.
        let (_, r) = s.open_document(untagged_camera_file(Some(1)), None);
        assert_eq!((r["action"].as_str(), r["exif"].as_bool(), r.get("ask")), (Some("kept"), Some(true), None));
        assert!(desc(&s.active().unwrap().doc).unwrap().starts_with("sRGB"));
        // Working Display P3, Preserve: it stays sRGB instead of being read as P3.
        s.execute("edit.colorSettings", json!({"policyRgb": "preserve", "workingRgb": "display-p3"})).unwrap();
        let (_, r) = s.open_document(untagged_camera_file(Some(1)), None);
        assert_eq!((r["action"].as_str(), r["mismatch"].as_bool(), r["exif"].as_bool()), (Some("kept"), Some(true), Some(true)));
        assert!(desc(&s.active().unwrap().doc).unwrap().starts_with("sRGB"));
        // Convert: converted from sRGB to P3, so the pixel values change.
        s.execute("edit.colorSettings", json!({"policyRgb": "convert"})).unwrap();
        let (_, r) = s.open_document(untagged_camera_file(Some(1)), None);
        assert_eq!(r["action"], "converted");
        let d = &s.active().unwrap().doc;
        assert_eq!(desc(d).as_deref(), Some("Display P3"));
        assert!((d.layers[0].surface().unwrap().pixel(1, 1)[0] - 0.2).abs() > 0.01);
        // Uncalibrated, no EXIF, or Ignore EXIF Profile Tag on: untagged, so the working space.
        s.execute("edit.colorSettings", json!({"policyRgb": "preserve"})).unwrap();
        for (space, ignore) in [(Some(0xFFFF), false), (None, false), (Some(1), true)] {
            s.execute("prefs.set", json!({"path": "fileHandling.ignoreExifProfileTag", "value": ignore})).unwrap();
            let (_, r) = s.open_document(untagged_camera_file(space), None);
            assert_eq!((r["action"].as_str(), r.get("exif")), (Some("assigned"), None), "{space:?}, ignore {ignore}");
            assert_eq!(desc(&s.active().unwrap().doc).as_deref(), Some("Display P3"));
        }
        // An embedded profile always wins over the EXIF tag.
        s.execute("prefs.set", json!({"path": "fileHandling.ignoreExifProfileTag", "value": false})).unwrap();
        let mut d = tagged("adobe-rgb-compat");
        d.metadata.exif = Some(Arc::new(exif_color_space(1)));
        let (_, r) = s.open_document(d, None);
        assert_eq!((r["action"].as_str(), r.get("exif")), (Some("kept"), None));
        assert_eq!(desc(&s.active().unwrap().doc), Some(Builtin::from_id("adobe-rgb-compat").unwrap().profile().description.clone()));
    }

    #[test]
    fn mode_conversion_uses_working_spaces() {
        let mut s = crate::session();
        s.execute("edit.colorSettings", json!({"workingRgb": "rec2020"})).unwrap();
        for depth in [8, 16, 32] {
            s.execute("file.new", json!({"width": 8, "height": 8, "mode": "gray", "depth": depth})).unwrap();
            s.execute("image.mode.rgb", json!({})).unwrap();
            let d = &s.active().unwrap().doc;
            assert_eq!(d.mode, ColorMode::Rgb);
            assert!(desc(d).unwrap().contains("2020"), "depth {depth}: {:?}", desc(d));
        }
        // "working" specs follow the settings too.
        let p = s.color().resolve("working-rgb", None, None).unwrap();
        assert!(p.description.contains("2020"));
    }

    #[test]
    fn mismatch_resolution_command() {
        let mut s = crate::session();
        s.open_document(tagged("adobe-rgb-compat"), None);
        s.execute("color.profileMismatch", json!({"action": "convert"})).unwrap();
        assert!(desc(&s.active().unwrap().doc).unwrap().starts_with("sRGB"));
        s.undo();
        s.execute("color.profileMismatch", json!({"action": "discard"})).unwrap();
        assert!(s.active().unwrap().doc.icc_profile.is_none());
        assert!(s.execute("color.profileMismatch", json!({"action": "explode"})).is_err());
    }
}

#[cfg(test)]
#[path = "convert_gradient_tests.rs"]
mod convert_gradient_tests;

#[cfg(test)]
mod convert_profile_bitmap_tests;

#[cfg(test)]
mod convert_profile_adjustment_tests;
