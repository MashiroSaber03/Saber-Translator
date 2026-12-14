//! Persistent preferences (Edit › Preferences), keyboard-shortcut, menu and toolbar
//! customisation, grouped like Photoshop's Preferences dialog sections.
//!
//! The whole set is plain serde data owned by the [`Session`] ([`Session::prefs`]), so every
//! frontend reads the same values and agents change them with `prefs.get` / `prefs.set` /
//! `prefs.reset`. Sections that only the GUI shell honours (cursors, checkerboard, guide colours,
//! interface theme…) live here too: keeping one document means the headless MCP server sees and
//! edits exactly what the desktop app persists, and the shell has no second store to keep in sync.
//!
//! The engine never touches the filesystem for preferences (it must build for wasm). Frontends
//! persist [`SavedPrefsExt::prefs_to_json`](crate::prefs::SavedPrefsExt::prefs_to_json) wherever the platform keeps settings (the desktop app: the
//! OS config directory; the web shell: browser storage) and restore it with
//! [`SavedPrefsExt::load_prefs_json`](crate::prefs::SavedPrefsExt::load_prefs_json).
//!
//! Engine-side values are applied by [`Session::apply_prefs`]: the history state limit and
//! History Options › Allow Non-Linear History (every open document), the effect-cache memory
//! budget, and units for commands that report lengths.
//! Colour settings (`colorSettings`) are stored with the colour state
//! ([`crate::color_cmds::ColorSettings`]) and persisted in the same document.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};
use craft::automation::agents::AgentSettings;
pub use craft::automation::agents::WhenAppClosed;

/// A string-valued choice enum with its JSON names (used to validate `prefs.set` and to fill
/// dropdowns in the Preferences dialog).
macro_rules! choice {
    ($(#[$m:meta])* $name:ident { $($var:ident = $s:literal),+ $(,)? } default $def:ident) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum $name { $(#[serde(rename = $s)] $var),+ }
        impl Default for $name {
            fn default() -> Self { Self::$def }
        }
        impl $name {
            pub const NAMES: &'static [&'static str] = &[$($s),+];
            pub fn name(self) -> &'static str {
                match self { $(Self::$var => $s),+ }
            }
            pub fn parse(s: &str) -> Option<Self> {
                match s { $($s => Some(Self::$var),)+ _ => None }
            }
        }
    };
}

choice!(
    /// Length units for rulers, the Info panel and size dialogs.
    Unit { Pixels = "pixels", Inches = "inches", Centimeters = "cm", Millimeters = "mm", Points = "points", Picas = "picas", Percent = "percent" } default Pixels
);
choice!(TypeUnit { Points = "points", Pixels = "pixels", Millimeters = "mm" } default Points);
choice!(PointSize { PostScript = "postScript", Traditional = "traditional" } default PostScript);
choice!(Interpolation { BicubicAutomatic = "bicubicAutomatic", Nearest = "nearestNeighbor", Bilinear = "bilinear", Bicubic = "bicubic", BicubicSmoother = "bicubicSmoother", BicubicSharper = "bicubicSharper", PreserveDetails = "preserveDetails" } default BicubicAutomatic);
choice!(ColorPicker { Adobe = "adobe", System = "system" } default Adobe);
choice!(AppearanceMode { Auto = "auto", Dark = "dark", Light = "light" } default Dark);
choice!(
    /// The interface density the Craft suite shares (Preferences › Interface › Size).
    UiDensity { Compact = "compact", Comfortable = "comfortable" } default Compact
);
choice!(CanvasColor { Default = "default", Black = "black", DarkGray = "darkGray", MediumGray = "mediumGray", LightGray = "lightGray", Custom = "custom" } default Default);
choice!(CanvasBorder { DropShadow = "dropShadow", Line = "line", None = "none" } default DropShadow);
choice!(UiScale { Auto = "auto", P75 = "75", P80 = "80", P85 = "85", P90 = "90", P95 = "95", P100 = "100", P105 = "105", P110 = "110", P115 = "115", P120 = "120", P125 = "125", P150 = "150", P175 = "175", P200 = "200", P250 = "250", P300 = "300" } default Auto);
choice!(
    /// Graphics backend of the desktop app's window and GPU canvas (applies at next launch).
    /// `auto` lets PhotoCraft pick (DX12 for Intel adapters on Windows); `cpu` composites on the
    /// CPU and draws the window with a software adapter where the platform has one. A start that
    /// crashes inside the graphics driver moves this to the next safer choice.
    GpuBackend { Auto = "auto", Vulkan = "vulkan", Dx12 = "dx12", Metal = "metal", Gl = "gl", Cpu = "cpu" } default Auto
);
choice!(
    /// Rendering policy, independent of the advanced graphics backend selection.
    /// CPU disables image acceleration; the native window may still need hardware graphics.
    RenderingMode { Auto = "auto", Gpu = "gpu", Cpu = "cpu" } default Auto
);
choice!(
    /// Linux display server of the desktop app's window (applies at next launch). `x11` runs
    /// PhotoCraft through XWayland on a Wayland session, where native file drag and drop works
    /// (winit 0.30 has none on Wayland, issue #386); fractional scaling may then look softer.
    /// It needs an X server (`DISPLAY`); without one PhotoCraft starts as `auto`. Other
    /// platforms ignore it.
    LinuxDisplayServer { Auto = "auto", X11 = "x11" } default Auto
);
choice!(UiFontSize { Tiny = "tiny", Small = "small", Medium = "medium", Large = "large" } default Small);
choice!(LogDestination { Metadata = "metadata", TextFile = "textFile", Both = "both" } default Metadata);
choice!(LogDetail { SessionsOnly = "sessionsOnly", Concise = "concise", Detailed = "detailed" } default Concise);
choice!(Ask { Always = "always", Never = "never", Ask = "ask" } default Always);
choice!(QuickExportFormat { Png = "png", Jpg = "jpg", Gif = "gif", Webp = "webp", Exr = "exr" } default Png);
choice!(ExportLocation { Ask = "ask", SameFolder = "sameFolder" } default Ask);
choice!(ExportMetadata { None = "none", Copyright = "copyright", All = "all" } default Copyright);
choice!(
    /// Painting cursors: Standard (tool icon), Precise (crosshair), Normal Brush Tip (the 50%
    /// opacity contour), Full Size Brush Tip (the whole diameter).
    PaintingCursor { Standard = "standard", Precise = "precise", NormalTip = "normalTip", FullSizeTip = "fullSizeTip" } default NormalTip
);
choice!(
    /// Right mouse button on the canvas with a painting tool: open the Brush Preset picker at the
    /// pointer (Photoshop), or erase with the current brush while dragging (Krita, Paint).
    RightClickPaint { BrushPicker = "brushPicker", Erase = "erase" } default BrushPicker
);
choice!(
    /// Windows: which pen input supplies pressure. Windows Ink is the default; WinTab needs
    /// Windows Ink turned off in the tablet driver's utility and a restart.
    TabletInput { WindowsInk = "windowsInk", WinTab = "winTab" } default WindowsInk
);
choice!(OtherCursor { Standard = "standard", Precise = "precise" } default Standard);
choice!(
    /// How thick the brush tip's outline is drawn: 1, 2, 2 (heavier on the diagonals) and 3 px at 100 % display
    /// scale, the outer edge the same for all four.
    BrushTipOutlineWeight { Thin = "thin", Normal = "normal", Bold = "bold", ExtraBold = "extraBold" } default Bold
);
choice!(CheckerSize { None = "none", Small = "small", Medium = "medium", Large = "large" } default Medium);
choice!(CheckerColors { Light = "light", Medium = "medium", Dark = "dark", Red = "red", Orange = "orange", Green = "green", Blue = "blue", Purple = "purple", Custom = "custom" } default Light);
choice!(GuideLineStyle { Lines = "lines", Dashed = "dashedLines" } default Lines);
choice!(LineStyle { Lines = "lines", Dashed = "dashedLines", Dots = "dots" } default Lines);
choice!(TextEngine { Modern = "modern", EastAsian = "eastAsian", WorldReady = "worldReady" } default WorldReady);
choice!(FontPreview { Off = "off", Small = "small", Medium = "medium", Large = "large", ExtraLarge = "extraLarge", Huge = "huge" } default Medium);
choice!(RawDepth { Eight = "8", Sixteen = "16" } default Sixteen);
choice!(RawSharpen { None = "none", Screen = "screen", Glossy = "glossy", Matte = "matte" } default None);
choice!(RawSharpenAmount { Low = "low", Standard = "standard", High = "high" } default Standard);
choice!(
    /// How a raw file's colour filter array is filled in when it is developed: AHD
    /// (Hirakawa–Parks) keeps edges cleanest, Malvar–He–Cutler is sharp and fast, bilinear is the
    /// fastest and softest. Photoshop's Camera Raw has no such choice.
    RawDemosaic { Ahd = "ahd", Mhc = "mhc", Bilinear = "bilinear" } default Ahd
);

impl Unit {
    /// Document pixels → this unit. `dpi` is the document resolution, `extent` the 100% length
    /// (for percent), `ppi` points per inch (72 PostScript, 72.27 traditional).
    pub fn from_px(self, px: f64, dpi: f64, extent: f64, ppi: f64) -> f64 {
        let dpi = dpi.max(1e-6);
        match self {
            Unit::Pixels => px,
            Unit::Inches => px / dpi,
            Unit::Centimeters => px / dpi * 2.54,
            Unit::Millimeters => px / dpi * 25.4,
            Unit::Points => px / dpi * ppi,
            Unit::Picas => px / dpi * ppi / 12.0,
            Unit::Percent => px / extent.max(1e-6) * 100.0,
        }
    }
    /// This unit → document pixels (inverse of [`Unit::from_px`]).
    pub fn to_px(self, v: f64, dpi: f64, extent: f64, ppi: f64) -> f64 {
        let dpi = dpi.max(1e-6);
        match self {
            Unit::Pixels => v,
            Unit::Inches => v * dpi,
            Unit::Centimeters => v / 2.54 * dpi,
            Unit::Millimeters => v / 25.4 * dpi,
            Unit::Points => v / ppi.max(1e-6) * dpi,
            Unit::Picas => v * 12.0 / ppi.max(1e-6) * dpi,
            Unit::Percent => v * extent / 100.0,
        }
    }
    /// Short suffix for readouts ("px", "in", "cm", …).
    pub fn suffix(self) -> &'static str {
        match self {
            Unit::Pixels => "px",
            Unit::Inches => "in",
            Unit::Centimeters => "cm",
            Unit::Millimeters => "mm",
            Unit::Points => "pt",
            Unit::Picas => "pica",
            Unit::Percent => "%",
        }
    }
    /// Decimal places a readout in this unit needs, following Photoshop: whole pixels, one place
    /// for points and percent, two for millimetres, centimetres and picas, three for inches
    /// (#2434). [`fmt_decimals`] rounds to this many places and drops trailing zeros.
    pub fn decimals(self) -> usize {
        match self {
            Unit::Pixels => 0,
            Unit::Points | Unit::Percent => 1,
            Unit::Millimeters | Unit::Centimeters | Unit::Picas => 2,
            Unit::Inches => 3,
        }
    }
    /// A length as typed in Photoshop's numeric fields: a number with an optional unit suffix
    /// ("50%", "2.5 cm", "12pt", "3pc", "1,5 in", "100"). Returns the number and its unit (`None`
    /// when there is no suffix, so the caller picks the default), or `None` if the text is not a
    /// finite number followed by a known unit.
    pub fn parse_length(text: &str) -> Option<(f64, Option<Unit>)> {
        let t = text.trim();
        let end = t.find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | ',' | '-' | '+'))).unwrap_or(t.len());
        let (number, suffix) = t.split_at(end);
        let v: f64 = number.trim().replace(',', ".").parse().ok()?;
        if !v.is_finite() {
            return None;
        }
        let suffix = suffix.trim();
        let unit = if suffix.is_empty() { None } else { Some(Unit::from_suffix(suffix)?) };
        Some((v, unit))
    }
    /// A length typed as Photoshop's numeric fields take arithmetic (#10440): lengths and numbers
    /// joined by `+`, `-`, `*` and `/`, e.g. "100% / 3", "100% - 50px", "1in + 10", "2 * 50 px".
    /// `*` and `/` bind tighter, and `−` (U+2212) is a minus. A number without a unit added or
    /// subtracted takes the first operand's unit (Photoshop: "1in + 10" is 11 in), or `default`
    /// when the first has none; one multiplied or divided is a plain number. `to_px` converts a
    /// value in a unit. `None` when the text is over 1024 bytes (the numeric fields' cap) or isn't
    /// such an expression, multiplies two lengths, divides by a length or by zero, or the result
    /// isn't finite.
    pub fn eval_length(text: &str, default: Unit, to_px: impl Fn(f64, Unit) -> f64) -> Option<f64> {
        if text.len() > 1024 {
            return None;
        }
        let text = text.replace('−', "-");
        // Tokens: operators, and operands (a number with an optional unit suffix).
        let mut ops = Vec::new();
        let mut operands: Vec<(f64, Option<Unit>)> = Vec::new();
        let mut rest = text.trim();
        let mut want_operand = true;
        while !rest.is_empty() {
            if want_operand {
                let num_end = rest
                    .char_indices()
                    .find(|&(i, c)| !(c.is_ascii_digit() || matches!(c, '.' | ',') || (i == 0 && matches!(c, '-' | '+'))))
                    .map_or(rest.len(), |(i, _)| i);
                let after = &rest[num_end..];
                let unit_end = after.find(['+', '-', '*', '/']).unwrap_or(after.len());
                let (v, unit) = Unit::parse_length(&rest[..num_end + unit_end])?;
                operands.push((v, unit));
                rest = after[unit_end..].trim_start();
                want_operand = false;
            } else {
                let op = rest.chars().next()?;
                if !matches!(op, '+' | '-' | '*' | '/') {
                    return None;
                }
                ops.push(op);
                rest = rest[1..].trim_start();
                want_operand = true;
            }
        }
        if want_operand || operands.is_empty() {
            return None;
        }
        let first_unit = operands[0].1.unwrap_or(default);
        // Fold the products and quotients into terms: (sum of px for unit factors, scalar, has a unit).
        let mut terms: Vec<(char, f64, Option<Unit>)> = Vec::new();
        let (mut sign, mut value, mut unit) = ('+', operands[0].0, operands[0].1);
        for (op, (v, u)) in ops.iter().zip(operands.iter().skip(1)) {
            match op {
                '*' => {
                    if unit.is_some() && u.is_some() {
                        return None;
                    }
                    value *= v;
                    unit = unit.or(*u);
                }
                '/' => {
                    if u.is_some() || *v == 0.0 {
                        return None;
                    }
                    value /= v;
                }
                _ => {
                    terms.push((sign, value, unit));
                    (sign, value, unit) = (*op, *v, *u);
                }
            }
        }
        terms.push((sign, value, unit));
        let px: f64 = terms.iter().map(|&(s, v, u)| if s == '-' { -1.0 } else { 1.0 } * to_px(v, u.unwrap_or(first_unit))).sum();
        px.is_finite().then_some(px)
    }
    /// The unit a typed suffix names, in any case: `px`, `in` or `"`, `cm`, `mm`, `pt`, `pc` or
    /// `pica`, `%`, and their long forms (`pixels`, `inches`, `centimetres`…). The one table every
    /// length field reads.
    pub fn from_suffix(suffix: &str) -> Option<Unit> {
        Some(match suffix.to_ascii_lowercase().as_str() {
            "px" | "pixel" | "pixels" => Unit::Pixels,
            "in" | "inch" | "inches" | "\"" => Unit::Inches,
            "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Unit::Centimeters,
            "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Unit::Millimeters,
            "pt" | "point" | "points" => Unit::Points,
            "pc" | "pica" | "picas" => Unit::Picas,
            "%" | "percent" => Unit::Percent,
            _ => return None,
        })
    }
}

impl PointSize {
    /// Points per inch.
    pub fn per_inch(self) -> f64 {
        match self {
            PointSize::PostScript => 72.0,
            PointSize::Traditional => 72.27,
        }
    }
}

// ------------------------------------------------------------------ sections

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct General {
    pub color_picker: ColorPicker,
    /// Default resampling for Image Size and transforms.
    pub image_interpolation: Interpolation,
    pub beep_when_done: bool,
    pub export_clipboard: bool,
    pub resize_image_during_place: bool,
    pub always_create_smart_objects_when_placing: bool,
    /// Place files without opening Free Transform on them (#8492). Only the interactive place
    /// (File ▸ Place, canvas drops) opens Free Transform; `file.placeEmbedded`/`file.placeLinked`
    /// run with a `path` (actions, scripts, automation) never do, so this doesn't affect them.
    pub skip_transform_when_placing: bool,
    /// Scroll wheel zooms instead of panning.
    pub zoom_with_scroll_wheel: bool,
    /// Wheel zoom eases over the frames of a notch; off, a notch is one instant ×1.1 step.
    pub animated_zoom: bool,
    pub zoom_resizes_windows: bool,
    pub use_legacy_free_transform: bool,
    pub auto_show_home_screen: bool,
    /// Desktop: check published stable releases once in the background at launch.
    pub automatically_check_updates: bool,
}

impl Default for General {
    fn default() -> Self {
        Self {
            color_picker: ColorPicker::Adobe,
            image_interpolation: Interpolation::BicubicAutomatic,
            beep_when_done: false,
            export_clipboard: true,
            resize_image_during_place: true,
            always_create_smart_objects_when_placing: true,
            skip_transform_when_placing: false,
            zoom_with_scroll_wheel: false,
            animated_zoom: true,
            zoom_resizes_windows: false,
            use_legacy_free_transform: false,
            auto_show_home_screen: true,
            automatically_check_updates: true,
        }
    }
}

/// Preferences › Interface. The fields are in the page's order (its groups show in the order of their first row):
/// Appearance (mode, themes, canvas), Presentation (language, font size, scale), then the options.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Interface {
    pub appearance_mode: AppearanceMode,
    /// The theme id of the dark slot (`craft.artcraft`, a library theme's id, ...); a name saved before theme ids reads as its id.
    #[serde(deserialize_with = "theme_ids::theme")]
    pub dark_theme: String,
    /// The theme id of the light slot.
    #[serde(deserialize_with = "theme_ids::theme")]
    pub light_theme: String,
    /// Theme ids starred in Preferences › Interface; #13581 decides where they show.
    #[serde(deserialize_with = "theme_ids::themes")]
    pub favorite_themes: Vec<String>,
    /// Compact or Comfortable controls, shared with the other Craft apps like the mode and themes (#17096).
    pub density: UiDensity,
    /// Pasteboard colour in standard screen mode (`canvasCustomColor` when "custom").
    pub canvas_color: CanvasColor,
    pub canvas_custom_color: String,
    /// Document border in standard screen mode.
    pub canvas_border: CanvasBorder,
    /// UI language: `auto` (follow the system) or a language code such as `en`, `ja`. The list of
    /// languages belongs to the shell (`ui-egui` i18n); an unknown code falls back to `auto`.
    /// Command ids and the control protocol stay English.
    pub language: String,
    pub ui_font_size: UiFontSize,
    pub ui_scale: UiScale,
    /// Show the repeating dot pattern on the canvas surround (including the empty workspace).
    /// Disable for a uniform background, for example on OLED displays (#2264).
    pub show_canvas_dots: bool,
    /// List recent files on the Home screen (the empty workspace). Off hides the list; the
    /// recent files themselves are kept and File > Open Recent still shows them.
    pub show_home_recent_files: bool,
    pub show_channels_in_color: bool,
    pub dynamic_color_sliders: bool,
    /// Draw menu item colours set with Edit › Menus.
    pub show_menu_colors: bool,
    /// Layers panel thumbnails frame the layer's own pixels instead of the whole canvas, so small
    /// objects in a large document stay visible (Photoshop's Clip Thumbnails to Layer Bounds; #4281).
    pub clip_thumbnails_to_layer_bounds: bool,
    pub show_tooltips: bool,
    /// Move tool drags show only the layer's outline and an arrow, leaving its pixels in place
    /// until release. Off (the default), the pixels follow the pointer live inside the outline.
    pub show_bounding_box_when_dragging_layer: bool,
    /// Windows and Linux: use the system's title bar and window buttons instead of PhotoCraft's
    /// own one-row title bar (tiling window managers, desktops that draw their own decorations;
    /// #1271, #1316). The integrated title bar remains the default on Linux and Windows;
    /// the system frame is opt-in. Read when the app starts. macOS always uses the system's.
    pub system_title_bar: bool,
    /// Show the active document's file name in the title bar and the OS window title. The tabs
    /// already name the file, so this can be turned off for a plain "PhotoCraft" title (#5037).
    /// The unsaved-changes mark stays either way.
    pub show_file_name_in_title: bool,
    /// Notices (the lower-right cards) hide themselves after
    /// [`Interface::notification_duration_seconds`] unless the pointer rests on them (#2022).
    pub notification_auto_hide: bool,
    /// Seconds a notice stays on screen before it hides itself (Auto Hide Notifications).
    pub notification_duration_seconds: u32,
}

impl Interface {
    /// The theme id of the slot the appearance mode shows; `Auto` answers the dark slot, since the
    /// system's mode is the shell's to read.
    pub fn shown_theme(&self) -> &str {
        match self.appearance_mode {
            AppearanceMode::Light => &self.light_theme,
            AppearanceMode::Dark | AppearanceMode::Auto => &self.dark_theme,
        }
    }

    /// The single-theme preference (`interface.theme`): a theme name or id puts its theme in the
    /// slot of its mode. A name that says a mode also becomes the appearance mode; an id (what
    /// `prefs.get` returns) goes in the slot the appearance mode shows and leaves the mode alone.
    fn set_legacy_theme(&mut self, value: &Value) -> std::result::Result<(), String> {
        let (id, dark) = value.as_str().and_then(theme_ids::parse).ok_or_else(|| format!("unknown theme `{value}`"))?;
        let id = id.to_string();
        let dark = dark.unwrap_or(self.appearance_mode != AppearanceMode::Light);
        if dark {
            self.dark_theme = id;
        } else {
            self.light_theme = id;
        }
        if value.as_str().is_some_and(|name| theme_ids::alias(name).is_some()) {
            self.appearance_mode = if dark { AppearanceMode::Dark } else { AppearanceMode::Light };
        }
        Ok(())
    }

    /// Whether `interface.theme` inside a section or root object asks for a change. Clients write
    /// back the section `prefs.get` returned, theme included; applying that unchanged theme after
    /// the slots would undo a slot edit made in the same object.
    fn section_theme_changes(&self, value: &Value) -> bool {
        value.as_str() != Some(self.shown_theme())
    }
}

impl Default for Interface {
    fn default() -> Self {
        Self {
            appearance_mode: AppearanceMode::Dark,
            dark_theme: "craft.artcraft".into(),
            light_theme: "craft.pro".into(),
            favorite_themes: Vec::new(),
            density: UiDensity::Compact,
            canvas_color: CanvasColor::Default,
            canvas_custom_color: "#282828".into(),
            show_canvas_dots: true,
            show_home_recent_files: true,
            canvas_border: CanvasBorder::DropShadow,
            ui_scale: UiScale::Auto,
            language: "auto".into(),
            ui_font_size: UiFontSize::Small,
            show_channels_in_color: false,
            dynamic_color_sliders: true,
            show_menu_colors: true,
            clip_thumbnails_to_layer_bounds: false,
            show_tooltips: true,
            show_bounding_box_when_dragging_layer: false,
            system_title_bar: false,
            show_file_name_in_title: true,
            notification_auto_hide: true,
            notification_duration_seconds: 6,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Workspace {
    pub auto_collapse_icon_panels: bool,
    pub auto_show_hidden_panels: bool,
    pub open_documents_as_tabs: bool,
    pub enable_floating_document_window_docking: bool,
    pub large_tabs: bool,
    pub enable_narrow_options_bar: bool,
    pub remember_workspace_changes: bool,
}

impl Default for Workspace {
    fn default() -> Self {
        Self {
            auto_collapse_icon_panels: false,
            auto_show_hidden_panels: true,
            open_documents_as_tabs: true,
            enable_floating_document_window_docking: true,
            large_tabs: false,
            enable_narrow_options_bar: false,
            remember_workspace_changes: true,
        }
    }
}

impl Workspace {
    /// Preferences ▸ Workspace ▸ Enable Narrow Options Bar: the options bar drops to its compact
    /// height, as in Photoshop, so the document gets more room (see `panels::options_bar`).
    pub fn narrow_options_bar(&self) -> bool {
        self.enable_narrow_options_bar
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Tools {
    pub show_tooltips: bool,
    /// Tool keys cycle a tool group only with ⇧ held (Photoshop's "Use Shift Key for Tool Switch", on by default there too).
    pub use_shift_key_for_tool_switch: bool,
    pub zoom_clicked_point_to_center: bool,
    pub enable_flick_panning: bool,
    pub vary_round_brush_hardness_on_hud: bool,
    pub disable_brush_opacity_on_hud: bool,
    /// Round snapped vector and transform coordinates to whole pixels.
    pub snap_vector_tools_and_transforms_to_pixel_grid: bool,
    /// The size and angle readouts beside the pointer while a marquee or crop frame is drawn,
    /// resized or turned (off: none).
    pub show_transformation_values: bool,
    /// Show the transform box's reference point, also controlled by its options-bar checkbox.
    pub show_reference_point: bool,
    /// Move tool with Auto-Select: outline the layer a click would pick under the pointer.
    pub show_highlight_on_rollover: bool,
    pub overscroll: bool,
    pub double_click_layer_mask_launches_select_and_mask: bool,
    /// What the right mouse button does on the canvas with the Brush and other painting tools.
    pub right_click_with_painting_tools: RightClickPaint,
    /// Pen tablets: pressure, tilt and rotation reach the brush (off: a pen paints like a mouse).
    pub use_tablet_pressure: bool,
    /// Use the active painting tool's tip geometry for the stylus eraser end.
    #[serde(default)]
    pub erase_with_brush_tip_on_stylus_eraser: bool,
    /// Windows: which pen input supplies pressure. Windows Ink is the default; WinTab needs
    /// Windows Ink turned off in the tablet driver's utility and a restart.
    pub tablet_input: TabletInput,
    /// Pen pressure response: `[input, output]` control points in 0..1 that the pen's pressure
    /// passes through before it reaches any brush ([`PressureCurve`]). Linear by default.
    pub pressure_curve: Vec<[f32; 2]>,
    /// Arrow-key nudges of one thing (the selected layers, the selection outline, the Free
    /// Transform box) that follow each other within [`Tools::nudge_bundle_pause_ms`] are one
    /// History state (#2259). Off: every press is a state.
    pub bundle_nudges: bool,
    /// The longest pause, in milliseconds, between two nudges that still bundle into one state.
    /// Longer than a key's auto-repeat delay (about half a second), so a held key is one state,
    /// and than a few seconds of looking between taps, which still nudge as one state (#18141).
    pub nudge_bundle_pause_ms: u32,
}

impl Default for Tools {
    fn default() -> Self {
        Self {
            show_tooltips: true,
            use_shift_key_for_tool_switch: true,
            zoom_clicked_point_to_center: false,
            enable_flick_panning: true,
            vary_round_brush_hardness_on_hud: true,
            disable_brush_opacity_on_hud: false,
            snap_vector_tools_and_transforms_to_pixel_grid: true,
            show_transformation_values: true,
            show_reference_point: false,
            show_highlight_on_rollover: true,
            overscroll: true,
            double_click_layer_mask_launches_select_and_mask: true,
            right_click_with_painting_tools: RightClickPaint::BrushPicker,
            use_tablet_pressure: true,
            erase_with_brush_tip_on_stylus_eraser: false,
            tablet_input: TabletInput::WindowsInk,
            pressure_curve: vec![[0.0, 0.0], [1.0, 1.0]],
            bundle_nudges: true,
            nudge_bundle_pause_ms: 5000,
        }
    }
}

/// Preferences › Tools › Pressure Curve, ready to evaluate: the same monotone cubic every brush
/// dynamic uses for its own control ([`photocraft_paint::ResponseCurve`]), sanitised the same way,
/// since a whole-section update or a hand-edited preferences file can store anything.
pub use photocraft_paint::ResponseCurve as PressureCurve;

mod cmds;
mod customize;
mod files;
#[cfg(test)]
mod legacy_channel_tests;
#[cfg(test)]
mod legacy_undo_tests;
#[cfg(test)]
mod menus_color_list_tests;
#[cfg(test)]
mod menus_hideable_tests;
pub mod save_formats;
mod saved;
mod shortcuts;
mod store;
mod validate;

pub use cmds::{RESET_WARNING_DIALOGS, WARNING_DIALOG_KEYS, WARNING_DIALOG_RESTORED, specs};
pub use customize::MENU_COLORS;
#[cfg(test)]
pub(crate) use files::write_files_atomically;
pub use saved::{LEGACY_PREFS_FILE, SavedPrefs, SavedPrefsExt, parse_legacy_prefs, parse_legacy_slots, parse_prefs_json, reset_value};
#[cfg(not(target_arch = "wasm32"))]
pub use saved::{read_saved, settle_loaded, store_options};
pub use shortcuts::{
    ALTERNATE_SHORTCUTS, BindKind, LEGACY_CHANNEL_SHORTCUTS, LEGACY_UNDO_SHORTCUTS, MAX_ALTERNATES, MIXER_BRUSH_COMMANDS, PLAY_SHORTCUT_PREFIX, ShortcutSet,
    TEMPORARY_TOOLS, alternate_keys, bindable_items, conflicts, default_alternates, is_action_key, normalize_shortcut, replaced_by_legacy_channel_keys,
    reserved_shortcut, undo_key,
};
use store::read_lenient;
pub use store::{InvalidPref, PREFS_VERSION, PrefsStore, read_section};
pub use validate::{HIDDEN_UNTIL_IMPLEMENTED, LINUX_ONLY, SECTIONS, choices, gpu_adapter_matches, gridline_range, is_color, is_hidden, parse_hex, range};
#[path = "prefs/theme_ids.rs"]
pub mod theme_ids;
use validate::{check_value, get_path, keyed, set_path};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct HistoryLog {
    pub enabled: bool,
    pub destination: LogDestination,
    /// Text file the log is appended to (destination textFile/both).
    pub file_path: String,
    pub detail: LogDetail,
}

impl Default for HistoryLog {
    fn default() -> Self {
        Self { enabled: false, destination: LogDestination::Metadata, file_path: String::new(), detail: LogDetail::Concise }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct FileHandling {
    pub image_previews: Ask,
    pub lowercase_extension: bool,
    /// File › Save a Copy suggests the document's own name rather than "<name> copy" (#8080).
    pub do_not_append_copy: bool,
    /// Saves run in the background while you keep working (on), or in the foreground under a
    /// modal progress dialog that blocks the app until the file is written (off).
    pub save_in_background: bool,
    /// Save recovery information (crash recovery autosave).
    pub autosave: bool,
    /// Minutes between autosaves of documents with unsaved changes: one of
    /// [`INTERVAL_CHOICES_MINUTES`](craft::platform::autosave::INTERVAL_CHOICES_MINUTES). An older
    /// file's free value reads as the nearest choice ([`nearest_autosave_minutes`]).
    #[serde(deserialize_with = "autosave_minutes")]
    pub autosave_minutes: u32,
    /// Offer to reopen recovered documents at launch.
    pub recover_on_launch: bool,
    /// Open a file with no ICC profile as untagged even when its EXIF ColorSpace tag says sRGB.
    pub ignore_exif_profile_tag: bool,
    /// PDF import resolution in DPI; the document keeps it so the page's print size is preserved.
    pub pdf_dpi: f32,
    /// The first PDF page to import (1-based; 0 imports from the first page).
    pub pdf_first_page: u32,
    /// The last PDF page to import (1-based; 0 imports to the last page).
    pub pdf_last_page: u32,
    /// Most renderers write ACEScg EXRs without stating the colour space. With this on, an EXR
    /// that would otherwise open as linear sRGB opens as ACEScg (AP1, linear) instead.
    pub exr_aces_cg: bool,
    pub ask_before_saving_layered_tiff: bool,
    pub maximize_psd_compatibility: Ask,
    /// A `.pcraft` save also writes the flattened document at its canvas size as
    /// `composite/full.png`. Off by default.
    pub pcraft_full_composite: bool,
    /// SVG groups deeper than this are rasterised on import; parser and document safety caps remain fixed.
    pub rasterize_svg_groups_deeper_than: u32,
    pub recent_file_count: u32,
    /// Most recently opened files, newest first (File › Open Recent).
    pub recent_files: Vec<String>,
    /// A folder whose `.cube`, `.3dl` and `.look` files Color Lookup lists under its built-in
    /// looks (native only, #6558). Empty lists none.
    pub lut_folder: String,
}

/// The autosave choice nearest to `minutes`, the larger one on a tie: 1-4 read as 5, 45 as 60 and
/// 240 as 60.
pub fn nearest_autosave_minutes(minutes: u32) -> u32 {
    craft::platform::autosave::INTERVAL_CHOICES_MINUTES
        .into_iter()
        .min_by_key(|choice| (choice.abs_diff(minutes), std::cmp::Reverse(*choice)))
        .unwrap_or(minutes)
}

/// `fileHandling.autosaveMinutes` as stored (a count, or an older file's text), snapped to a choice.
fn autosave_minutes<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<u32, D::Error> {
    craft::platform::autosave::deserialize_minutes(d).map(nearest_autosave_minutes)
}

impl FileHandling {
    /// What File › Save a Copy appends to the document's name: " copy", or nothing with Do not
    /// append "copy" to filename when saving a copy (#8080).
    pub fn copy_suffix(&self) -> &'static str {
        if self.do_not_append_copy { "" } else { " copy" }
    }
}

impl Default for FileHandling {
    fn default() -> Self {
        Self {
            image_previews: Ask::Always,
            lowercase_extension: true,
            do_not_append_copy: false,
            save_in_background: true,
            autosave: true,
            autosave_minutes: 10,
            recover_on_launch: true,
            ignore_exif_profile_tag: false,
            pdf_dpi: 300.0,
            pdf_first_page: 0,
            pdf_last_page: 0,
            exr_aces_cg: false,
            ask_before_saving_layered_tiff: true,
            maximize_psd_compatibility: Ask::Always,
            pcraft_full_composite: false,
            rasterize_svg_groups_deeper_than: photocraft_doc::MAX_GROUP_DEPTH as u32,
            recent_file_count: 20,
            recent_files: Vec::new(),
            lut_folder: String::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Export {
    pub quick_export_format: QuickExportFormat,
    pub quick_export_location: ExportLocation,
    pub jpeg_quality: u32,
    /// Keep the existing lossless Quick Export default until the user opts into lossy WebP.
    pub webp_lossless: bool,
    pub webp_quality: u32,
    pub metadata: ExportMetadata,
    pub convert_to_srgb: bool,
    /// The folder the last successful export through a save dialog went to (Export As, Quick
    /// Export, Save for Web, ...). The next export dialog starts there; empty until the first
    /// export, and ignored while the folder no longer exists (#10192).
    pub last_folder: String,
}

impl Default for Export {
    fn default() -> Self {
        Self {
            quick_export_format: QuickExportFormat::Png,
            quick_export_location: ExportLocation::Ask,
            jpeg_quality: 85,
            webp_lossless: true,
            webp_quality: 85,
            metadata: ExportMetadata::Copyright,
            convert_to_srgb: true,
            last_folder: String::new(),
        }
    }
}

/// [`Performance::memory_usage_mb`]'s default.
pub const DEFAULT_MEMORY_USAGE_MB: u32 = 8192;

/// [`Performance::memory_usage_percent`]'s default, in percent of the machine's memory: also the
/// share History is capped at when the percent is unset.
pub const DEFAULT_MEMORY_USAGE_PERCENT: u8 = 70;

/// The most Memory Usage the web build honours, in MB: a wasm module's linear memory tops out at
/// 4 GiB, so a larger allowance (the desktop default is 8 GiB) would never trim anything. The
/// effect cache is capped at it on every 32-bit build ([`SMALL_ADDRESS_SPACE`]).
const WASM_MEMORY_USAGE_CAP_MB: u32 = 1536;

/// A 32-bit address space (wasm32, 32-bit Windows): an effect cache budget beyond
/// [`WASM_MEMORY_USAGE_CAP_MB`] would never evict before allocation fails.
const SMALL_ADDRESS_SPACE: bool = cfg!(target_pointer_width = "32");

/// The Memory Usage a build honours for a `stored` preference: capped on the web build (`web`).
/// Separate from the target check so native tests exercise both.
fn honoured_memory_usage_mb(stored: u32, web: bool) -> u32 {
    if web { stored.min(WASM_MEMORY_USAGE_CAP_MB) } else { stored }
}

/// The smallest Effect Cache the Preferences dialog and `prefs.set` accept, in MB.
const EFFECT_CACHE_MIN_MB: u32 = 16;

/// The largest Effect Cache the Preferences dialog and `prefs.set` accept, in MB: on a build with
/// a 32-bit address space (`small`) the cap there, so the field shows the budget the cache gets.
fn effect_cache_max_mb(small: bool) -> u32 {
    if small { WASM_MEMORY_USAGE_CAP_MB } else { 65536 }
}

/// The nearest Effect Cache the field accepts to a `stored` preference, in MB, on a build with a
/// 32-bit address space (`small`) or not. Separate from the target check so native tests exercise
/// both.
fn accepted_effect_cache_mb(stored: u32, small: bool) -> u32 {
    stored.clamp(EFFECT_CACHE_MIN_MB, effect_cache_max_mb(small))
}

/// The layer-effect cache budget a build honours for a `stored` preference, in bytes: within the
/// range the field accepts, so a hand-edited 0 reports 16 MB, not 0. Separate from the target
/// check so native tests exercise both.
fn effect_cache_budget_bytes_for(stored: u32, small: bool) -> u64 {
    u64::from(accepted_effect_cache_mb(stored, small)) << 20
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Performance {
    /// Memory PhotoCraft may use, in MB: bounds each document's pixels plus its History (the
    /// oldest states are dropped beyond it), and the result of one transform.
    pub memory_usage_mb: u32,
    /// Percent of physical RAM for the complete process; None preserves the legacy MB limit.
    #[serde(default)]
    pub memory_usage_percent: Option<u8>,
    /// Undo steps kept per document (History panel states).
    pub history_states: u32,
    /// Cache Levels, 1–8: the highest cache level the Histogram panel counts a large document at
    /// (level n counts a proxy 2^(n-1) times smaller; 1 counts every pixel). Lower is more
    /// accurate, higher faster. The panel picks the level from the document's size up to this;
    /// the web build, which counts on the UI thread, reduces documents from a quarter of the size
    /// the desktop does. Uncached Refresh always counts at level 1.
    pub cache_levels: u32,
    /// Side of the GPU canvas texture tiles, in pixels (applies at next launch).
    pub cache_tile_size: u32,
    /// Draw the canvas with the GPU (applies at next launch).
    pub use_gpu: bool,
    /// Explicit rendering policy. None preserves older useGpu/gpuBackend preferences.
    pub rendering_mode: Option<RenderingMode>,
    /// Graphics backend (applies at next launch; see [`GpuBackend`]).
    pub gpu_backend: GpuBackend,
    /// Which graphics adapter the window and canvas use on a machine with several (applies at
    /// next launch): part of the adapter's name, matched case-insensitively ("nvidia", "arc"). Empty
    /// is automatic. `PHOTOCRAFT_GPU_ADAPTER` overrides it for one launch. If nothing matches or the
    /// match can't present to the window, startup falls back to automatic and says so.
    pub gpu_adapter: String,
    /// Live previews of large documents (adjustment and filter dialogs, an adjustment layer's
    /// sliders while they drag) render on a reduced copy: fast, but blocky when zoomed in. Off:
    /// they render at full resolution.
    pub low_resolution_previews: bool,
    /// Low-latency drawing (applies at next launch): frames reach the screen without waiting for
    /// vsync, so a stroke follows the pen about 50 ms sooner (the swap chain's wait, #1343). wgpu
    /// picks Immediate where the driver has it (most Vulkan and DX12 drivers on Windows and X11),
    /// so the canvas usually tears while it changes; Mailbox (no tearing) only where Immediate is
    /// missing. Frames are capped at 240 fps. Off (the default): vsync, smooth but late. Desktop
    /// only.
    pub low_latency_drawing: bool,
    /// Linux display server (applies at next launch; see [`LinuxDisplayServer`]).
    pub linux_display_server: LinuxDisplayServer,
    /// GPU memory the canvas compositor may hold for layer pages and effect maps, in MB; 0 is
    /// automatic (a graphics card's own memory isn't charged for the document's pixels, memory
    /// shared with the system is). Layers that don't fit redraw the whole document on the CPU.
    pub gpu_memory_mb: u32,
    /// Memory budget of the layer-effect cache, in MB.
    pub effect_cache_mb: u32,
    pub legacy_compositing: bool,
}

impl Performance {
    /// Resolve old preferences without allowing legacy flags to override an explicit mode.
    pub fn effective_rendering_mode(&self) -> RenderingMode {
        self.rendering_mode.unwrap_or_else(|| if !self.use_gpu || self.gpu_backend == GpuBackend::Cpu { RenderingMode::Cpu } else { RenderingMode::Auto })
    }

    /// [`Performance::memory_usage_mb`] as the build can honour it: capped on the web, where the
    /// stored preference (a saved 8192 still loads) is larger than the module's address space.
    pub fn effective_memory_usage_mb(&self) -> u32 {
        honoured_memory_usage_mb(self.memory_usage_mb, cfg!(target_arch = "wasm32"))
    }

    /// Pixel memory a document and its History may hold (Memory Usage), in bytes: beyond it
    /// the oldest history states are dropped. Never more than the Memory Usage percent
    /// ([`Performance::memory_usage_percent`], [`DEFAULT_MEMORY_USAGE_PERCENT`] when unset) of
    /// this machine's memory when it is known ([`crate::memory::physical_memory`]): the 8 GB
    /// default would otherwise let History fill an 8 GB machine. When the machine's memory is
    /// unknown or reported as 0, the stored preference is used unchanged.
    pub fn history_budget_bytes(&self) -> usize {
        self.history_budget_for(crate::memory::physical_memory())
    }

    /// [`Self::history_budget_bytes`] on a machine with `ram` bytes: the smaller of the
    /// preference and `ram / 100 * percent` (integer division, so it rounds down; the percent
    /// clamped to 1-95, as [`photocraft_raster::memory::budgets`] does for the process ceiling). `None` and `Some(0)`
    /// mean unknown and give the preference. Saturates at `usize::MAX` on 32-bit targets.
    pub fn history_budget_for(&self, ram: Option<u64>) -> usize {
        let pref = (self.effective_memory_usage_mb() as usize).saturating_mul(1 << 20);
        match ram.filter(|&r| r > 0) {
            Some(ram) => {
                let percent = u64::from(self.memory_usage_percent.unwrap_or(DEFAULT_MEMORY_USAGE_PERCENT).clamp(1, 95));
                pref.min(usize::try_from(ram / 100 * percent).unwrap_or(usize::MAX))
            }
            None => pref,
        }
    }

    /// The byte limit History enforces now: none (only History States) while the scratch disk
    /// is spilling, since tiles only History holds go to disk instead; otherwise
    /// [`Self::history_budget_bytes`].
    pub fn history_cap_bytes(&self) -> usize {
        if photocraft_raster::spill::enabled() { 0 } else { self.history_budget_bytes() }
    }

    /// Pixel bytes kept in memory before tiles move to the scratch disk: half of Memory Usage
    /// (the rest is for the GPU canvas, caches and the app). `PHOTOCRAFT_TILE_BUDGET_MB`
    /// overrides it (tests, stress runs).
    pub fn tile_budget_bytes(&self) -> usize {
        let bytes = std::env::var("PHOTOCRAFT_TILE_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb.saturating_mul(1 << 20))
            .unwrap_or_else(|| u64::from(self.effective_memory_usage_mb()).saturating_mul(1 << 20) / 2);
        usize::try_from(bytes).unwrap_or(usize::MAX)
    }

    /// The layer-effect cache budget the build honours, in bytes: [`Performance::effect_cache_mb`],
    /// capped at 1536 MB on 32-bit builds (the web and 32-bit Windows).
    pub fn effect_cache_budget_bytes(&self) -> usize {
        usize::try_from(effect_cache_budget_bytes_for(self.effect_cache_mb, SMALL_ADDRESS_SPACE)).unwrap_or(usize::MAX)
    }
}

impl Default for Performance {
    /// What a new install starts with, [`DEFAULT_MEMORY_USAGE_MB`] of Memory Usage among it.
    fn default() -> Self {
        Self {
            memory_usage_mb: DEFAULT_MEMORY_USAGE_MB,
            memory_usage_percent: Some(DEFAULT_MEMORY_USAGE_PERCENT),
            history_states: 50,
            cache_levels: 4,
            cache_tile_size: 8192,
            use_gpu: true,
            rendering_mode: None,
            gpu_backend: GpuBackend::Auto,
            gpu_adapter: String::new(),
            low_resolution_previews: true,
            low_latency_drawing: false,
            linux_display_server: LinuxDisplayServer::Auto,
            gpu_memory_mb: 0,
            effect_cache_mb: 768,
            legacy_compositing: false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScratchDisk {
    pub path: String,
    pub enabled: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScratchDisks {
    /// Disks for spilling tiles once the memory budget is reached (in priority order).
    pub disks: Vec<ScratchDisk>,
    /// Largest the scratch file may grow, in MB; 0 = no limit. Reaching it pauses spilling
    /// like a full disk (History's byte limit applies again). At least max(1 GB, 5 % of the
    /// volume) is always left free, whatever this is set to.
    pub size_limit_mb: u32,
}

impl Default for ScratchDisks {
    fn default() -> Self {
        Self { disks: vec![ScratchDisk { path: "(system temp)".into(), enabled: true }], size_limit_mb: 0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Cursors {
    pub painting: PaintingCursor,
    /// Brush Tip Outline.
    pub brush_tip_outline: BrushTipOutlineWeight,
    pub show_crosshair_in_brush_tip: bool,
    pub show_only_crosshair_while_painting: bool,
    pub no_cursor_while_painting: bool,
    pub other: OtherCursor,
    /// Brush preview (HUD) colour.
    pub brush_preview_color: String,
    /// The line from a smoothed stroke's lagging end to the pointer, while it lags.
    pub show_brush_leash_while_smoothing: bool,
    /// That line's colour.
    pub brush_leash_color: String,
}

impl Default for Cursors {
    fn default() -> Self {
        Self {
            painting: PaintingCursor::NormalTip,
            brush_tip_outline: BrushTipOutlineWeight::Bold,
            show_crosshair_in_brush_tip: false,
            show_only_crosshair_while_painting: false,
            no_cursor_while_painting: false,
            other: OtherCursor::Standard,
            brush_preview_color: "#ff0000".into(),
            show_brush_leash_while_smoothing: false,
            brush_leash_color: "#ff4aff".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct TransparencyAndGamut {
    pub grid_size: CheckerSize,
    pub grid_colors: CheckerColors,
    /// Checkerboard colours used when `gridColors` is "custom".
    pub custom_light: String,
    pub custom_dark: String,
    pub gamut_warning_color: String,
    /// Gamut warning opacity, percent.
    pub gamut_warning_opacity: u32,
}

impl Default for TransparencyAndGamut {
    fn default() -> Self {
        Self {
            grid_size: CheckerSize::Medium,
            grid_colors: CheckerColors::Light,
            custom_light: "#ffffff".into(),
            custom_dark: "#cccccc".into(),
            gamut_warning_color: "#808080".into(),
            gamut_warning_opacity: 100,
        }
    }
}

impl TransparencyAndGamut {
    /// Checker square side in screen points (`None`: no checkerboard, transparency shows white).
    pub fn square(&self) -> Option<f32> {
        match self.grid_size {
            CheckerSize::None => None,
            CheckerSize::Small => Some(4.0),
            CheckerSize::Medium => Some(8.0),
            CheckerSize::Large => Some(16.0),
        }
    }
    /// The two checkerboard colours (light, dark) as sRGB bytes.
    pub fn colors(&self) -> [[u8; 3]; 2] {
        match self.grid_colors {
            CheckerColors::Light => [[255, 255, 255], [204, 204, 204]],
            CheckerColors::Medium => [[153, 153, 153], [102, 102, 102]],
            CheckerColors::Dark => [[102, 102, 102], [51, 51, 51]],
            CheckerColors::Red => [[255, 255, 255], [255, 204, 204]],
            CheckerColors::Orange => [[255, 255, 255], [255, 229, 204]],
            CheckerColors::Green => [[255, 255, 255], [204, 255, 204]],
            CheckerColors::Blue => [[255, 255, 255], [204, 229, 255]],
            CheckerColors::Purple => [[255, 255, 255], [229, 204, 255]],
            CheckerColors::Custom => [parse_hex(&self.custom_light).unwrap_or([255; 3]), parse_hex(&self.custom_dark).unwrap_or([204; 3])],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct UnitsAndRulers {
    pub rulers: Unit,
    pub type_units: TypeUnit,
    /// Column Size › Width in points: Image Size and Canvas Size's Columns width unit
    /// (`n` columns are `n × column_width + (n − 1) × gutter`).
    pub column_width: f64,
    /// Column Size › Gutter in points, the space between columns.
    pub gutter: f64,
    pub print_resolution: f64,
    pub screen_resolution: f64,
    pub point_size: PointSize,
    /// View › Rulers as last set: written when the user toggles the rulers and applied at
    /// launch, so new and opened documents show them as Photoshop does. Set from the View
    /// menu (⌘R), not from the Preferences dialog.
    pub show_rulers: bool,
}

impl Default for UnitsAndRulers {
    fn default() -> Self {
        Self {
            rulers: Unit::Pixels,
            type_units: TypeUnit::Points,
            column_width: 180.0,
            gutter: 12.0,
            print_resolution: 300.0,
            screen_resolution: 72.0,
            point_size: PointSize::PostScript,
            show_rulers: false,
        }
    }
}

/// Rounds `v` to `decimals` places (half away from zero) and drops trailing zeros, so a readout
/// never shows more precision than it has: 0.7995 at three places is `0.8`, never `0.799` or
/// `0.800`, and a whole number keeps no `.0` (#2434).
pub fn fmt_decimals(v: f64, decimals: usize) -> String {
    let p = 10f64.powi(decimals as i32);
    let r = (v * p).round() / p;
    // -0.0 would format as "-0".
    let r = if r == 0.0 { 0.0 } else { r };
    let s = format!("{r:.*}", decimals);
    // Only a fractional part may lose zeros: "550" must not become "55".
    if !s.contains('.') {
        return s;
    }
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

impl UnitsAndRulers {
    /// Format a length in document pixels in the ruler unit, e.g. `"2.5 in"`.
    pub fn format(&self, px: f64, dpi: f64, extent: f64) -> String {
        let v = self.rulers.from_px(px, dpi, extent, self.point_size.per_inch());
        fmt_decimals(v, self.rulers.decimals())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct GuidesGridAndSlices {
    pub guide_color: String,
    pub guide_style: LineStyle,
    #[serde(deserialize_with = "artboard_guide_color")]
    pub artboard_guide_color: String,
    pub artboard_guide_style: GuideLineStyle,
    pub show_inactive_artboard_guides: bool,
    #[serde(deserialize_with = "artboard_guide_color")]
    pub inactive_artboard_guide_color: String,
    pub inactive_artboard_guide_style: GuideLineStyle,
    pub smart_guide_color: String,
    pub grid_color: String,
    pub grid_style: LineStyle,
    /// Major gridline spacing in `gridUnit`.
    pub gridline_every: f64,
    pub grid_unit: Unit,
    pub subdivisions: u32,
    pub slice_color: String,
    pub show_slice_numbers: bool,
}

fn artboard_guide_color<'de, D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<String, D::Error> {
    let value = String::deserialize(deserializer)?;
    parse_hex(&value).ok_or_else(|| serde::de::Error::custom("expected an RGB hex colour"))?;
    Ok(value)
}

impl Default for GuidesGridAndSlices {
    fn default() -> Self {
        Self {
            guide_color: "#4affff".into(),
            guide_style: LineStyle::Lines,
            artboard_guide_color: "#4a84ff".into(),
            artboard_guide_style: GuideLineStyle::Lines,
            show_inactive_artboard_guides: false,
            inactive_artboard_guide_color: "#4a84ff".into(),
            inactive_artboard_guide_style: GuideLineStyle::Dashed,
            smart_guide_color: "#ff00ff".into(),
            grid_color: "#8c8c8c".into(),
            grid_style: LineStyle::Lines,
            gridline_every: 1.0,
            grid_unit: Unit::Inches,
            subdivisions: 4,
            slice_color: "#38b5ff".into(),
            show_slice_numbers: true,
        }
    }
}

impl GuidesGridAndSlices {
    /// Major gridline spacing in document pixels.
    pub fn major_px(&self, dpi: f64, extent: f64, ppi: f64) -> f64 {
        self.grid_unit.to_px(self.gridline_every.max(1e-3), dpi, extent, ppi).max(1e-3)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PlugIns {
    /// Load the WebAssembly plug-ins (`*.wasm`) in `additional_plugins_folder` (native only).
    pub use_additional_plugins_folder: bool,
    pub additional_plugins_folder: String,
    pub show_extension_panels: bool,
    pub allow_scripts_to_connect: bool,
    pub generator_enabled: bool,
}

impl Default for PlugIns {
    fn default() -> Self {
        Self {
            use_additional_plugins_folder: false,
            additional_plugins_folder: String::new(),
            show_extension_panels: true,
            allow_scripts_to_connect: false,
            generator_enabled: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct TypePrefs {
    pub smart_quotes: bool,
    pub missing_glyph_protection: bool,
    pub show_font_names_in_english: bool,
    pub use_esc_to_commit: bool,
    pub text_engine: TextEngine,
    pub font_preview: FontPreview,
    pub fill_new_type_layers_with_placeholder: bool,
    pub recent_fonts: u32,
    /// Favourite font families, starred in the font menu (`type.font.favorite`), in the order
    /// they were added.
    pub favorite_fonts: Vec<String>,
    /// Selecting one character of a type layer with the mouse while editing shows a flyout of its glyph alternates
    /// (#17395). Off by default, as in the reference application.
    pub enable_glyph_alternates: bool,
}

impl Default for TypePrefs {
    fn default() -> Self {
        Self {
            smart_quotes: true,
            missing_glyph_protection: true,
            show_font_names_in_english: true,
            use_esc_to_commit: true,
            text_engine: TextEngine::WorldReady,
            font_preview: FontPreview::Medium,
            fill_new_type_layers_with_placeholder: true,
            recent_fonts: 10,
            favorite_fonts: Vec::new(),
            enable_glyph_alternates: false,
        }
    }
}

impl TypePrefs {
    /// Preferences ▸ Type ▸ Missing Glyph Protection: with it on (the default, as in Photoshop),
    /// glyphs the chosen face lacks fall back through the coverage fonts (#1909). The text engine
    /// applies this in `Session::apply_prefs`.
    pub fn missing_glyph_protection(&self) -> bool {
        self.missing_glyph_protection
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct EnhancedControls {
    pub scrubby_slider_acceleration: bool,
    pub touch_gestures: bool,
    pub zoom_with_trackpad_pinch: bool,
    pub rotate_view_with_trackpad: bool,
}

impl Default for EnhancedControls {
    fn default() -> Self {
        Self { scrubby_slider_acceleration: true, touch_gestures: true, zoom_with_trackpad_pinch: true, rotate_view_with_trackpad: false }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RawDefaults {
    /// The workflow preset last chosen or saved, by name; empty is Custom. The window shows it only while the
    /// workflow settings still equal that preset's (#17777).
    #[serde(default)]
    pub workflow_preset: String,
    /// The saved workflow presets, in the order they were made.
    #[serde(default)]
    pub workflow_presets: Vec<RawWorkflowPreset>,
    pub color_space: RawColorSpace,
    pub bit_depth: RawDepth,
    /// The pixels per inch a developed raw opens at: a whole number within [`Self::RESOLUTION`].
    /// A saved value outside it loads as the nearest one, a saved fraction rounded (#17773).
    #[serde(deserialize_with = "raw_resolution")]
    pub resolution: u32,
    pub sharpen_for: RawSharpen,
    pub sharpen_amount: RawSharpenAmount,
    pub open_as_smart_object: bool,
    pub apply_auto_tone: bool,
    /// Opening a raw file interactively shows the Camera Raw dialog first (Open / Cancel), as
    /// Photoshop does; off develops it with the defaults straight away. Automation opens never
    /// show the dialog.
    pub open_in_camera_raw: bool,
    /// The demosaic method raws are developed with; the open-time Camera Raw dialog starts from it.
    pub demosaic: RawDemosaic,
    /// Keep a raw file's develop settings in a sidecar (`IMG_0001.xmp` beside `IMG_0001.CR2`),
    /// as Camera Raw's "Save image settings in: Sidecar .xmp files"; the sidecar is read again
    /// when the file is next opened. Off disables automatic writes.
    pub write_xmp_sidecars: bool,
    /// Ignore adjacent XMP sidecars when opening raws. Kept separate from
    /// `write_xmp_sidecars` so older clients can continue to use that preference: setting it
    /// selects the historical sidecar/read-only behavior and clears this flag.
    pub ignore_xmp_sidecars: bool,
}

impl RawDefaults {
    /// What Resolution takes, as the reference application's field does.
    pub const RESOLUTION: std::ops::RangeInclusive<u32> = 1..=999;

    /// Apply output sharpening if a medium is selected and the raw has no Detail sharpening.
    pub fn apply_output_sharpening(&self, settings: &mut photocraft_algo::camera_raw::CameraRaw) -> bool {
        if settings.sharpen_amount != 0.0 {
            return false;
        }
        let Some((amount, radius)) = self.sharpen_for.preset() else { return false };
        // Vary the strength around the existing Standard preset while keeping the medium's radius.
        let amount = match self.sharpen_amount {
            RawSharpenAmount::Low => amount * 0.5,
            RawSharpenAmount::Standard => amount,
            RawSharpenAmount::High => amount * 1.5,
        };
        settings.sharpen_amount = amount;
        settings.sharpen_radius = radius;
        true
    }
}

/// A saved Raw Defaults › Resolution as the field takes it: the nearest whole number within
/// [`RawDefaults::RESOLUTION`]. `prefs.set` refuses a value this would change before it gets here.
fn raw_resolution<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<u32, D::Error> {
    let saved = f64::deserialize(d)?;
    // No whole number is nearest to a NaN (TOML can hold one): unreadable, so the default stays.
    if saved.is_nan() {
        return Err(serde::de::Error::custom("the resolution is not a number"));
    }
    let (lo, hi) = RawDefaults::RESOLUTION.into_inner();
    Ok(saved.round().clamp(f64::from(lo), f64::from(hi)) as u32)
}

/// A RAW output space. Saved built-in names retain their original spelling. An installed
/// choice carries its profile path and can survive a profile being temporarily unavailable.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum RawColorSpace {
    Srgb,
    AdobeRgb,
    ProPhoto,
    #[default]
    DisplayP3,
    Rec2020,
    Lab,
    Installed(String),
}

impl RawColorSpace {
    pub const NAMES: &'static [&'static str] = &["adobeRgb", "displayP3", "proPhoto", "rec2020", "srgb", "lab"];

    const INSTALLED_PREFIX: &str = "installed:";

    pub fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "srgb" => Self::Srgb,
            "adobeRgb" => Self::AdobeRgb,
            "proPhoto" => Self::ProPhoto,
            "displayP3" => Self::DisplayP3,
            "rec2020" => Self::Rec2020,
            "lab" => Self::Lab,
            path => Self::Installed(path.strip_prefix(Self::INSTALLED_PREFIX).filter(|p| !p.is_empty())?.to_owned()),
        })
    }

    pub fn name(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Srgb => "srgb".into(),
            Self::AdobeRgb => "adobeRgb".into(),
            Self::ProPhoto => "proPhoto".into(),
            Self::DisplayP3 => "displayP3".into(),
            Self::Rec2020 => "rec2020".into(),
            Self::Lab => "lab".into(),
            Self::Installed(path) => format!("{}{path}", Self::INSTALLED_PREFIX).into(),
        }
    }

    /// The profile specifier understood by `edit.convertToProfile`.
    pub fn profile_id(&self) -> &str {
        match self {
            Self::Srgb => "srgb",
            Self::AdobeRgb => "adobe-rgb-compat",
            Self::ProPhoto => "prophoto-compat",
            Self::DisplayP3 => "display-p3",
            Self::Rec2020 => "rec2020",
            Self::Lab => "lab-d50",
            Self::Installed(path) => path,
        }
    }

    /// The same eligible installed RGB destinations as Convert to Profile.
    pub fn installed_rgb() -> Vec<crate::installed_profiles::InstalledProfile> {
        crate::installed_profiles::installed().into_iter().filter(|p| p.color_space == craft_cms::ColorSpace::Rgb && p.is_destination()).collect()
    }
}

impl Serialize for RawColorSpace {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.name())
    }
}

impl<'de> Deserialize<'de> for RawColorSpace {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Self::parse(&name).ok_or_else(|| serde::de::Error::custom("unknown RAW color space"))
    }
}

impl RawSharpen {
    /// Camera Raw's output sharpening for this medium as the Detail panel's (amount, radius):
    /// none, Screen (light, fine), Matte paper (stronger, wider: ink spreads), Glossy paper.
    pub fn preset(self) -> Option<(f32, f32)> {
        match self {
            RawSharpen::None => None,
            RawSharpen::Screen => Some((25.0, 1.0)),
            RawSharpen::Matte => Some((35.0, 1.2)),
            RawSharpen::Glossy => Some((40.0, 1.0)),
        }
    }
}

impl RawDemosaic {
    /// The developer's method.
    pub fn method(self) -> photocraft_io::raw::Demosaic {
        match self {
            RawDemosaic::Ahd => photocraft_io::raw::Demosaic::Ahd,
            RawDemosaic::Mhc => photocraft_io::raw::Demosaic::Mhc,
            RawDemosaic::Bilinear => photocraft_io::raw::Demosaic::Bilinear,
        }
    }
}

impl Default for RawDefaults {
    fn default() -> Self {
        Self {
            color_space: RawColorSpace::default(),
            bit_depth: RawDepth::Sixteen,
            resolution: 300,
            sharpen_for: RawSharpen::None,
            sharpen_amount: RawSharpenAmount::Standard,
            open_as_smart_object: false,
            apply_auto_tone: false,
            open_in_camera_raw: true,
            demosaic: RawDemosaic::Ahd,
            write_xmp_sidecars: true,
            ignore_xmp_sidecars: false,
            workflow_preset: String::new(),
            workflow_presets: Vec::new(),
        }
    }
}

/// A named RAW Defaults workflow preset: the space, depth, resolution, sharpening and Smart Object settings a raw
/// opens with (#17777). A saved preset missing one of them takes that setting's default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct RawWorkflowPreset {
    pub name: String,
    pub color_space: RawColorSpace,
    pub bit_depth: RawDepth,
    #[serde(deserialize_with = "raw_resolution")]
    pub resolution: u32,
    pub sharpen_for: RawSharpen,
    pub sharpen_amount: RawSharpenAmount,
    pub open_as_smart_object: bool,
}

impl Default for RawWorkflowPreset {
    fn default() -> Self {
        let d = RawDefaults::default();
        Self {
            name: String::new(),
            color_space: d.color_space,
            bit_depth: d.bit_depth,
            resolution: d.resolution,
            sharpen_for: d.sharpen_for,
            sharpen_amount: d.sharpen_amount,
            open_as_smart_object: d.open_as_smart_object,
        }
    }
}

/// Before the agents switch, a Control Port other than 0 started the control server by itself.
/// A saved `integrations` section like that keeps its connection: the port now means "on, at this
/// port". Every reader of the saved section applies this (the app, its launch read, and
/// `photocraft-cli mcp`), so they agree.
pub fn migrate_integrations(section: &mut Value) {
    if let Some(integrations) = section.as_object_mut()
        && !integrations.contains_key("connectAgents")
        && integrations.get("controlPort").and_then(Value::as_u64).is_some_and(|p| (1..=65535).contains(&p))
    {
        integrations.insert("connectAgents".into(), json!(true));
    }
}

/// A saved `integrations` section read as the app's preference load reads it: migrated, and
/// leniently (a value of the wrong type keeps its default, the rest still loads). The desktop
/// app's launch read and `photocraft-cli mcp` use it, so a bad value can't reset, say, When
/// PhotoCraft Is Closed for them alone.
pub fn read_integrations_section(mut section: Value) -> Integrations {
    migrate_integrations(&mut section);
    read_section(section)
}

/// Preferences › Agents: the framework's agent settings, saved flat in the `integrations` section
/// (`allowAgentControl`, `controlPort`, `readRoot`, `writeRoot`, `whenAppClosed`), and PhotoCraft's
/// consent from before the ArtCraft Launcher's switch.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Integrations {
    #[serde(flatten)]
    pub agents: AgentSettings,
    /// Without the suite's `AI-MCP` flag, agents may connect: the desktop app serves the control
    /// protocol on loopback for `photocraft-cli mcp` without `--control`, and starts or stops it at
    /// once when this changes (off by default; launch flags still win). Set from a saved Control
    /// Port ([`migrate_integrations`]); not in the dialog. With the flag the ArtCraft Launcher's
    /// switch decides instead.
    pub connect_agents: bool,
}

choice!(
    /// Playback Options › Performance: how fast a person's Play runs an action's steps.
    PlaybackPerformance { Accelerated = "accelerated", StepByStep = "step", Pause = "pause" } default Accelerated
);

/// Actions panel Playback Options. These are saved independently of an action library.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Actions {
    pub create_single_history_state: bool,
    /// Accelerated, Step by Step or Pause For. Agents and headless playback always run at once.
    pub performance: PlaybackPerformance,
    /// Pause For's whole seconds between steps, 1 to 60 (the dialog keeps it while another mode
    /// is chosen, as the reference application does).
    pub pause_seconds: u8,
}

impl Default for Actions {
    fn default() -> Self {
        Self { create_single_history_state: true, performance: PlaybackPerformance::Accelerated, pause_seconds: 1 }
    }
}

impl Actions {
    /// Shortest and longest Pause For, in seconds.
    pub const PAUSE_SECONDS: std::ops::RangeInclusive<u8> = 1..=60;

    /// Pause For's seconds, within [`Self::PAUSE_SECONDS`] also when a hand-edited file holds
    /// another number.
    pub fn pause_seconds(&self) -> u8 {
        self.pause_seconds.clamp(*Self::PAUSE_SECONDS.start(), *Self::PAUSE_SECONDS.end())
    }
}

/// The History panel's History Options… (not part of Edit › Preferences in Photoshop either),
/// in the dialog's order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct HistoryOptions {
    /// Automatically Create First Snapshot: a new or opened document starts with a snapshot of
    /// itself, named after it (the History panel's top row).
    pub automatically_create_first_snapshot: bool,
    /// Automatically Create New Snapshot When Saving: every save of the document (not a copy)
    /// adds a snapshot named with the time of the save.
    pub automatically_create_new_snapshot_when_saving: bool,
    /// Allow Non-Linear History: editing after selecting an earlier state keeps the later
    /// states (the new step is appended at the end), and deleting a state deletes only it.
    pub allow_non_linear_history: bool,
    /// Show New Snapshot Dialog by Default: a plain click on the History panel's camera button
    /// opens New Snapshot (otherwise only ⌥-click does).
    pub show_new_snapshot_dialog_by_default: bool,
    /// Make Layer Visibility Changes Undoable: showing or hiding a layer is a history state.
    pub make_layer_visibility_changes_undoable: bool,
}

impl Default for HistoryOptions {
    fn default() -> Self {
        Self {
            automatically_create_first_snapshot: true,
            automatically_create_new_snapshot_when_saving: false,
            allow_non_linear_history: false,
            show_new_snapshot_dialog_by_default: false,
            make_layer_visibility_changes_undoable: true,
        }
    }
}

/// Edit › Menus: hidden items and item colours, by command id.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct MenuCustomization {
    pub hidden: Vec<String>,
    /// Command id → colour name (red, orange, yellow, green, blue, violet, gray).
    pub colors: BTreeMap<String, String>,
}

impl MenuCustomization {
    /// False for the items Edit › Menus can't hide, as measured in the reference application
    /// (#14335): File › Clear Recent File List, Close, Save, Save As…, Save a Copy… and Exit, and
    /// Edit › Menus… (the way back into this dialog). Edit › Keyboard Shortcuts…, the Preferences
    /// pages and the Help items can be hidden; any item can still be coloured.
    pub fn hideable(id: &str) -> bool {
        !matches!(id, "file.clearRecent" | "file.close" | "file.save" | "file.saveAs" | "file.saveACopy" | "file.exit" | "edit.menus")
    }

    /// Whether the menus leave `id` out. Items that can't be hidden stay shown even when an
    /// older or hand-edited preferences file lists them.
    pub fn is_hidden(&self, id: &str) -> bool {
        Self::hideable(id) && self.hidden.iter().any(|h| h == id)
    }
}

/// Edit › Toolbar: the toolbar's group layout (tool names as in `ui.set {tool}`), the older flat
/// `hidden` list, and the four Show flags that say which of the toolbar's further items it draws
/// (#14622).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolbarCustomization {
    /// Tools taken off the toolbar one by one (the Keyboard Shortcuts dialog's Toolbar tab). The
    /// layout moves each into `extras` as its own group.
    pub hidden: Vec<String>,
    /// The toolbar's slots in order, each a group of tools in flyout order. `None` is the
    /// default layout ([`DEFAULT_TOOLBAR`]).
    pub toolbar: Option<Vec<Vec<String>>>,
    /// Extra Tools: groups that get no slot of their own. Like `toolbar`, `null` is the default
    /// (stored as such, so `prefs.reset` of one path finds its default).
    pub extras: Option<Vec<Vec<String>>>,
    /// Draw the "…" (Edit Toolbar…) slot after the last tool slot, which opens the drawer listing
    /// the tools that get no slot of their own.
    pub show_more: bool,
    /// Draw the foreground/background colour chips in the toolbar's footer.
    pub show_colors: bool,
    /// Draw the Quick Mask button in the toolbar's footer.
    pub show_quick_mask: bool,
    /// Draw the Screen Mode button in the toolbar's footer.
    pub show_screen_mode: bool,
}

impl Default for ToolbarCustomization {
    /// The default layout with every item shown. The Show flags are on here, so a settings file
    /// written before they existed loads all-on and `edit.toolbar {"reset": true}` turns them all
    /// on again (#14622).
    fn default() -> Self {
        Self { hidden: Vec::new(), toolbar: None, extras: None, show_more: true, show_colors: true, show_quick_mask: true, show_screen_mode: true }
    }
}

/// The default toolbar layout: one group per slot, in toolbar order (the same as the toolbar's
/// `TOOL_SECTIONS` read slot by slot).
pub const DEFAULT_TOOLBAR: &[&[&str]] = &[
    &["Move", "Artboard"],
    &["RectMarquee", "EllipseMarquee", "SingleRowMarquee", "SingleColumnMarquee"],
    &["SelectionBrush", "Lasso", "PolygonLasso", "MagneticLasso"],
    &["ObjectSelection", "QuickSelection", "MagicWand"],
    &["Crop", "PerspectiveCrop", "Slice", "SliceSelect"],
    &["Frame"],
    &["Eyedropper", "ColorSampler", "Ruler", "Note", "Count"],
    &["SpotHealing", "Remove", "Healing", "Patch", "ContentAwareMove", "RedEye"],
    &["Brush", "Pencil", "ColorReplacement", "MixerBrush"],
    &["CloneStamp", "PatternStamp"],
    &["HistoryBrush", "ArtHistoryBrush"],
    &["Eraser", "BackgroundEraser", "MagicEraser"],
    &["Gradient", "PaintBucket"],
    &["Blur", "Sharpen", "Smudge"],
    &["AdjustmentBrush"],
    &["Dodge", "Burn", "Sponge"],
    &["Pen", "FreeformPen", "CurvaturePen", "AddAnchorPoint", "DeleteAnchorPoint", "ConvertPoint"],
    &["Type", "VerticalType", "VerticalTypeMask", "HorizontalTypeMask"],
    &["PathSelection", "DirectSelection"],
    &["Rectangle", "EllipseShape", "Triangle", "Polygon", "Star", "Line", "CustomShape"],
    &["Hand", "RotateView"],
    &["Zoom"],
];

/// A toolbar layout with every name resolved: the slots' groups and the Extra Tools groups.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolbarLayout {
    pub toolbar: Vec<Vec<String>>,
    pub extras: Vec<Vec<String>>,
}

impl ToolbarCustomization {
    /// The tool `name` means, as its canonical name (the `tools.select.<tool>` id with a capital
    /// first letter, which is the toolbar's `Tool` name). Matches like `ui.set {tool}`: case,
    /// spaces, `_` and `-` don't count, a marquee may drop "Marquee", and the tool's own name
    /// works with or without "Tool". `None` for a name that isn't a tool.
    pub fn tool_name(name: &str) -> Option<String> {
        let canonical = |key: &str| -> String { key.chars().take(1).flat_map(char::to_uppercase).chain(key.chars().skip(1)).collect() };
        // Stored layouts hold canonical names: find those without allocating (every layout
        // resolves each of its names here).
        if let Some(key) = crate::shell_commands::TOOLS.iter().filter_map(|(id, _, _)| id.strip_prefix("tools.select.")).find(|k| k.eq_ignore_ascii_case(name))
        {
            return Some(canonical(key));
        }
        let squash = |s: &str| s.to_ascii_lowercase().replace([' ', '_', '-'], "");
        let n = squash(name);
        if n.is_empty() {
            return None;
        }
        crate::shell_commands::TOOLS.iter().find_map(|(id, label, _)| {
            let key = id.strip_prefix("tools.select.")?;
            let k = key.to_ascii_lowercase();
            let label = squash(label);
            let hit = n == k || n == k.replace("marquee", "") || n == label || Some(n.as_str()) == label.strip_suffix("tool");
            hit.then(|| canonical(key))
        })
    }

    /// The layout the toolbar shows. Unknown names are skipped and a tool listed twice keeps its
    /// first place (the toolbar before the extras); empty groups are dropped. Each `hidden` tool
    /// leaves its toolbar group for a group of its own in the extras, in toolbar order, and a
    /// tool listed nowhere is added to the extras as its own group.
    pub fn layout(&self) -> ToolbarLayout {
        let hidden: Vec<String> = self.hidden.iter().filter_map(|h| Self::tool_name(h)).collect();
        let stored = match &self.toolbar {
            Some(groups) => groups.clone(),
            None => DEFAULT_TOOLBAR.iter().map(|g| g.iter().map(|t| (*t).to_string()).collect()).collect(),
        };
        // `moved` collects the hidden tools when given; without it they stay in their group.
        fn resolve(groups: &[Vec<String>], seen: &mut Vec<String>, hidden: &[String], mut moved: Option<&mut Vec<Vec<String>>>) -> Vec<Vec<String>> {
            let mut out = Vec::new();
            for group in groups {
                let mut tools = Vec::new();
                for name in group.iter().filter_map(|n| ToolbarCustomization::tool_name(n)) {
                    if seen.contains(&name) {
                        continue;
                    }
                    seen.push(name.clone());
                    match moved.as_deref_mut() {
                        Some(moved) if hidden.contains(&name) => moved.push(vec![name]),
                        _ => tools.push(name),
                    }
                }
                if !tools.is_empty() {
                    out.push(tools);
                }
            }
            out
        }
        let mut seen: Vec<String> = Vec::new();
        let mut moved = Vec::new();
        let toolbar = resolve(&stored, &mut seen, &hidden, Some(&mut moved));
        let mut extras = resolve(self.extras.as_deref().unwrap_or_default(), &mut seen, &hidden, None);
        extras.append(&mut moved);
        for (id, _, _) in crate::shell_commands::TOOLS {
            if let Some(name) = Self::tool_name(id.trim_start_matches("tools.select."))
                && !seen.contains(&name)
            {
                seen.push(name.clone());
                extras.push(vec![name]);
            }
        }
        ToolbarLayout { toolbar, extras }
    }
}

/// Layer Mask Display Options (double-click the layer mask's row in the Channels panel, or Mask
/// Options… on its Layers thumbnail): the colour and opacity of the layer mask rubylith (`\`,
/// ⇧⌥-click the thumbnail), as last confirmed in any document. Each document keeps its own
/// (`DocState::mask_overlay`); a new document, or a file without them, starts with these. Kept
/// across restarts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LayerMaskOverlay {
    /// `#rrggbb`.
    pub color: String,
    /// Percent, 0..=100.
    pub opacity: f32,
}

impl Default for LayerMaskOverlay {
    /// Photoshop's: red at 50 %.
    fn default() -> Self {
        Self { color: "#ff0000".into(), opacity: 50.0 }
    }
}

impl LayerMaskOverlay {
    /// The colour as 0..1 RGB; red if the stored value isn't a colour.
    pub fn rgb(&self) -> [f32; 3] {
        parse_hex(&self.color).unwrap_or([255, 0, 0]).map(|v| f32::from(v) / 255.0)
    }

    /// The opacity as a fraction (0..1); 50 % if the stored value isn't a number.
    pub fn alpha(&self) -> f32 {
        if self.opacity.is_finite() { self.opacity.clamp(0.0, 100.0) / 100.0 } else { 0.5 }
    }

    /// As a document's display options.
    pub fn overlay(&self) -> photocraft_doc::MaskOverlay {
        let [r, g, b] = self.rgb();
        photocraft_doc::MaskOverlay { color: photocraft_doc::Color::rgb(r, g, b), opacity: self.alpha() }
    }

    /// The preference holding a document's display options (whole percent, as the dialog shows them).
    pub fn of(o: photocraft_doc::MaskOverlay) -> Self {
        Self { color: crate::adjust_params::hex(o.color.to_rgb()), opacity: (o.opacity.clamp(0.0, 1.0) * 100.0).round() }
    }
}

/// The remembered swatches (`ToolState::saved_colors`); its default is the default swatches, so a file without them
/// and a reset key both mean black over white.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct ToolColors(pub Value);

#[path = "prefs/tool_colors.rs"]
mod tool_colors;

#[path = "prefs/tool_color_merge.rs"]
mod tool_color_merge;

/// Merge browser swatches by role, retaining independent edits and recent native picks.
pub fn merge_tool_colors(base: &Value, ours: &Value, theirs: &Value) -> Value {
    tool_color_merge::merge(base, ours, theirs)
}

/// Record recency when picks change, without making settings serialization depend on the clock.
#[cfg(not(target_arch = "wasm32"))]
pub fn stamp_tool_color_picks(value: &mut Value, previous: &Value) {
    tool_colors::stamp_picks(value, previous);
}

impl<'de> Deserialize<'de> for ToolColors {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        Value::deserialize(deserializer).map(|value| Self(tool_colors::decode(value)))
    }
}

impl Default for ToolColors {
    fn default() -> Self {
        let pixels = crate::ToolState::PIXEL_COLORS;
        Self(crate::ToolState::saved_colors([pixels, crate::ToolState::MASK_COLORS], &[]))
    }
}

impl std::ops::Deref for ToolColors {
    type Target = Value;
    fn deref(&self) -> &Value {
        &self.0
    }
}

/// All preferences. JSON keys are the `edit.preferences.<section>` ids.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Preferences {
    pub actions: Actions,
    pub general: General,
    pub interface: Interface,
    pub workspace: Workspace,
    pub tools: Tools,
    pub history_log: HistoryLog,
    pub file_handling: FileHandling,
    pub export: Export,
    pub performance: Performance,
    pub scratch_disks: ScratchDisks,
    pub cursors: Cursors,
    pub transparency_and_gamut: TransparencyAndGamut,
    pub units_and_rulers: UnitsAndRulers,
    pub guides_grid_and_slices: GuidesGridAndSlices,
    pub plug_ins: PlugIns,
    #[serde(rename = "type")]
    pub type_: TypePrefs,
    pub enhanced_controls: EnhancedControls,
    pub raw_defaults: RawDefaults,
    pub integrations: Integrations,
    /// History panel › History Options… (`history.options`).
    pub history_options: HistoryOptions,
    /// Edit › Keyboard Shortcuts: command id → shortcut (`Cmd+Shift+N` notation); an empty
    /// string removes the default shortcut.
    pub shortcuts: BTreeMap<String, String>,
    /// Edit › Keyboard Shortcuts: a command's further keys besides its main one (#3665),
    /// command id → keys. A list replaces the command's default alternates
    /// ([`ALTERNATE_SHORTCUTS`]); an empty list removes them. Settings files from before this
    /// map load with nothing stored, so every command keeps its defaults.
    pub alternate_shortcuts: BTreeMap<String, Vec<String>>,
    /// Edit › Keyboard Shortcuts › Set: saved shortcut sets by name (`crate::shortcut_sets`).
    pub shortcut_sets: BTreeMap<String, ShortcutSet>,
    /// The saved set in use ("" for the defaults).
    pub shortcut_set: String,
    /// Edit › Keyboard Shortcuts › Use Legacy Undo Shortcuts (#14319). Read when the
    /// preferences load at launch, where it picks the undo keys of the run
    /// ([`Preferences::legacy_undo_keys`]); a change takes effect at the next start.
    pub use_legacy_undo_shortcuts: bool,
    /// The undo keys this run uses: [`Preferences::use_legacy_undo_shortcuts`] as it was at
    /// launch ([`PrefsStore::launch`]). Not saved, and no later edit changes it.
    #[serde(skip)]
    pub legacy_undo_keys: bool,
    /// Edit › Keyboard Shortcuts › Use Legacy Channel Shortcuts (#14325): in an RGB document
    /// ⌘1…⌘7 target the channels one key lower ([`LEGACY_CHANNEL_SHORTCUTS`]). Takes effect at once.
    pub use_legacy_channel_shortcuts: bool,
    pub menus: MenuCustomization,
    pub toolbar: ToolbarCustomization,
    /// Edit > Customize Save Dialog File Formats, in the user's order in each list.
    pub save_formats: save_formats::SaveFormats,
    /// Edit › Check Spelling: words added to the dictionary ("Add").
    pub user_dictionary: Vec<String>,
    /// Saved layouts by name from before the framework's workspace set: read once, when the
    /// shell moves them into [`workspace_set`](Self::workspace_set), and never written.
    #[serde(default, skip_serializing)]
    pub workspaces: BTreeMap<String, Value>,
    /// Lock Workspace from before the framework's workspace set: read once for the same move, never
    /// written.
    #[serde(default, skip_serializing)]
    pub workspace_locked: bool,
    /// The framework's workspace set (the saved workspaces, the one in use, the lock). JSON owned
    /// by the shell.
    pub workspace_set: Value,
    /// PhotoCraft's own state kept with each saved workspace, by workspace name. JSON owned by the
    /// shell.
    pub workspace_extras: BTreeMap<String, Value>,
    /// The live panel layout (dock group heights, order, collapsed groups, open panels), saved
    /// as the user changes it and restored at launch when Workspace › Remember Workspace
    /// Changes is on. JSON owned by the shell.
    pub panel_layout: Value,
    /// The Color panel's options (what it shows, its ramp, Web colors, which chip it edits),
    /// kept across restarts as Photoshop keeps them. JSON owned by the shell.
    pub color_panel: Value,
    /// The last choices of dialogs that remember them across restarts, by command id (Edit ›
    /// Fill…: `"edit.fill"` → its params). JSON owned by the shell.
    pub dialogs: BTreeMap<String, Value>,
    /// The craft framework's settings sections (craft-host's `SectionStore`), by section key:
    /// the remembered state of framework components. JSON owned by the shell.
    pub sections: BTreeMap<String, Value>,
    /// The Brush Preset picker's remembered view: which card parts show (name, stroke, tip) and
    /// the footer slider's card scale, saved as the user changes them and restored at launch.
    /// JSON owned by the shell.
    pub brush_picker: Value,
    /// The brush the tool was last using (settings and tip references, never the full bitmaps;
    /// shaped by `brush_cmds::remembered_brush`), restored at launch so the tool starts where it
    /// was left. Written only when `ToolState::brush_rev` moves.
    pub last_brush: Value,
    /// The tools' options-bar settings (Move › Auto-Select, marquee Feather, tolerance, …) that
    /// differ from their defaults, saved as the user changes them and restored at launch, as
    /// Photoshop remembers each tool's options between sessions. JSON owned by the shell.
    pub tool_options: Value,
    /// Each painting tool's own brush (the Brush, the Eraser, the retouching tools…; see the
    /// shell's `paint_mouse::sync_tool_brush`), saved as the user changes them and restored at
    /// launch, as Photoshop keeps every tool's brush between sessions (#6212): `{"owner": tool,
    /// "brushes": {tool: brush}}`, where `owner` is the tool whose brush `last_brush` holds and
    /// the brushes are shaped by `brush_cmds::remembered_settings`. JSON owned by the shell.
    pub tool_brushes: Value,
    /// Last selected tool, restored at launch. A tool-name string owned and validated by the
    /// shell; null in older files. Kept separate from tool options so neither overwrites the other.
    pub selected_tool: Value,
    /// Foreground/background swatches for pixels and masks and exact CMYK picks, restored by the shell at launch.
    /// Null in older files, which retain the default black/white pixel colours.
    pub tool_colors: ToolColors,
    /// The tools used last, most recent first, restored at launch so each toolbar slot shows the
    /// tool it was left on and each tool key brings it back, as in Photoshop (#3569). Tool-name
    /// strings owned and validated by the shell; null in older files.
    pub group_tools: Value,
    /// View › Extras, the View › Show items (Pixel Grid, Grid, Guides, …) and the View › Snap To
    /// targets that differ from their defaults, saved as the user toggles them and restored at
    /// launch, as Photoshop keeps them between sessions (#3762). JSON owned by the shell.
    pub view_extras: Value,
    /// View › Show › Artboard Names, remembered across documents and sessions.
    pub artboard_names_hidden: bool,
    /// Recently Used Colors (`"#rrggbb"`, newest first), shown by the shape Fill and Stroke
    /// popovers and kept between sessions as in Photoshop. Owned by the shell.
    pub recent_colors: Vec<String>,
    /// File › Scripts › Script Events Manager: event → script bindings.
    pub script_events: ScriptEvents,
    /// Layer Mask Display Options: the layer mask rubylith's colour and opacity.
    pub layer_mask_overlay: LayerMaskOverlay,
}

impl Preferences {
    /// The preferences as JSON (camelCase keys).
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// Read a value by dotted path (`""` = everything).
    pub fn get(&self, path: &str) -> Option<Value> {
        get_path(&self.to_json(), path).cloned()
    }

    /// Set a value by dotted path, validating it. Unknown paths and wrong types are errors.
    pub fn set(&mut self, path: &str, value: Value) -> std::result::Result<(), String> {
        self.set_inner(path, value, false)
    }

    /// The preferences command validates grid spacing after applying the whole batch.
    fn set_inner(&mut self, path: &str, value: Value, defer_gridline_range: bool) -> std::result::Result<(), String> {
        // `set_path` skips empty segments, so `.alternateShortcuts.x` would reach the typed state
        // below the per-path validators above; refuse such paths instead.
        if path.split('.').any(str::is_empty) {
            return Err(format!("invalid preference path `{path}`"));
        }
        if path == "alternateShortcuts" {
            let obj = value.as_object().ok_or("`alternateShortcuts` maps command ids to lists of shortcuts")?;
            let mut map = BTreeMap::new();
            for (id, v) in obj {
                map.insert(theme_ids::command_id(id), alternate_keys(v).map_err(|e| format!("`alternateShortcuts.{id}`: {e}"))?);
            }
            self.alternate_shortcuts = map;
            return Ok(());
        }
        if let Some(id) = path.strip_prefix("alternateShortcuts.") {
            let id = &theme_ids::command_id(id);
            // null = back to the command's default alternates.
            match value {
                Value::Null => {
                    self.alternate_shortcuts.remove(id);
                }
                v => {
                    let keys = alternate_keys(&v).map_err(|e| format!("`{path}`: {e}"))?;
                    self.alternate_shortcuts.insert(id.to_string(), keys);
                }
            }
            return Ok(());
        }
        let value = match (path.strip_prefix("shortcuts."), &value) {
            // Normalise shortcut spelling so conflicts compare equal.
            (Some(_), Value::String(s)) if !s.is_empty() => Value::String(normalize_shortcut(s).ok_or_else(|| format!("`{s}` is not a valid shortcut"))?),
            (Some(_), Value::Null) => {
                // null = back to the default.
                self.shortcuts.remove(&theme_ids::command_id(&path["shortcuts.".len()..]));
                return Ok(());
            }
            _ => value,
        };
        if path == "interface.theme" {
            return self.interface.set_legacy_theme(&value);
        }
        // The pre-id single-theme preference inside the section object, applied after the rest of it.
        let mut value = value;
        let legacy_theme = if path == "interface" { value.as_object_mut().and_then(|interface| interface.remove("theme")) } else { None }
            .filter(|theme| self.interface.section_theme_changes(theme));
        check_value(path, &value)?;
        let mut root = self.to_json();
        set_path(&mut root, path, value)?;
        let mut next: Preferences = serde_json::from_value(root).map_err(|e| format!("invalid value for `{path}`: {e}"))?;
        if let Some(theme) = legacy_theme {
            next.interface.set_legacy_theme(&theme)?;
        }
        if !defer_gridline_range
            && (matches!(path, validate::GRIDLINE_EVERY | "guidesGridAndSlices")
                || self.guides_grid_and_slices.grid_unit != next.guides_grid_and_slices.grid_unit)
        {
            validate::check_gridline_range(&next.guides_grid_and_slices)?;
        }
        // Checked on the decoded result, so setting the list, `rawDefaults` or the whole store is covered alike.
        if next.raw_defaults.workflow_presets != self.raw_defaults.workflow_presets {
            validate::check_workflow_presets(&next.raw_defaults.workflow_presets)?;
        }
        *self = next;
        Ok(())
    }

    /// Reset one section (or one dotted path), or all preferences while retaining saved workspaces with `None`.
    pub fn reset(&mut self, path: Option<&str>) -> std::result::Result<(), String> {
        let Some(path) = path.filter(|p| !p.is_empty()) else {
            *self = Self {
                workspaces: std::mem::take(&mut self.workspaces),
                workspace_set: std::mem::take(&mut self.workspace_set),
                workspace_extras: std::mem::take(&mut self.workspace_extras),
                ..Self::default()
            };
            return Ok(());
        };
        // These maps have no stored defaults; removing an override restores the fallback.
        match keyed(path) {
            Some(("shortcuts", id)) => {
                self.shortcuts.remove(id);
                return Ok(());
            }
            Some(("alternateShortcuts", id)) => {
                self.alternate_shortcuts.remove(id);
                return Ok(());
            }
            Some(("menus.colors", id)) => {
                self.menus.colors.remove(id);
                return Ok(());
            }
            _ => {}
        }
        let def = Preferences::default().get(path).ok_or_else(|| format!("unknown preference `{path}`"))?;
        if path == "shortcuts" {
            self.shortcuts.clear();
            return Ok(());
        }
        // The favourite fonts are the user's library, not a Type setting: resetting the Type
        // section keeps them (only `type.favoriteFonts` itself, or Reset All, clears them).
        let favorites = (path == "type").then(|| self.type_.favorite_fonts.clone());
        let mut root = self.to_json();
        set_path(&mut root, path, def)?;
        *self = serde_json::from_value(root).map_err(|e| e.to_string())?;
        if matches!(path, validate::GRIDLINE_EVERY | validate::GRID_UNIT) {
            // Resetting just one field can pair its default with a unit or spacing outside that unit's range.
            let grid = &mut self.guides_grid_and_slices;
            let (lo, hi) = gridline_range(grid.grid_unit);
            grid.gridline_every = grid.gridline_every.clamp(lo, hi);
        }
        if let Some(favorites) = favorites {
            self.type_.favorite_fonts = favorites;
        }
        Ok(())
    }

    /// The shortcut in effect for a command: the user's override, else its default.
    pub fn shortcut<'a>(&'a self, id: &str, default: Option<&'a str>) -> Option<&'a str> {
        match self.shortcuts.get(id) {
            Some(s) if s.is_empty() => None,
            Some(s) => Some(s.as_str()),
            None => shortcuts::undo_key(id, default, self.legacy_undo_keys),
        }
    }

    /// A command's further keys in effect (#3665): the user's list, else its defaults
    /// ([`ALTERNATE_SHORTCUTS`]), normalised, without duplicates and without `primary` (the
    /// command's main key in effect, which it already answers).
    pub fn alternates(&self, id: &str, primary: Option<&str>) -> Vec<String> {
        let main = primary.and_then(normalize_shortcut);
        let keys: Vec<String> = match self.alternate_shortcuts.get(id) {
            // A hand-edited settings file can hold more than `alternate_keys` admits.
            Some(list) => list.iter().take(MAX_ALTERNATES).filter_map(|s| normalize_shortcut(s)).collect(),
            None => default_alternates(id).filter_map(normalize_shortcut).collect(),
        };
        let mut out: Vec<String> = Vec::with_capacity(keys.len());
        for k in keys {
            if main.as_ref() != Some(&k) && !out.contains(&k) {
                out.push(k);
            }
        }
        out
    }
}

/// One event → script binding.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScriptBinding {
    pub event: String,
    /// A script file (see [`parse_script`](crate::automate_cmds::parse_script)).
    pub script: Option<String>,
    /// Or inline steps (an action).
    pub steps: Option<Value>,
    /// Display name (the action's name).
    pub name: String,
}

/// Preferences › Script Events Manager.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScriptEvents {
    /// "Enable Events to Run Scripts/Actions".
    pub enabled: bool,
    pub bindings: Vec<ScriptBinding>,
}

/// Removes every null from `v`: object entries holding null and null list items, at any depth.
pub fn strip_nulls(v: &mut Value) {
    match v {
        Value::Object(m) => {
            m.retain(|_, item| !item.is_null());
            m.values_mut().for_each(strip_nulls);
        }
        Value::Array(items) => {
            items.retain(|item| !item.is_null());
            items.iter_mut().for_each(strip_nulls);
        }
        _ => {}
    }
}

impl Session {
    /// The current preferences.
    pub fn prefs(&self) -> &Preferences {
        self.prefs.get()
    }

    /// Revision of the framework preference section `key`: it moves when an edit changes that
    /// section.
    pub fn section_rev(&self, key: &str) -> u64 {
        self.prefs.section_rev(key)
    }

    /// Change preferences and apply the engine-side ones.
    pub fn edit_prefs<R>(&mut self, f: impl FnOnce(&mut Preferences) -> R) -> R {
        let r = self.prefs.edit(f);
        self.apply_prefs();
        r
    }

    /// Push engine-relevant preferences into live state: every document's history limit and
    /// linearity, the transform and layer-effect cache budgets and the text engine's
    /// missing-glyph protection.
    pub fn apply_prefs(&mut self) {
        self.scratch_runtime.get_or_insert_with(crate::scratch::Runtime::default);
        let scratch = crate::scratch::Settings::of(self.prefs());
        crate::scratch::configure(&scratch);
        self.scratch_epoch = photocraft_raster::spill::epoch();
        let n = self.prefs().performance.history_states.max(1) as usize;
        let bytes = self.prefs().performance.history_cap_bytes();
        let budget = self.prefs().performance.effect_cache_budget_bytes();
        let non_linear = self.prefs().history_options.allow_non_linear_history;
        // A document is written only when its limits change: every write moves its `Tracked` revision.
        for st in &mut self.docs {
            let history = &st.history;
            if (history.max_states, history.max_bytes, history.non_linear) != (n, bytes, non_linear) {
                st.history.max_states = n;
                st.history.max_bytes = bytes;
                st.history.non_linear = non_linear;
                st.trim_history();
            }
        }
        photocraft_compose::set_effect_cache_budget(budget);
        // Without waiting for the system font scan: this runs on the UI thread at launch.
        photocraft_text::set_shared_missing_glyph_protection(self.prefs().type_.missing_glyph_protection());
        for applied in &crate::registry::hooks().prefs_applied {
            applied(self);
        }
    }

    /// Re-apply History's byte limit after the scratch disk paused (a write, create or
    /// free-space failure) or resumed since it was last applied: while spilling is paused,
    /// History again bounds the pixel memory it holds, as with no scratch disk. Runs before
    /// every command; a single atomic load when nothing changed.
    pub(crate) fn sync_scratch_state(&mut self) {
        let epoch = photocraft_raster::spill::epoch();
        if self.scratch_epoch == epoch {
            return;
        }
        self.scratch_epoch = epoch;
        let bytes = self.prefs().performance.history_cap_bytes();
        for st in &mut self.docs {
            if st.history.max_bytes != bytes {
                st.history.max_bytes = bytes;
                st.trim_history();
            }
        }
    }
}

#[cfg(test)]
#[path = "prefs/artboard_guides_prefs_tests.rs"]
mod artboard_guides_prefs_tests;

#[cfg(test)]
#[path = "prefs/raw_defaults_resolution_tests.rs"]
mod raw_defaults_resolution_tests;

#[cfg(test)]
#[path = "prefs/raw_defaults_space_default_tests.rs"]
mod raw_defaults_space_default_tests;

#[cfg(test)]
#[path = "prefs/reset_keeps_workspaces_tests.rs"]
mod reset_keeps_workspaces_tests;

#[cfg(test)]
#[path = "prefs/tests.rs"]
mod tests;

#[cfg(test)]
mod color_settings_path_tests {
    use crate::color_cmds::ColorExt;
    use serde_json::json;

    #[test]
    fn a_path_that_only_starts_with_color_settings_is_not_in_that_section() {
        let mut s = crate::session();
        let before = s.color().settings.clone();
        for path in ["colorSettingsworkingRgb", "colorSettings.", "colorSettings..workingRgb"] {
            assert!(s.execute("prefs.set", json!({"path": path, "value": "/dev/zero"})).is_err(), "{path}");
        }
        assert_eq!(s.color().settings, before);
    }
}
