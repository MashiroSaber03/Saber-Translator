use std::collections::BTreeMap;

use craft::color_ui::ui::EyedropperOptions;
use craft::draw::ui::crop::{CropSettings, CropSizeFields};
use craft::draw::ui::{PathOptionsSettings, TransformSettings, VectorMode};
use craft::imaging::ui::select::MagneticSettings;

use craft::ui::contract::PlainData;

use super::tool::Tool;
use super::{Deserialize, Serialize};

/// Object Selection › gear › Object Finder Mode (#12857).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, PlainData)]
pub enum ObjectFinderMode {
    /// Auto Refresh: the finder re-analyses the document after every edit.
    #[default]
    Auto,
    /// Manual Refresh: the finder re-analyses only when Refresh is clicked.
    Manual,
}

/// Remove tool › the options bar's Generative AI mode (#12558). Off, the default and what Reset Tool
/// restores, is today's fill. Auto and On would reach a generative fill through craft-ai-integrations;
/// none is wired yet, so the bar offers them disabled and they fill as Off does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, PlainData)]
pub enum GenerativeMode {
    /// Auto: may use generative AI, depending on the scene.
    Auto,
    /// Generative AI on.
    On,
    /// Generative AI off: the Remove tool's own fill.
    #[default]
    Off,
}

/// Remove tool › Generative AI mode › Generative AI processing (#12558): where a generative fill
/// would run. Greyed while the mode is Off; not measured, so it changes nothing yet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, PlainData)]
pub enum GenerativeProcessing {
    /// Cloud.
    #[default]
    Cloud,
    /// Device.
    Device,
}

/// Remove tool › the Generative AI mode button and its popup (#12558).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, PlainData)]
#[serde(default)]
pub struct RemoveGenerative {
    /// The Mode radios: Auto, Generative AI on, Generative AI off (the default).
    pub mode: GenerativeMode,
    /// The Generative AI processing radios: Cloud or Device.
    pub processing: GenerativeProcessing,
}

/// Object Selection › gear › Overlay Options › the Show Overlay radios (#12860). Only Never is
/// measured (no tint at all); Auto and Always keep today's hover preview.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, PlainData)]
pub enum OverlayShow {
    /// Auto Show Overlay: the tint follows the hover preview as today.
    #[default]
    Auto,
    /// Always Show Overlay: not measured in detail, so it behaves as Auto.
    Always,
    /// Never Show Overlay: no tint.
    Never,
}

/// Quick Selection › the options bar's selection mode (#12925): New, Add or Subtract, with no
/// Intersect for this tool. The first New-mode stroke on an empty image switches the bar to Add;
/// Reset Tool sets New.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, PlainData)]
pub enum QuickSelectionMode {
    /// A stroke outside the selection replaces it; a click inside deselects and a drag inside
    /// moves the outline.
    #[default]
    New,
    /// A stroke adds to the selection.
    Add,
    /// A stroke subtracts from the selection.
    Subtract,
}

impl QuickSelectionMode {
    /// The mode as the options-bar index (0 New, 1 Add, 2 Subtract), in the order the shared
    /// selection operations are numbered.
    pub fn bar(self) -> u8 {
        match self {
            QuickSelectionMode::New => 0,
            QuickSelectionMode::Add => 1,
            QuickSelectionMode::Subtract => 2,
        }
    }
}

/// Selection Brush › gear › Overlay Option › Color (#16849): the colour of the tint the selection
/// shows in while the tool is active. The names, their order and each colour are measured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, PlainData)]
#[serde(rename_all = "lowercase")]
pub enum SelectionOverlayColor {
    Blue,
    Green,
    Chartreuse,
    Yellow,
    Orange,
    Red,
    #[default]
    Magenta,
    Purple,
    Indigo,
    Fuchsia,
    Seafoam,
    White,
    Black,
}

impl SelectionOverlayColor {
    /// Every colour, in the dropdown's order.
    pub const ALL: [Self; 13] = [
        Self::Blue,
        Self::Green,
        Self::Chartreuse,
        Self::Yellow,
        Self::Orange,
        Self::Red,
        Self::Magenta,
        Self::Purple,
        Self::Indigo,
        Self::Fuchsia,
        Self::Seafoam,
        Self::White,
        Self::Black,
    ];

    /// The English name the dropdown shows (the translation key).
    pub fn name(self) -> &'static str {
        match self {
            Self::Blue => "Blue",
            Self::Green => "Green",
            Self::Chartreuse => "Chartreuse",
            Self::Yellow => "Yellow",
            Self::Orange => "Orange",
            Self::Red => "Red",
            Self::Magenta => "Magenta",
            Self::Purple => "Purple",
            Self::Indigo => "Indigo",
            Self::Fuchsia => "Fuchsia",
            Self::Seafoam => "Seafoam",
            Self::White => "White",
            Self::Black => "Black",
        }
    }

    /// The id automation reads and writes: the name in lower case.
    pub fn id(self) -> &'static str {
        match self {
            Self::Blue => "blue",
            Self::Green => "green",
            Self::Chartreuse => "chartreuse",
            Self::Yellow => "yellow",
            Self::Orange => "orange",
            Self::Red => "red",
            Self::Magenta => "magenta",
            Self::Purple => "purple",
            Self::Indigo => "indigo",
            Self::Fuchsia => "fuchsia",
            Self::Seafoam => "seafoam",
            Self::White => "white",
            Self::Black => "black",
        }
    }

    /// The colour the tint blends in (measured).
    pub fn rgb(self) -> [u8; 3] {
        match self {
            Self::Blue => [86, 142, 240],
            Self::Green => [56, 186, 144],
            Self::Chartreuse => [155, 237, 84],
            Self::Yellow => [250, 217, 0],
            Self::Orange => [250, 164, 64],
            Self::Red => [248, 109, 117],
            Self::Magenta => [237, 89, 169],
            Self::Purple => [168, 115, 233],
            Self::Indigo => [129, 129, 246],
            Self::Fuchsia => [228, 102, 239],
            Self::Seafoam => [33, 208, 213],
            Self::White => [244, 244, 244],
            Self::Black => [0, 0, 0],
        }
    }
}

/// Options-bar state for tools (Photoshop keeps these per tool).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, PlainData)]
#[serde(default)]
pub struct ToolOptions {
    pub tolerance: f32,
    pub contiguous: bool,
    pub anti_alias: bool,
    /// Sample All Layers, kept per tool as in Photoshop (#5524). Stored under a new key, so the
    /// single shared `sample_all_layers` of older preferences is ignored on load.
    pub sample_all: SampleAllLayers,
    /// Non-default selection operations by stable tool ID. Missing entries start in New mode.
    #[plain_data(assume = "a map of owned tool names and integers has no interior mutability")]
    pub(crate) selection_modes: BTreeMap<String, u8>,
    /// Object Selection › Object Finder: hovering highlights the object a click selects (#4087).
    pub object_finder: bool,
    /// Object Selection › gear › Object Subtract; stored only, today's subtract behaviour is unchanged (#12857).
    pub object_subtract: bool,
    /// Object Selection › gear › Object Finder Mode: when the finder re-analyses (#12857).
    pub object_finder_mode: ObjectFinderMode,
    /// Object Selection › Hard Edge (#12855): off, the result gets a softer, slightly wider rim.
    pub object_hard_edge: bool,
    /// Object Selection › gear › Overlay Options › Color (#12860): the id of the hover tint's colour
    /// in [`crate::object_finder::OVERLAY_COLORS`], `"magenta"` by default.
    #[serde(default = "default_object_overlay_color")]
    pub object_overlay_color: String,
    /// Overlay Options › Outline, whole px 0..50 (#12860); 0 (the default) asks for no outline.
    pub object_overlay_outline: f32,
    /// Overlay Options › Opacity, whole percents 0..100 (#12860), 32 by default. Settings written
    /// before #12860 load as 32, as the field's default.
    #[serde(default = "thirty_two")]
    pub object_overlay_opacity: f32,
    /// Overlay Options › the three Show Overlay radios (#12860), Auto by default.
    pub object_overlay_show: OverlayShow,
    /// Object Selection › bar › Show all objects (#12860): off by default, and N flips it while held.
    pub object_show_all_objects: bool,
    /// Remove tool: the fill goes to a new layer above the target (Photoshop's Create a new layer).
    pub remove_new_layer: bool,
    /// Remove tool: each stroke is filled when released (Photoshop's default). Off, the strokes
    /// collect as a tint on the canvas and ↩ applies them together (Esc drops them).
    pub remove_after_each_stroke: bool,
    /// Remove tool (#12543): the options bar's Subtract from brushed area is picked instead of Add to
    /// brushed area. Off (the default, and what Reset Tool restores) a waiting stroke adds its
    /// footprint to the pending area; on, or with Alt held during the drag, it takes its footprint out.
    #[serde(default)]
    pub remove_subtract: bool,
    /// Remove tool (#12558): the options bar's Generative AI mode, Off by default. Settings written
    /// before #12558 load as Off.
    pub remove_generative: RemoveGenerative,
    /// Selection Brush (#16848): the options bar's Subtract is chosen instead of Add. It only
    /// counts while the document has a selection, and the bar goes back to Add once the selection
    /// is gone (`retouch_ui::selection_brush_subtracts`). Its Size, Hardness and Opacity are the
    /// tool's own brush, kept per tool like every brush.
    pub selection_brush_subtract: bool,
    /// Selection Brush › gear › Overlay Option › Color (#16849): the tint the selection shows in
    /// while the tool is active, Magenta by default.
    pub selection_brush_overlay: SelectionOverlayColor,
    /// Adjustment Brush: the Adjustment dropdown's entry (`photocraft_engine::adjustment_brush_cmds::ENTRIES`).
    pub adjustment_brush_kind: String,
    /// Adjustment Brush: Subtract (paints black into the mask) instead of Add.
    pub adjustment_brush_subtract: bool,
    /// Adjustment Brush: the Overlay checkbox (its tint over the mask is #12520).
    pub adjustment_brush_overlay: bool,
    /// Adjustment Brush › "Choose an object": the click applies the adjustment to the object the
    /// finder shows under the pointer, and the button turns itself off afterwards (#17619).
    pub adjustment_brush_choose_object: bool,
    /// Adjustment Brush: the active layer the dropdown last followed, so selecting another
    /// adjustment layer sets it once and a pick in the dropdown sticks.
    #[serde(skip)]
    pub adjustment_brush_followed: Option<u64>,
    pub feather: f32,
    /// linear | radial | angle | reflected | diamond
    pub gradient_style: String,
    pub gradient_reverse: bool,
    /// Gradient tool: dither to reduce 8-bit banding (Photoshop default on).
    pub gradient_dither: bool,
    /// Gradient tool mode: false = "Gradient" (live: a Gradient Fill layer, editable on canvas),
    /// true = "Classic gradient" (paints the pixels).
    pub gradient_classic: bool,
    /// Blend mode used by both live and classic gradient drags.
    pub gradient_blend_mode: photocraft_color::BlendMode,
    /// Classic gradient › Mode: Behind, which paints only the pixels' transparency (#12011).
    /// Picking it sets `gradient_blend_mode` to Normal, as the Paint Bucket's Behind does; picking
    /// any other mode leaves it.
    pub gradient_behind: bool,
    pub fill_opacity: f32,
    /// Paint Bucket fill source: false = Foreground colour, true = Pattern (Patterns panel selection).
    pub bucket_fill_pattern: bool,
    /// Paint Bucket › Mode (any layer mode; Clear is `bucket_clear`).
    pub bucket_blend_mode: photocraft_color::BlendMode,
    /// Paint Bucket › Mode: Clear, which erases the filled area (see `brush_clear`).
    pub bucket_clear: bool,
    /// Paint Bucket › Mode: Behind, which fills only the pixels' transparency (#12531). Picking
    /// it sets `bucket_blend_mode` to Normal, as the Brush's Behind does; picking any other mode
    /// leaves it.
    pub bucket_behind: bool,
    /// Type tool: family, style name, size (pt), anti-aliasing and paragraph alignment.
    pub type_font: String,
    pub type_style: String,
    pub type_size: f32,
    pub type_aa: String,
    pub type_align: String,
    /// Character/Paragraph panel defaults beyond the options bar, in `type.setStyle`'s
    /// parameter format. Kept as overrides so saved engine defaults still supply unset fields.
    /// OpenType features and variable-font axes are merged per tag/axis.
    #[serde(default)]
    #[plain_data(assume = "a JSON map of owned values: no interior mutability")]
    pub type_style_defaults: serde_json::Map<String, serde_json::Value>,
    /// Type tool: paragraph direction of new type, "auto" (from the first strong character),
    /// "ltr" or "rtl" (TYPE-218-2).
    pub type_direction: String,
    /// Clone Stamp.
    pub clone_aligned: bool,
    /// Healing Brush keeps Aligned separately; preferences from before this field start with it off.
    #[serde(default)]
    pub healing_aligned: bool,
    /// Pattern Stamp: lock the tile origin in document space across strokes.
    pub pattern_stamp_aligned: bool,
    /// Pattern Stamp: jitter each dab's phase (seeded, replayable).
    pub pattern_stamp_impressionist: bool,
    /// Pattern Stamp scale %, 1..1000 (100 = the tile's native size).
    pub pattern_stamp_scale: f32,
    /// Pattern Stamp rotation in degrees (counter-clockwise).
    pub pattern_stamp_angle: f32,
    /// current | currentAndBelow | all
    pub clone_sample: String,
    /// Healing Brush › Mode: Replace, which copies the source without healing (#12101). Like the
    /// painting tools' Clear flags it is tool-only: the stroke params carry it, not the brush.
    pub healing_replace: bool,
    /// Spot Healing: contentAware | createTexture | proximityMatch
    pub spot_type: String,
    /// Patch: source (repair the selection) | destination (repair where it is dragged).
    pub patch_mode: String,
    /// Normal Patch option; the pixel operation is unchanged until its effect is measured.
    pub patch_transparent: bool,
    /// Normal Patch: Diffusion, a whole number from 1 through 7.
    pub patch_diffusion: f32,
    /// Patch: Content-Aware instead of Normal, with its Structure 1..7 and Color 0..10.
    pub patch_content_aware: bool,
    pub patch_structure: f32,
    pub patch_color: f32,
    /// Content-Aware Move: move | extend, Structure 1..7, Color 0..10.
    pub cam_mode: String,
    pub cam_structure: f32,
    pub cam_color: f32,
    /// Content-Aware Move: Transform On Drop (a transform box on the dropped patch). On by
    /// default (#12185); a saved `false` stays off.
    #[serde(default = "yes")]
    pub cam_transform_on_drop: bool,
    /// Dodge/Burn: shadows | midtones | highlights, exposure %, protect tones.
    pub tone_range: String,
    pub exposure: f32,
    pub protect_tones: bool,
    /// Sponge: desaturate | saturate, vibrance.
    pub sponge_mode: String,
    /// Sponge: Flow %, whole numbers 1..100 (#12976). Settings saved before it load as 50.
    #[serde(default = "fifty")]
    pub sponge_flow: f32,
    pub vibrance: bool,
    /// Blur/Sharpen/Smudge strength %, Sharpen protect detail, Smudge finger painting.
    pub strength: f32,
    pub protect_detail: bool,
    pub finger_painting: bool,
    /// Smudge › Mode (#12959): Normal, Darken, Lighten, Hue, Saturation, Color or Luminosity.
    pub smudge_mode: photocraft_color::BlendMode,
    /// Quick Selection enhance edge.
    pub enhance_edge: bool,
    /// Quick Selection › the options bar's New / Add / Subtract mode (#12925).
    pub quick_selection_mode: QuickSelectionMode,
    /// Pen: a work path or a shape layer.
    pub vector_mode: VectorMode,
    /// Pen, Freeform Pen and Curvature Pen › Path Operations (#1397): how a new path combines with
    /// the path or shape it is drawn into: "newLayer" (Shape mode: a new shape layer; Path mode
    /// draws it as "combine"), "combine", "subtract", "intersect" or "exclude".
    #[serde(default = "default_pen_path_op")]
    pub pen_path_op: String,
    /// Shape tools › Path operations (#13235): how a drag combines with the active shape layer
    /// (Shape mode) or work path (Path mode). Same values as `pen_path_op`; in Path mode "newLayer"
    /// means Exclude Overlapping Shapes.
    #[serde(default = "default_shape_path_op")]
    pub shape_path_op: String,
    /// Shape tools: a shape layer or the work path, as Photoshop's tool mode (#9453). Shape by
    /// default, where the Pen's own mode defaults to Path.
    pub shape_mode: VectorMode,
    /// Shape tools: fill with the foreground colour, stroke width (0 = none), rectangle corner
    /// radius, polygon sides, line weight.
    pub shape_fill: bool,
    pub stroke_width: f32,
    #[serde(default)]
    pub shape_stroke: crate::shape_stroke_ui::StrokeOptions,
    /// Shape tools: the gradient the next shape's fill / stroke takes (the swatches' Gradient
    /// tab) instead of the foreground / background colour; `None` = the colour.
    pub shape_fill_gradient: Option<photocraft_doc::Fill>,
    pub shape_stroke_gradient: Option<photocraft_doc::Fill>,
    pub corner_radius: f32,
    /// The shape tools' and the Pen's (Shape mode) one Align Edges checkbox, as in the reference
    /// application: a drag lands on whole pixels, and the new shape layer gets Align Edges
    /// (`ShapeLayer::use_aligned_rendering`), which fits it to whole pixels at render time. With it off, the Rectangle (#13346),
    /// Triangle (#13370) and Polygon (#13326) drags keep their fractions. On by
    /// default and after Reset Tool; enabled in Shape mode only. Scripted and stored by the
    /// reference's name, `useAlignedRendering` (`align_edges` in older settings and presets).
    #[serde(rename = "useAlignedRendering", alias = "align_edges")]
    pub align_edges: bool,
    pub polygon_sides: u32,
    /// The Star tool's points for the next star (#16867): its own, apart from the Polygon tool's
    /// [`Self::polygon_sides`]. 3 to 20; 5 to start and after Reset Tool.
    pub star_points: u32,
    /// The Polygon tool's corner radius in px for the next polygon (#13302): its own, not the
    /// Rectangle's [`Self::corner_radius`]. 0 draws sharp corners.
    pub polygon_corner_radius: f32,
    /// The Triangle tool's corner radius in px for the next triangle (#13355): its own, not the
    /// Rectangle's [`Self::corner_radius`]. 0 draws sharp corners.
    pub triangle_corner_radius: f32,
    pub line_weight: f32,
    /// Line arrowheads.
    pub arrow_start: bool,
    pub arrow_end: bool,
    pub arrow_width: f32,
    pub arrow_length: f32,
    pub arrow_concavity: f32,
    /// Rectangle tool › gear (#13343): how a drag sizes the rectangle: "unconstrained" (the
    /// default), "square", "fixedSize" or "proportional".
    pub rect_constraint: String,
    /// Rectangle tool › gear › Fixed Size W and H in px; 0 is an empty field, as they start.
    pub rect_fixed_width: f32,
    pub rect_fixed_height: f32,
    /// Rectangle tool › gear › Proportional W : H, 1 : 1 to start.
    pub rect_ratio_width: f32,
    pub rect_ratio_height: f32,
    /// Rectangle tool › gear › From Center: every drag draws from its centre. Off to start.
    pub rect_from_center: bool,
    /// Freeform Pen › Curve Fit: how far (px) the fitted path may stray from the pointer trace.
    #[serde(default = "default_curve_fit")]
    pub curve_fit: f32,
    /// Pen › Auto Add/Delete: a Pen click on a segment of the active path adds an anchor there,
    /// on one of its anchors deletes it (#4144).
    #[serde(default = "yes")]
    pub pen_auto_add_delete: bool,
    /// Pen › gear › Path Options: the rubber band (off by default, as in Photoshop, #12900), the
    /// path colour and the line thickness.
    #[serde(default)]
    pub path_options: PathOptionsSettings,
    /// Marquee options bar: "normal" | "fixedRatio" | "fixedSize", with the ratio or size.
    #[serde(default = "default_marquee_style")]
    pub marquee_style: String,
    #[serde(default = "one")]
    pub marquee_width: f32,
    #[serde(default = "one")]
    pub marquee_height: f32,
    /// The Width and Height Fixed Ratio and Fixed Size each keep while the other Style (or Normal)
    /// is picked: switching back shows them again, with no conversion (#18144).
    #[serde(default = "ratio_start")]
    pub marquee_ratio: [f32; 2],
    #[serde(default = "size_start")]
    pub marquee_size: [f32; 2],
    /// The unit Fixed Size's Width shows (a [`photocraft_engine::prefs::Unit`] name, picked by
    /// right-clicking it); the size itself stays in pixels (#7910).
    #[serde(default = "default_marquee_unit")]
    pub marquee_unit: String,
    /// Height's own unit (#18145); `None` (settings saved when both fields shared one) is Width's.
    /// Read it through [`Self::marquee_height_unit`].
    #[serde(default)]
    pub marquee_height_unit: Option<String>,
    /// Slice tool options bar: the same Styles as the marquee's, with the ratio or the size in px
    /// (#8360).
    #[serde(default = "default_marquee_style")]
    pub slice_style: String,
    #[serde(default = "one")]
    pub slice_width: f32,
    #[serde(default = "one")]
    pub slice_height: f32,
    /// Move tool: Auto-Select (with "layer" or "group" target) and Show Transform Controls.
    /// Auto-Select is on with the "layer" target by default, as Photoshop's Reset Tool leaves it
    /// (measured for #11380; #4056 had asked for "group"); ⌘/Ctrl-click inverts it.
    #[serde(default = "yes")]
    pub move_auto_select: bool,
    #[serde(default = "default_move_target")]
    pub move_target: String,
    #[serde(default)]
    pub move_show_transform: bool,
    /// Path Selection's Select: All Layers (true, today's picking) or Active Layers (#13272). Reset Tool keeps it.
    #[serde(default = "yes")]
    pub path_select_all_layers: bool,
    /// Move tool options bar, gear menu (#11381), all on by default: outline the layer under the
    /// pointer, open the closed groups of a layer picked by a canvas click, and outline the layer
    /// whose Layers panel row is hovered. Preferences > Show Highlight on Rollover still gates
    /// the two outlines.
    #[serde(default = "yes")]
    pub move_show_hover_bounds: bool,
    #[serde(default = "yes")]
    pub move_expand_group_on_click: bool,
    #[serde(default = "yes")]
    pub move_show_layers_hover_bounds: bool,
    /// Free Transform and the Move tool's Transform controls: Show Reference Point (off by
    /// default, as in Photoshop, #11098), relative positioning (#11679), the last interpolation
    /// picked (unset follows General's default), Legacy scaling, the W/H link and unit.
    #[serde(default)]
    pub transform: TransformSettings,
    /// The Crop tool: ratio, W x H x Resolution, Delete Cropped Pixels, Fill, the guide
    /// overlay and the shield (#1919, #2443, #3823).
    #[serde(default)]
    pub crop: CropSettings,
    /// Perspective Crop's own W, H and Resolution fields; the Crop tool's are `crop.size`.
    #[serde(default)]
    pub perspective_crop: CropSizeFields,
    /// Perspective Crop's Show Grid.
    #[serde(default = "yes")]
    pub perspective_crop_grid: bool,
    /// Magic Eraser opacity % (tolerance, anti-alias and contiguous are shared with the Magic Wand
    /// and Paint Bucket).
    pub magic_eraser_opacity: f32,
    /// Background Eraser: sampling (continuous | once | backgroundSwatch), limits (discontiguous |
    /// contiguous | findEdges), tolerance % and Protect Foreground Color.
    pub bg_sampling: String,
    pub bg_limits: String,
    pub bg_tolerance: f32,
    pub bg_protect_fg: bool,
    /// The Background Eraser popup's "Tolerance:" pen control (#11910): `off`, `penPressure` (the
    /// reference's default) or `stylusWheel`.
    pub bg_tolerance_control: String,
    /// Color Replacement: mode (hue | saturation | color | luminosity), sampling (continuous |
    /// once | backgroundSwatch), limits (discontiguous | contiguous | findEdges), tolerance % and
    /// anti-alias, as `paint.colorReplacement` takes them.
    pub cr_mode: String,
    pub cr_sampling: String,
    pub cr_limits: String,
    pub cr_tolerance: f32,
    pub cr_anti_alias: bool,
    /// The Color Replacement popup's "Tolerance:" pen control (#11931): `off` (the reference's
    /// default), `penPressure` or `stylusWheel`.
    pub cr_tolerance_control: String,
    /// Zoom tool › Scrubby Zoom: dragging left/right zooms continuously (else a zoom rectangle).
    #[serde(default = "yes")]
    pub zoom_scrubby: bool,
    /// Zoom tool › Zoom In / Zoom Out: which way a click steps (⌥ turns it around). Reset Tool
    /// leaves it, as in Photoshop.
    #[serde(default = "yes")]
    pub zoom_in: bool,
    /// Zoom tool › Zoom All Windows: a Zoom tool click steps every shown document view one stop,
    /// not only the one clicked (`zoom_all_windows.rs`). Off by default.
    #[serde(default)]
    pub zoom_all_windows: bool,
    /// Hand tool › Scroll All Windows: a Hand drag pans every shown document view, not only the
    /// one dragged in (`scroll_all_windows.rs`). Shift held while dragging does the same.
    #[serde(default)]
    pub hand_scroll_all: bool,
    /// Pencil › Auto Erase: a stroke that starts on the foreground colour paints the background colour.
    #[serde(default)]
    pub pencil_auto_erase: bool,
    /// Brush › Mode: Clear, which erases with the Brush (Photoshop's painting-only mode, #3439).
    /// Not a blend mode, so it is kept beside the brush's `mode` rather than in it.
    #[serde(default)]
    pub brush_clear: bool,
    /// Pencil › Mode: Clear (see `brush_clear`).
    #[serde(default)]
    pub pencil_clear: bool,
    /// Eraser › Mode: `brush` (soft, anti-aliased) or `pencil` (hard, aliased pixels, through
    /// `paint.pencil`), as in Photoshop's options bar (#2662).
    #[serde(default = "default_eraser_mode")]
    pub eraser_mode: String,
    /// Eraser › Erase to History: the Eraser paints the History panel's source state back
    /// instead of erasing, as in Photoshop.
    #[serde(default)]
    pub erase_to_history: bool,
    /// Mixer Brush › Useful mixer brush combinations: the entry last picked, an index into
    /// `craft::draw::ui::MIXER_COMBINATIONS` (0 = Custom, #11946).
    pub mixer_combination: usize,
    /// Magnetic Lasso: detection width, edge contrast, frequency and Stylus Pressure.
    #[serde(default)]
    pub magnetic: MagneticSettings,
    /// Red Eye: pupil search size (1–100) and how far corrected pixels darken (0–100).
    #[serde(default = "fifty")]
    pub red_eye_pupil_size: f32,
    #[serde(default = "fifty")]
    pub red_eye_darken: f32,
    /// Eyedropper: Sample Size, Sample and Show Sampling Ring. The size is shared, as in
    /// Photoshop, with the ⌥-click eyedropper of the painting tools, the dialog eyedroppers and
    /// the Info panel.
    #[serde(default)]
    pub eyedropper: EyedropperOptions,
    /// Magic Wand › Sample Size: 1 = Point Sample, else the side of the averaged square the
    /// click compares against (`select.magicWand`'s `sampleSize`). The wand's own value, not the
    /// Eyedropper's.
    #[serde(default = "one_u32")]
    pub magic_wand_sample_size: u32,
    /// Art History Brush: dab layout, Area (0–100), Tolerance (0–100).
    #[serde(default = "default_art_history_style")]
    pub art_history_style: String,
    #[serde(default = "fifty")]
    pub art_history_area: f32,
    #[serde(default)]
    pub art_history_tolerance: f32,
}

fn default_art_history_style() -> String {
    "tightShort".into()
}

pub(super) fn yes() -> bool {
    true
}

fn one_u32() -> u32 {
    1
}

fn default_move_target() -> String {
    "layer".into()
}

fn default_pen_path_op() -> String {
    "newLayer".into()
}

fn default_shape_path_op() -> String {
    "newLayer".into()
}

fn default_curve_fit() -> f32 {
    2.0
}

fn default_eraser_mode() -> String {
    "brush".into()
}

fn default_marquee_style() -> String {
    "normal".into()
}

fn default_marquee_unit() -> String {
    "pixels".into()
}

fn one() -> f32 {
    1.0
}

/// Fixed Ratio's pair after a tool reset: 1 : 1.
fn ratio_start() -> [f32; 2] {
    [1.0, 1.0]
}

/// Fixed Size's pair after a tool reset: 64 x 64 px.
fn size_start() -> [f32; 2] {
    [64.0, 64.0]
}

fn fifty() -> f32 {
    50.0
}

/// The Overlay Options Color dropdown's measured default (#12860).
fn default_object_overlay_color() -> String {
    "magenta".into()
}

fn thirty_two() -> f32 {
    32.0
}

/// The session brush starts out as the Brush's (the tool the app opens with).
pub(super) fn default_brush_tool() -> Tool {
    Tool::Brush
}

/// Each tool's Sample All Layers (the Paint Bucket calls it All Layers). Photoshop keeps one per
/// tool, all off by default except the Patch tool's Content-Aware Sample All Layers (#5524,
/// #12125): turning it on for the Magic Wand must not leave Blur or Smudge copying the composite
/// onto the active layer. The Mixer Brush keeps its own with the brush (`MixerSettings`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, PlainData)]
#[serde(default)]
pub struct SampleAllLayers {
    pub magic_wand: bool,
    pub quick_selection: bool,
    pub object_selection: bool,
    pub paint_bucket: bool,
    pub magic_eraser: bool,
    pub spot_healing: bool,
    pub patch: bool,
    pub content_aware_move: bool,
    pub remove: bool,
    pub blur: bool,
    pub sharpen: bool,
    pub smudge: bool,
}

impl Default for SampleAllLayers {
    fn default() -> Self {
        Self {
            magic_wand: false,
            quick_selection: false,
            object_selection: false,
            paint_bucket: false,
            magic_eraser: false,
            spot_healing: false,
            patch: true,
            content_aware_move: false,
            remove: false,
            blur: false,
            sharpen: false,
            smudge: false,
        }
    }
}

/// The field of `SampleAllLayers` that `$tool` keeps, borrowed as `$borrow`.
macro_rules! sample_all_slot {
    ($this:ident, $tool:ident, $($borrow:tt)+) => {
        Some(match $tool {
            Tool::MagicWand => $($borrow)+ $this.magic_wand,
            Tool::QuickSelection => $($borrow)+ $this.quick_selection,
            Tool::ObjectSelection => $($borrow)+ $this.object_selection,
            Tool::PaintBucket => $($borrow)+ $this.paint_bucket,
            Tool::MagicEraser => $($borrow)+ $this.magic_eraser,
            Tool::SpotHealing => $($borrow)+ $this.spot_healing,
            Tool::Patch => $($borrow)+ $this.patch,
            Tool::ContentAwareMove => $($borrow)+ $this.content_aware_move,
            Tool::Remove => $($borrow)+ $this.remove,
            Tool::Blur => $($borrow)+ $this.blur,
            Tool::Sharpen => $($borrow)+ $this.sharpen,
            Tool::Smudge => $($borrow)+ $this.smudge,
            _ => return None,
        })
    };
}

impl SampleAllLayers {
    /// `tool`'s setting; false for a tool without the option.
    pub fn get(self, tool: Tool) -> bool {
        self.slot(tool).unwrap_or(false)
    }

    /// `tool`'s setting, or `None` for a tool without the option.
    pub fn slot(&self, tool: Tool) -> Option<bool> {
        sample_all_slot!(self, tool, &).copied()
    }

    /// `tool`'s setting to write, or `None` for a tool without the option.
    pub fn slot_mut(&mut self, tool: Tool) -> Option<&mut bool> {
        sample_all_slot!(self, tool, &mut)
    }
}

impl ToolOptions {
    /// Picks the marquee's Style: the Width and Height of the Style left are kept for it, and a
    /// Fixed Ratio or Fixed Size picked shows the pair it kept (Normal shows 1 and 1) (#18144).
    pub(crate) fn set_marquee_style(&mut self, style: &str) {
        if style == self.marquee_style {
            return;
        }
        let held = [self.marquee_width, self.marquee_height];
        match self.marquee_style.as_str() {
            "fixedRatio" => self.marquee_ratio = held,
            "fixedSize" => self.marquee_size = held,
            _ => {}
        }
        [self.marquee_width, self.marquee_height] = match style {
            "fixedRatio" => self.marquee_ratio,
            "fixedSize" => self.marquee_size,
            _ => [1.0, 1.0],
        };
        self.marquee_style = style.into();
    }

    /// Tools whose options bars offer New, Add, Subtract and Intersect.
    pub(crate) fn has_selection_mode(tool: Tool) -> bool {
        matches!(
            tool,
            Tool::RectMarquee
                | Tool::EllipseMarquee
                | Tool::SingleRowMarquee
                | Tool::SingleColumnMarquee
                | Tool::Lasso
                | Tool::PolygonLasso
                | Tool::MagneticLasso
                | Tool::MagicWand
                | Tool::ObjectSelection
                | Tool::Patch
                | Tool::ContentAwareMove
        )
    }

    /// The tool's options-bar operation (0 New, 1 Add, 2 Subtract, 3 Intersect).
    pub(crate) fn selection_mode(&self, tool: Tool) -> u8 {
        if Self::has_selection_mode(tool) { self.selection_modes.get(tool.id()).copied().unwrap_or_default() } else { 0 }
    }

    pub(crate) fn set_selection_mode(&mut self, tool: Tool, mode: u8) {
        if mode == 0 || !Self::has_selection_mode(tool) {
            self.selection_modes.remove(tool.id());
        } else {
            self.selection_modes.insert(tool.id().into(), mode.min(3));
        }
    }

    /// The unit Fixed Size's Height shows: its own, else (settings from before #18145) Width's.
    pub fn marquee_height_unit(&self) -> &str {
        self.marquee_height_unit.as_deref().unwrap_or(&self.marquee_unit)
    }
}

impl Default for ToolOptions {
    fn default() -> Self {
        Self {
            tolerance: 32.0,
            contiguous: true,
            anti_alias: true,
            sample_all: SampleAllLayers::default(),
            selection_modes: BTreeMap::new(),
            object_finder: true,
            object_subtract: true,
            object_finder_mode: ObjectFinderMode::Auto,
            object_hard_edge: true,
            object_overlay_color: default_object_overlay_color(),
            object_overlay_outline: 0.0,
            object_overlay_opacity: 32.0,
            object_overlay_show: OverlayShow::Auto,
            object_show_all_objects: false,
            remove_new_layer: false,
            remove_after_each_stroke: true,
            remove_subtract: false,
            remove_generative: RemoveGenerative::default(),
            selection_brush_subtract: false,
            selection_brush_overlay: SelectionOverlayColor::Magenta,
            adjustment_brush_kind: photocraft_engine::adjustment_brush_cmds::DEFAULT_KIND.into(),
            adjustment_brush_subtract: false,
            adjustment_brush_overlay: false,
            adjustment_brush_choose_object: false,
            adjustment_brush_followed: None,
            feather: 0.0,
            gradient_style: "linear".into(),
            gradient_reverse: false,
            gradient_dither: true,
            gradient_classic: false,
            gradient_blend_mode: photocraft_color::BlendMode::Normal,
            gradient_behind: false,
            fill_opacity: 100.0,
            bucket_fill_pattern: false,
            bucket_blend_mode: photocraft_color::BlendMode::Normal,
            bucket_clear: false,
            bucket_behind: false,
            type_font: "Inter".into(),
            type_style: "Regular".into(),
            type_size: 50.0,
            type_aa: "sharp".into(),
            type_align: "left".into(),
            type_style_defaults: serde_json::Map::new(),
            type_direction: "auto".into(),
            clone_aligned: true,
            healing_aligned: false,
            pattern_stamp_aligned: true,
            pattern_stamp_impressionist: false,
            pattern_stamp_scale: 100.0,
            pattern_stamp_angle: 0.0,
            clone_sample: "current".into(),
            healing_replace: false,
            spot_type: "contentAware".into(),
            patch_mode: "source".into(),
            patch_transparent: false,
            patch_diffusion: 5.0,
            patch_content_aware: false,
            patch_structure: 4.0,
            patch_color: 0.0,
            cam_mode: "move".into(),
            cam_structure: 4.0,
            cam_color: 0.0,
            cam_transform_on_drop: true,
            tone_range: "midtones".into(),
            exposure: 50.0,
            protect_tones: true,
            sponge_mode: "desaturate".into(),
            sponge_flow: 50.0,
            vibrance: true,
            strength: 50.0,
            protect_detail: true,
            finger_painting: false,
            smudge_mode: photocraft_color::BlendMode::Normal,
            enhance_edge: false,
            quick_selection_mode: QuickSelectionMode::New,
            vector_mode: VectorMode::Path,
            pen_path_op: default_pen_path_op(),
            shape_path_op: default_shape_path_op(),
            shape_mode: VectorMode::Shape,
            shape_fill: true,
            stroke_width: 0.0,
            shape_stroke: Default::default(),
            shape_fill_gradient: None,
            shape_stroke_gradient: None,
            corner_radius: 0.0,
            align_edges: true,
            polygon_sides: 5,
            star_points: 5,
            polygon_corner_radius: 0.0,
            triangle_corner_radius: 0.0,
            line_weight: 1.0,
            arrow_start: false,
            arrow_end: false,
            arrow_width: 5.0,
            arrow_length: 10.0,
            arrow_concavity: 0.0,
            rect_constraint: "unconstrained".into(),
            rect_fixed_width: 0.0,
            rect_fixed_height: 0.0,
            rect_ratio_width: 1.0,
            rect_ratio_height: 1.0,
            rect_from_center: false,
            curve_fit: default_curve_fit(),
            pen_auto_add_delete: true,
            path_options: PathOptionsSettings::default(),
            marquee_style: default_marquee_style(),
            marquee_width: 1.0,
            marquee_height: 1.0,
            marquee_ratio: ratio_start(),
            marquee_size: size_start(),
            marquee_unit: default_marquee_unit(),
            marquee_height_unit: None,
            slice_style: default_marquee_style(),
            slice_width: 1.0,
            slice_height: 1.0,
            move_auto_select: true,
            move_target: default_move_target(),
            move_show_transform: false,
            path_select_all_layers: true,
            move_show_hover_bounds: true,
            move_expand_group_on_click: true,
            move_show_layers_hover_bounds: true,
            transform: TransformSettings::default(),
            crop: CropSettings::default(),
            perspective_crop: CropSizeFields::default(),
            perspective_crop_grid: true,
            magic_eraser_opacity: 100.0,
            bg_sampling: "continuous".into(),
            bg_limits: "contiguous".into(),
            bg_tolerance: 50.0,
            bg_protect_fg: false,
            bg_tolerance_control: "penPressure".into(),
            cr_mode: "color".into(),
            cr_sampling: "continuous".into(),
            cr_limits: "contiguous".into(),
            cr_tolerance: 30.0,
            cr_anti_alias: true,
            cr_tolerance_control: "off".into(),
            zoom_scrubby: true,
            zoom_in: true,
            zoom_all_windows: false,
            hand_scroll_all: false,
            pencil_auto_erase: false,
            brush_clear: false,
            pencil_clear: false,
            eraser_mode: default_eraser_mode(),
            erase_to_history: false,
            mixer_combination: 0,
            magnetic: MagneticSettings::default(),
            red_eye_pupil_size: 50.0,
            red_eye_darken: 50.0,
            eyedropper: EyedropperOptions::default(),
            magic_wand_sample_size: 1,
            art_history_style: default_art_history_style(),
            art_history_area: 50.0,
            art_history_tolerance: 0.0,
        }
    }
}

impl ToolOptions {
    /// Commit Paint Bucket's displayed Normal after a measured Background tool/document close.
    pub(crate) fn set_bucket_normal(&mut self) {
        self.bucket_clear = false;
        self.bucket_behind = false;
        self.bucket_blend_mode = photocraft_color::BlendMode::Normal;
    }
}

#[cfg(test)]
#[path = "../cam_transform_on_drop_default_tests.rs"]
mod cam_transform_on_drop_default_tests;
