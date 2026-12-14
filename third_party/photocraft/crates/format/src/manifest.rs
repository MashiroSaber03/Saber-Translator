//! `manifest.json` schema. This is a *separate* serde model from
//! `photocraft-doc` on purpose: the on-disk schema is versioned and migrated
//! independently of in-memory refactors.
//!
//! Binary payloads never live in JSON. Surfaces reference tiles
//! (`tiles/<blake3>.zst`) and other binary data references blobs
//! (`blobs/<blake3>.zst`), both by the BLAKE3 hash of their uncompressed
//! bytes (little-endian samples for tiles).

use photocraft_color::{BlendMode, Color, ColorMode, PixelFormat, SampleType};
use photocraft_doc::{
    Adjustment, ClippingPath, Effect, Fill, GlobalLight, Guides, LabelColor, LiveShape, Locks, Path, ShapeStroke, SmartFilter, VectorMask, text,
};
use photocraft_geom::{Affine, Interpolation, Size};
use serde::{Deserialize, Serialize};

pub use craft_pcraft_format::{FORMAT_VERSION, Hash, TileRef};

/// The manifest: craft-pcraft-format's envelope (`format_version`, `generator`, the optional
/// `thumbnail` and `composite` previews) around the document [`DocM`]. A save with the full-size
/// composite adds a `full_composite` member after the envelope; [`crate::read_full_composite`]
/// reads it.
pub type Manifest = craft_pcraft_format::Manifest<DocM>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocM {
    pub id: u64,
    pub name: String,
    pub size: Size,
    pub resolution_dpi: f32,
    pub mode: ColorMode,
    pub depth: SampleType,
    pub icc_profile: Option<Hash>,
    /// Bottom-to-top.
    pub layers: Vec<LayerM>,
    pub channels: Vec<ChannelM>,
    pub guides: Guides,
    /// The rulers' zero point in document pixels (absent in older files: the top-left).
    #[serde(default)]
    pub ruler_origin: [f64; 2],
    pub selection: Option<SurfaceM>,
    pub metadata: MetadataM,
    pub global_light: GlobalLight,
    /// Saved paths (Paths panel).
    #[serde(default)]
    pub paths: Vec<NamedPathM>,
    #[serde(default)]
    pub work_path: Option<Path>,
    #[serde(default)]
    pub clipping_path: Option<ClippingPath>,
    /// The temporary Quick Mask channel (saved while Quick Mask mode is on).
    #[serde(default)]
    pub quick_mask: Option<ChannelM>,
    /// Quick Mask was entered with no selection.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub quick_mask_unselected: bool,
    /// Layer Mask Display Options the document holds (absent in older files and in documents that
    /// leave them to the session).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_overlay: Option<photocraft_doc::MaskOverlay>,
    /// Patterns stored with the document.
    #[serde(default)]
    pub patterns: Vec<PatternM>,
    /// Indexed Color palette.
    #[serde(default)]
    pub color_table: Option<photocraft_doc::ColorTable>,
    /// Indexed Color pixel indices, where known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_indices: Option<ColorIndicesM>,
    /// Duotone inks.
    #[serde(default)]
    pub duotone: Option<photocraft_doc::Duotone>,
    /// Window › Layer Comps.
    #[serde(default)]
    pub layer_comps: Vec<LayerCompM>,
    #[serde(default)]
    pub last_applied_comp: Option<u32>,
    #[serde(default)]
    pub last_document_state: Option<LayerCompM>,
    /// Image › Variables and Data Sets.
    #[serde(default)]
    pub variables: photocraft_doc::Variables,
    /// Window › Timeline.
    #[serde(default)]
    pub timeline: Option<photocraft_doc::Timeline>,
    /// The JPEG quality / WebP encoding File › Save reuses.
    #[serde(default, skip_serializing_if = "photocraft_doc::FileEncoding::is_empty")]
    pub file_encoding: photocraft_doc::FileEncoding,
    /// Image › Analysis: measurement scale, count groups, ruler.
    #[serde(default)]
    pub measurement: photocraft_doc::Measurement,
    /// Note tool annotations.
    #[serde(default)]
    pub notes: Vec<photocraft_doc::Note>,
    /// Character and paragraph styles.
    #[serde(default)]
    pub text_styles: photocraft_doc::TextStyles,
    /// Web slices (user and layer-based; layer ids are remapped on load).
    #[serde(default, skip_serializing_if = "photocraft_doc::Slices::is_empty")]
    pub slices: photocraft_doc::Slices,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerCompM {
    pub id: u32,
    pub name: String,
    #[serde(default)]
    pub comment: String,
    pub apply_visibility: bool,
    pub apply_position: bool,
    pub apply_appearance: bool,
    #[serde(default)]
    pub states: Vec<CompStateM>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompStateM {
    /// Layer id (as in `LayerM::id`).
    pub layer: u64,
    #[serde(default)]
    pub visible: Option<bool>,
    #[serde(default)]
    pub position: Option<(i32, i32)>,
    #[serde(default)]
    pub appearance: Option<CompAppearanceM>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompAppearanceM {
    pub blend: BlendMode,
    pub opacity: f32,
    pub fill_opacity: f32,
    pub effects: EffectsM,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatternM {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// The colour mode Edit › Define Pattern took this pattern from
    /// (`photocraft_doc::Pattern::source_mode`); absent in older files, which recorded no source.
    #[serde(default)]
    pub source_mode: Option<ColorMode>,
    /// The colour table of the Indexed document it was defined from
    /// (`photocraft_doc::Pattern::source_table`); absent for other sources and in older files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_table: Option<photocraft_doc::ColorTable>,
    pub surface: SurfaceM,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedPathM {
    pub name: String,
    pub path: Path,
    #[serde(default)]
    pub psd_raw: Option<Hash>,
    /// A painting symmetry path's type and whether it is the active symmetry; absent for a plain path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry: Option<photocraft_doc::PathSymmetry>,
}

/// [`photocraft_doc::ColorIndices`]: the layer (by id) and its pixels' indices. Saved only while
/// they hold for the layer as saved, so the layer's own pixels are the recorded ones on open.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorIndicesM {
    pub layer: u64,
    pub indices: SurfaceM,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceM {
    pub format: PixelFormat,
    /// Default ("untouched") pixel as hex of its little-endian encoded bytes.
    pub default: String,
    /// 256×256 tiles, interleaved little-endian samples.
    pub tiles: Vec<TileRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoDataM {
    pub frames: Vec<SurfaceM>,
    /// Optional for backward compatibility with native documents created before original
    /// frame snapshots were stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_frames: Option<Vec<SurfaceM>>,
    pub source: photocraft_doc::VideoSource,
    pub fps: f32,
    #[serde(default)]
    pub show_altered: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskM {
    pub surface: SurfaceM,
    pub enabled: bool,
    pub linked: bool,
    pub density: f32,
    pub feather: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectsM {
    pub enabled: bool,
    pub items: Vec<Effect>,
    pub psd_raw: Option<Hash>,
    #[serde(default)]
    pub reference: Option<(f64, f64)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FillCacheM {
    pub fill: Fill,
    pub surface: SurfaceM,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerM {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub locks: Locks,
    pub blend: BlendMode,
    pub opacity: f32,
    pub fill_opacity: f32,
    pub clipped: bool,
    pub mask: Option<MaskM>,
    #[serde(default)]
    pub vector_mask: Option<VectorMask>,
    pub effects: EffectsM,
    pub label: LabelColor,
    pub content: ContentM,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<photocraft_doc::Frame>,
    /// (4-char key as hex, blob)
    pub psd_blocks: Vec<(String, Hash)>,
    pub psd_id: Option<u32>,
    pub fill_cache: Option<FillCacheM>,
    /// Link Layers group (`None` = not linked).
    #[serde(default)]
    pub link_group: Option<u64>,
    /// Advanced Blending channels left out (bit per colour channel; 0 = all blend).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub excluded_channels: u32,
    /// Blend If ranges (empty = everything blends).
    #[serde(default, skip_serializing_if = "photocraft_doc::BlendIf::is_default")]
    pub blend_if: photocraft_doc::BlendIf,
    /// Advanced Blending switches (knockout, as-group, transparency shapes, masks hide effects);
    /// omitted at Photoshop's defaults, and missing in older files = the defaults.
    #[serde(default, skip_serializing_if = "photocraft_doc::AdvancedBlending::is_default")]
    pub advanced: photocraft_doc::AdvancedBlending,
    #[serde(default)]
    pub video: Option<VideoDataM>,
    /// The layer's own XMP packet (missing in older files = none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xmp: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContentM {
    Raster {
        surface: SurfaceM,
    },
    Group {
        children: Vec<LayerM>,
        expanded: bool,
        /// Artboard (Layer › New › Artboard).
        #[serde(default)]
        artboard: Option<photocraft_doc::Artboard>,
        /// A Photoshop Frame's stroke, drawn along the group's vector mask.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frame_stroke: Option<ShapeStroke>,
    },
    Adjustment {
        adjustment: Adjustment,
    },
    Fill {
        fill: Fill,
    },
    Text {
        text: String,
        font_family: String,
        size_pt: f32,
        color: Color,
        transform: Affine,
        cache: Option<SurfaceM>,
        psd_raw: Option<Hash>,
        #[serde(default)]
        runs: Vec<text::TextRun>,
        #[serde(default)]
        paragraphs: Vec<text::ParagraphRun>,
        #[serde(default)]
        shape: text::TextShape,
        #[serde(default)]
        overflow_visible: bool,
        #[serde(default)]
        block_align: text::BlockAlign,
        #[serde(default)]
        orientation: text::Orientation,
        #[serde(default)]
        antialias: text::AntiAlias,
        #[serde(default)]
        warp: Option<text::TextWarp>,
    },
    Shape {
        fill: Option<Fill>,
        cache: Option<SurfaceM>,
        psd_raw: Option<Hash>,
        #[serde(default)]
        path: Path,
        #[serde(default)]
        stroke: Option<ShapeStroke>,
        /// Align Edges. Absent in files from before it existed, which keep rendering as they did
        /// (off); written only when on, so files without it stay readable by older versions.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        use_aligned_rendering: bool,
        #[serde(default)]
        live: Option<LiveShape>,
        /// Arrow parameters stored separately for backward compatibility.
        /// Older PhotoCraft versions ignore this optional field.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        arrow_live: Option<LiveShape>,
        /// A live triangle, stored apart from `live` because builds from before the kind cannot
        /// read it there; they ignore this field and open the shape as its saved path.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        triangle_live: Option<LiveShape>,
        /// The path's density as the fill's mask; older files have none (100 %).
        #[serde(default = "full_density")]
        density: f32,
        /// The path's feather in px; older files have none.
        #[serde(default)]
        feather: f32,
    },
    Smart {
        /// Shared source identity; older bundles did not record it.
        #[serde(default)]
        contents_id: Option<u64>,
        source: SmartSourceM,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vector_preview: Option<VectorPreviewM>,
        transform: Affine,
        smart_filters: Vec<SmartFilter>,
        cache: Option<SurfaceM>,
        psd_raw: Option<Hash>,
        #[serde(default = "yes")]
        filters_enabled: bool,
        #[serde(default)]
        filter_mask: Option<MaskM>,
        #[serde(default)]
        warp: Option<photocraft_geom::warp::Warp>,
        #[serde(default)]
        stack_mode: Option<photocraft_doc::StackMode>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        interpolation: Option<Interpolation>,
        /// Distort / Perspective placement (row-major 3×3); absent for affine placements.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        perspective: Option<[f64; 9]>,
    },
}

/// The native source remains separate from this optional display-only SVG blob.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorPreviewM {
    pub source_hash: [u8; 32],
    pub svg: Hash,
}

fn full_density() -> f32 {
    1.0
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SmartSourceM {
    Embedded { file_name: String, blob: Hash },
    Linked { path: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelM {
    pub name: String,
    pub surface: SurfaceM,
    pub spot: Option<(Color, f32)>,
    /// Channel Options overlay colour (older files: Photoshop's red).
    #[serde(default = "default_channel_color")]
    pub color: Color,
    #[serde(default = "default_channel_opacity")]
    pub opacity: f32,
    #[serde(default)]
    pub indicates: photocraft_doc::ColorIndicates,
    /// The plane stores the gray the channel shows (#17641). Files without it stored selection
    /// strength (white = selected) under Selected Areas too; loading inverts those planes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shown_gray: bool,
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn default_channel_color() -> Color {
    photocraft_doc::AlphaChannel::DEFAULT_COLOR
}

fn default_channel_opacity() -> f32 {
    0.5
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MetadataM {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import_conversion: Option<ImportConversionM>,
    pub xmp: Option<String>,
    pub exif: Option<Hash>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub text: Vec<(String, String)>,
    /// (id, name, blob)
    pub psd_resources: Vec<(u16, String, Hash)>,
    /// (signature hex, key hex, blob)
    pub psd_global_blocks: Vec<(String, String, Hash)>,
}

/// Optional historical information. Both record and binary payloads use the normal blob store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportConversionM {
    pub schema_version: u32,
    pub record: Hash,
    pub attachments: Vec<Hash>,
}

#[cfg(test)]
mod channel_tests {
    use super::*;

    #[test]
    fn older_channels_load_with_default_options() {
        let fmt = serde_json::to_value(PixelFormat::GRAY8).unwrap();
        let old = serde_json::json!({
            "name": "Alpha 1",
            "surface": { "format": fmt, "default": "00", "tiles": [] },
            "spot": null
        });
        let c: ChannelM = serde_json::from_value(old).unwrap();
        assert_eq!(c.color, photocraft_doc::AlphaChannel::DEFAULT_COLOR);
        assert_eq!(c.opacity, 0.5);
        assert_eq!(c.indicates, photocraft_doc::ColorIndicates::MaskedAreas);
    }
}

#[cfg(test)]
mod shape_tests {
    use super::*;

    /// Shapes saved before Density and Feather load at 100 % and no feather.
    #[test]
    fn older_shapes_load_at_full_density_without_feather() {
        let old = serde_json::json!({ "kind": "shape", "fill": null, "cache": null, "psd_raw": null });
        let ContentM::Shape { density, feather, .. } = serde_json::from_value(old).unwrap() else { panic!("a shape") };
        assert_eq!((density, feather), (1.0, 0.0));
    }
}
