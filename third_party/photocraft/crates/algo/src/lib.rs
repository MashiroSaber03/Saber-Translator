//! # photocraft-algo
//!
//! CPU image filters (Photoshop's Filter menu): blur, sharpen, noise,
//! pixelate, stylize and distort. Every filter is
//!
//! * **depth-agnostic**: works on normalized `f32` samples read from any
//!   [`Surface`] (8/16-bit integer or 32-bit float) in the surface's own
//!   colour model;
//! * **tile/region aware**: [`FilterParams::halo`] declares how far outside an
//!   output tile the filter reads, so results are identical whatever the
//!   tiling (distortions declare [`Halo::Bounds`] and read the whole
//!   reference area);
//! * **selection aware**: output is mixed with the original by the
//!   selection's coverage.
//!
//! [`apply`] runs a filter over an area, tile by tile (in parallel with
//! rayon on native targets; single-threaded on wasm).
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

pub mod art_history;
mod artistic;
mod artistic_fx;
pub mod average;
mod blur;
mod blur2;
pub mod camera_raw;
pub mod channel_noise;
pub mod color_to_alpha;
pub mod content_aware;
pub mod convolution;
pub mod coverage;
mod cutout;
mod denoise;
pub mod dff;
pub mod direct;
mod distort;
mod distort2;
pub mod erase;
pub mod exif;
pub mod faces;
pub mod features;
mod fxutil;
mod gallery;
pub mod hdr;
pub mod histogram;
mod image;
pub mod inpaint;
pub mod lcp;
pub mod lens;
mod lens_flare;
mod lens_flare_data;
pub mod liquify;
pub mod magnetic;
pub mod matting;
mod noise;
pub mod nonlocal;
mod oil;
mod other;
mod other2;
pub mod paint;
pub mod panorama;
mod par;
pub mod perspective;
mod photo_util;
mod pixelate;
pub mod poisson;
pub mod puppet;
pub mod pyramid;
pub mod quantize;
pub mod rank;
pub mod redeye;
mod relight;
pub mod remove;
mod render;
pub mod render2;
pub mod resample;
pub mod retouch;
pub mod scancrop;
pub mod seam;
pub mod segment;
pub mod selection;
mod selection_blur;
pub mod separable;
mod shape_blur;
mod sharpen;
mod square_dilate;
pub mod stack;
mod stylize;
mod stylize2;
pub mod tone;
pub mod transform;
pub mod trap;
pub mod vanishing;
pub mod vectorscope;
mod video;
pub mod warp;
pub mod wideangle;

pub use artistic::{GALLERY_CATEGORIES, GalleryEffect, GalleryFilter, GalleryParam, GalleryParamKind};
pub use distort::MAX_WAVE_GENERATORS;
pub use image::{Edge, Image};
pub use params_ext::*;

mod params_ext;

use photocraft_color::ColorMode;
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde::{Deserialize, Serialize};

/// How far outside an output tile a filter reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Halo {
    /// A margin of this many pixels.
    Radius(i32),
    /// The whole reference bounds (distortions, radial blur).
    Bounds,
}

/// Radial blur method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum RadialMethod {
    #[default]
    Spin,
    Zoom,
}

/// Sampling quality for radial blur. Higher quality improves large-radius detail at greater cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum RadialQuality {
    /// Up to 64 intervals per pixel for a faster, coarser result.
    Draft,
    /// Up to 256 intervals per pixel; the default.
    #[default]
    Good,
    /// Up to 4096 intervals per pixel.
    Best,
}

/// Noise distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum Distribution {
    #[default]
    Uniform,
    Gaussian,
}

/// How pixels uncovered by a displacement are filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum UndefinedAreas {
    #[default]
    Wrap,
    Repeat,
    Transparent,
}

/// Minimum / Maximum › Preserve: the shape the filter grows or shrinks by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum Preserve {
    /// A square of `2·radius + 1` pixels (keeps corners square).
    #[default]
    Squareness,
    /// A disc of `radius` pixels (rounds corners off evenly).
    Roundness,
}

/// Spherize mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum SpherizeMode {
    #[default]
    Normal,
    HorizontalOnly,
    VerticalOnly,
}

/// Wave shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum WaveType {
    #[default]
    Sine,
    Triangle,
    Square,
}

/// Ripple size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum RippleSize {
    Small,
    #[default]
    Medium,
    Large,
}

/// Polar coordinates direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum PolarMode {
    #[default]
    RectangularToPolar,
    PolarToRectangular,
}

/// A filter and its parameters, in Photoshop's dialog units (pixels,
/// percent, degrees, levels 0–255).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "filter", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum FilterParams {
    /// Mean colour over the selected area, retaining each pixel's alpha.
    Average,
    /// Radius = Gaussian standard deviation in pixels (0.1–1000).
    GaussianBlur {
        radius: f32,
    },
    /// Box of `2·radius + 1` pixels.
    BoxBlur {
        radius: f32,
    },
    MotionBlur {
        angle: f32,
        distance: f32,
    },
    /// Amount 1–100; centre as a fraction of the bounds (0.5, 0.5 = centre).
    RadialBlur {
        amount: f32,
        method: RadialMethod,
        #[serde(default)]
        quality: RadialQuality,
        center_x: f32,
        center_y: f32,
    },
    /// Radius px, threshold in levels.
    SurfaceBlur {
        radius: f32,
        threshold: f32,
    },
    /// Amount %, radius px, threshold levels.
    UnsharpMask {
        amount: f32,
        radius: f32,
        threshold: f32,
    },
    /// Amount %, radius px, noise reduction % (basic: Gaussian unsharp).
    SmartSharpen {
        amount: f32,
        radius: f32,
        reduce_noise: f32,
    },
    HighPass {
        radius: f32,
    },
    /// Amount 0–400 %.
    AddNoise {
        amount: f32,
        distribution: Distribution,
        monochromatic: bool,
        seed: u32,
    },
    Median {
        radius: f32,
    },
    DustAndScratches {
        radius: f32,
        threshold: f32,
    },
    /// Radius px; `preserve` is the dialog's Preserve (older params default to Squareness).
    Minimum {
        radius: f32,
        #[serde(default)]
        preserve: Preserve,
    },
    Maximum {
        radius: f32,
        #[serde(default)]
        preserve: Preserve,
    },
    Offset {
        horizontal: i32,
        vertical: i32,
        undefined: UndefinedAreas,
    },
    Mosaic {
        cell_size: f32,
    },
    /// Angle degrees, height px, amount %.
    Emboss {
        angle: f32,
        height: f32,
        amount: f32,
    },
    FindEdges,
    Solarize,
    Invert,
    Desaturate,
    /// Angle −999…999 degrees.
    Twirl {
        angle: f32,
    },
    /// Amount −100…100 %.
    Pinch {
        amount: f32,
    },
    /// Amount −100…100 %.
    Spherize {
        amount: f32,
        mode: SpherizeMode,
    },
    Wave {
        generators: u32,
        wavelength_min: f32,
        wavelength_max: f32,
        amplitude_min: f32,
        amplitude_max: f32,
        wave_type: WaveType,
        undefined: UndefinedAreas,
        seed: u32,
    },
    /// Amount −999…999 %.
    Ripple {
        amount: f32,
        size: RippleSize,
    },
    PolarCoordinates {
        mode: PolarMode,
    },

    // ---- Pixelate ----
    /// Max dot radius px (4–127); screen angles per channel in degrees.
    ColorHalftone {
        max_radius: f32,
        angles: [f32; 4],
    },
    /// Cell size px (3–300).
    Crystallize {
        cell_size: f32,
        seed: u32,
    },
    Facet,
    Fragment,
    Mezzotint {
        kind: MezzotintType,
        seed: u32,
    },
    /// Cell size px (3–300); `background` is straight sRGB RGBA.
    Pointillize {
        cell_size: f32,
        seed: u32,
        background: [f32; 4],
    },

    // ---- Stylize ----
    Diffuse {
        mode: DiffuseMode,
        seed: u32,
    },
    /// Size px (2–255), depth (1–255).
    Extrude {
        kind: ExtrudeType,
        size: f32,
        depth: f32,
        level_based: bool,
        solid_front: bool,
        mask_incomplete: bool,
        seed: u32,
    },
    /// Photoshop's Oil Paint units: stylization 0.1–10, cleanliness 0–10, scale 0.1–10,
    /// bristle detail 0–10, lighting angle degrees, shine 0–10.
    OilPaint {
        stylization: f32,
        cleanliness: f32,
        scale: f32,
        bristle_detail: f32,
        lighting: bool,
        angle: f32,
        shine: f32,
    },
    /// Tiles along the shorter side (1–99), max offset % (1–99).
    Tiles {
        count: u32,
        max_offset: f32,
        fill: TileFill,
        foreground: [f32; 4],
        background: [f32; 4],
        seed: u32,
    },
    /// Level 0–255; `upper` traces the side above the level.
    TraceContour {
        level: f32,
        upper: bool,
    },
    Wind {
        method: WindMethod,
        from_right: bool,
        seed: u32,
    },

    // ---- Distort ----
    /// Scales in % (−999…999; 100 % = 128 px at full map contrast). The map is
    /// supplied by the caller (another document, layer or file).
    Displace {
        horizontal: f32,
        vertical: f32,
        stretch: bool,
        undefined: UndefinedAreas,
        #[serde(skip)]
        map: Option<std::sync::Arc<Image>>,
    },
    /// Curve points `[t, offset]`: t 0–1 top→bottom, offset −1…1 of half the width.
    Shear {
        points: Vec<[f32; 2]>,
        undefined: UndefinedAreas,
    },
    /// Amount −100…100, ridges 0–20.
    ZigZag {
        amount: f32,
        ridges: f32,
        style: ZigZagStyle,
    },

    // ---- Render ----
    /// Clouds (or Difference Clouds, which subtracts them from the pixels) between two straight
    /// sRGB RGBA colours; the cloud size follows the bounds.
    Clouds {
        seed: u32,
        difference: bool,
        foreground: [f32; 4],
        background: [f32; 4],
    },
    /// Variance 1–64, strength 1–64; colours straight sRGB RGBA.
    Fibers {
        variance: f32,
        strength: f32,
        seed: u32,
        foreground: [f32; 4],
        background: [f32; 4],
    },
    /// Brightness 10–300 %, centre as a fraction of the bounds.
    LensFlare {
        brightness: f32,
        center_x: f32,
        center_y: f32,
        lens: LensType,
    },
    /// Gloss/metallic/exposure/ambience −100…100; bump height 0–100.
    LightingEffects {
        lights: Vec<Light>,
        gloss: f32,
        metallic: f32,
        exposure: f32,
        ambience: f32,
        texture: TextureChannel,
        height: f32,
        white_is_high: bool,
    },
    /// Photographic relight: angle −180…180°, elevation 0…90°, intensity/ambient 0…100,
    /// warmth −100…100, softness 1…100. Intensity 0 is an identity copy.
    Relight {
        angle: f32,
        elevation: f32,
        intensity: f32,
        ambient: f32,
        warmth: f32,
        softness: f32,
    },

    // ---- Noise ----
    /// Strength 0–10, the rest 0–100 %.
    ReduceNoise {
        strength: f32,
        preserve_details: f32,
        reduce_color_noise: f32,
        sharpen_details: f32,
        remove_jpeg_artifact: bool,
    },

    // ---- Blur ----
    /// Radius 0.1–100 px, threshold 0.1–100 levels.
    SmartBlur {
        radius: f32,
        threshold: f32,
        quality: BlurQuality,
        mode: SmartBlurMode,
    },
    /// Iris radius 0–100 px, `blades` 3–8, curvature 0–100, rotation degrees;
    /// focal distance 0–255; specular brightness 0–100 / threshold 0–255; noise 0–100.
    LensBlur {
        radius: f32,
        blades: u32,
        curvature: f32,
        rotation: f32,
        depth: DepthSource,
        focal_distance: f32,
        invert_depth: bool,
        brightness: f32,
        threshold: f32,
        noise: f32,
        distribution: Distribution,
        monochromatic: bool,
        seed: u32,
        /// Depth for [`DepthSource::LayerMask`] and [`DepthSource::Channel`] (channel 0, document
        /// coordinates), supplied by the caller.
        #[serde(skip)]
        depth_map: Option<std::sync::Arc<Image>>,
    },
    /// Radius 5–1000 px.
    ShapeBlur {
        radius: f32,
        shape: BlurShape,
    },
    /// A custom shape's coverage kernel, resolved by the caller before rendering.
    CustomShapeBlur {
        radius: f32,
        #[serde(skip)]
        kernel: Option<std::sync::Arc<Image>>,
    },

    // ---- Blur Gallery ----
    /// Centre fractions, angle degrees, focus/transition as fractions of the bounds' shorter side.
    TiltShift {
        blur: f32,
        center_x: f32,
        center_y: f32,
        angle: f32,
        focus: f32,
        transition: f32,
    },
    IrisBlur {
        pins: Vec<IrisPin>,
    },
    FieldBlur {
        pins: Vec<FieldPin>,
    },
    SpinBlur {
        pins: Vec<SpinPin>,
    },
    PathBlur {
        paths: Vec<BlurPath>,
    },

    // ---- Other ----
    /// 5×5 kernel (row-major, centre = index 12), divided by `scale`, plus `offset` levels.
    Custom {
        kernel: Vec<f32>,
        scale: f32,
        offset: f32,
    },
    HsbHsl {
        input: HsbModel,
        output: HsbModel,
    },
    /// Removes `color` (straight sRGB RGBA, alpha ignored) by unmixing it from every pixel into
    /// transparency (see [`color_to_alpha`]). Thresholds 0–1: opacities at or below
    /// `transparency_threshold` become 0, at or above `opacity_threshold` 1, linear in between.
    ColorToAlpha {
        color: [f32; 4],
        transparency_threshold: f32,
        opacity_threshold: f32,
    },

    /// Whole-owner native HDR local adaptation; existing document adjustment remains separate.
    HdrToning(tone::HdrToning),
    /// Independent native color/coverage order statistics.
    Percentile(rank::Params),
    /// Native channel-wise additive or signal-relative deterministic noise.
    ChannelNoise(channel_noise::Params),
    Convolution(convolution::Params),
    /// Coverage onto model-native neutral axes, producing opaque native pixels.
    AlphaToColor,
    /// Bounded native256-sample alpha transfer, piecewise-linear between samples.
    AlphaCurve {
        values: Vec<f32>,
    },
    /// Replace native coverage while preserving every native color channel, including HDR.
    SetAlpha {
        value: f32,
    },
    /// Clamp existing native alpha; colors remain unchanged.
    ClampAlpha {
        low: f32,
        high: f32,
    },
    /// Native strict > threshold on alpha; colors remain unchanged.
    ThresholdAlpha {
        value: f32,
    },
    /// Boundary-connected grayscale hole filling on each native channel or alpha only.
    FillHoles {
        connectivity: u8,
        alpha_only: bool,
    },

    // ---- Video ----
    /// Removes the even (or odd) lines and rebuilds them by interpolation (or duplication).
    DeInterlace {
        eliminate_even: bool,
        interpolate: bool,
    },
    NtscColors,
    /// Filter Gallery: a stack of gallery effects applied in order.
    FilterGallery {
        effects: Vec<GalleryEffect>,
    },
}

impl FilterParams {
    /// Pixels read outside an output tile.
    pub fn halo(&self) -> Halo {
        let g = |sigma: f32| Halo::Radius(((sigma.max(0.0) * 3.0).ceil() as i32).saturating_add(1));
        match self {
            // Small Gaussian radii use the calibrated seven-tap kernel as well: its reach is
            // three pixels even when ceil(3 * radius) + 1 would be smaller.
            FilterParams::GaussianBlur { radius } | FilterParams::HighPass { radius } if (0.05..1.0).contains(radius) => Halo::Radius(3),
            FilterParams::GaussianBlur { radius } | FilterParams::HighPass { radius } => g(*radius),
            FilterParams::UnsharpMask { radius, .. } => Halo::Radius(sharpen::exact::halo(*radius)),
            FilterParams::SmartSharpen { radius, .. } => g(*radius),
            FilterParams::BoxBlur { radius }
            | FilterParams::SurfaceBlur { radius, .. }
            | FilterParams::Median { radius }
            | FilterParams::DustAndScratches { radius, .. }
            | FilterParams::Minimum { radius, .. }
            | FilterParams::Maximum { radius, .. } => Halo::Radius((radius.max(0.0).ceil() as i32).saturating_add(1)),
            FilterParams::MotionBlur { distance, .. } => Halo::Radius(((distance.abs() / 2.0).ceil() as i32).saturating_add(2)),
            FilterParams::Mosaic { cell_size } => Halo::Radius((cell_size.max(1.0).ceil() as i32).saturating_add(1)),
            FilterParams::Emboss { height, .. } => Halo::Radius((height.abs().ceil() as i32).saturating_add(2)),
            FilterParams::FindEdges => Halo::Radius(1),
            FilterParams::AddNoise { .. } | FilterParams::Solarize | FilterParams::Invert | FilterParams::Desaturate => Halo::Radius(0),
            FilterParams::Average
            | FilterParams::RadialBlur { .. }
            | FilterParams::Offset { .. }
            | FilterParams::Twirl { .. }
            | FilterParams::Pinch { .. }
            | FilterParams::Spherize { .. }
            | FilterParams::Wave { .. }
            | FilterParams::Ripple { .. }
            | FilterParams::PolarCoordinates { .. }
            | FilterParams::SetAlpha { .. }
            | FilterParams::AlphaCurve { .. }
            | FilterParams::AlphaToColor
            | FilterParams::ClampAlpha { .. }
            | FilterParams::ThresholdAlpha { .. }
            | FilterParams::FillHoles { .. }
            | FilterParams::HdrToning(_)
            | FilterParams::Percentile(_) => Halo::Bounds,
            FilterParams::ChannelNoise(_) => Halo::Bounds,
            FilterParams::Convolution(_) => Halo::Bounds,
            other => halo_ext(other),
        }
    }

    /// [`Self::halo`] using the document/selection bounds so filters whose reach
    /// depends on size (Relight's shading blur) request the neighbourhood they actually read.
    pub fn halo_for(&self, bounds: Rect) -> Halo {
        match self {
            FilterParams::Relight { intensity, softness, .. } if *intensity != 0.0 => Halo::Radius(relight::halo_radius(*softness, bounds)),
            _ => self.halo(),
        }
    }

    /// Whether the filter explicitly changes alpha coverage: it needs a layer
    /// that can hold transparency, so callers turn the Background into a normal layer first and
    /// refuse a layer whose transparency is locked instead of putting the old alpha back.
    pub fn makes_transparency(&self) -> bool {
        if let Self::ChannelNoise(params) = self {
            return params.amounts.last().is_some_and(|amount| *amount > 0.);
        }
        if let Self::Convolution(params) = self {
            return params.channels.last().copied().unwrap_or(false);
        }
        if let Self::Percentile(params) = self {
            return params.channels.as_ref().is_none_or(|channels| channels.last().copied().unwrap_or(false));
        }
        matches!(
            self,
            FilterParams::ColorToAlpha { .. }
                | FilterParams::SetAlpha { .. }
                | FilterParams::AlphaCurve { .. }
                | FilterParams::AlphaToColor
                | FilterParams::ClampAlpha { .. }
                | FilterParams::ThresholdAlpha { .. }
                | FilterParams::FillHoles { .. }
        )
    }

    /// Whether the filter moves pixels around the reference bounds (its
    /// output area is the bounds, not the layer's content grown by the halo).
    pub fn is_global(&self) -> bool {
        self.halo() == Halo::Bounds
    }

    /// Whether the filter renders new pixels without reading the layer's own (Fibers): it fills
    /// the reference bounds even where the layer is transparent, as Photoshop's does on an
    /// empty layer, while still reading no neighbourhood.
    pub fn renders_from_nothing(&self) -> bool {
        matches!(self, FilterParams::Fibers { .. } | FilterParams::Clouds { difference: false, .. })
    }

    /// Whether the filter places and sizes its pattern by the canvas even with a selection
    /// (Clouds, Fibers), or limits its working area to the canvas (Average). The output
    /// area is still clipped to the selection; Average also weights its mean by that coverage.
    pub fn sizes_by_canvas(&self) -> bool {
        matches!(
            self,
            FilterParams::Clouds { .. }
                | FilterParams::Fibers { .. }
                | FilterParams::SetAlpha { .. }
                | FilterParams::AlphaCurve { .. }
                | FilterParams::AlphaToColor
                | FilterParams::ClampAlpha { .. }
                | FilterParams::ThresholdAlpha { .. }
                | FilterParams::FillHoles { .. }
                | FilterParams::HdrToning(_)
                | FilterParams::Percentile(_)
                | FilterParams::ChannelNoise(_)
                | FilterParams::Convolution(_)
                | FilterParams::Average
        )
    }

    /// Human-readable name.
    pub fn label(&self) -> &'static str {
        match self {
            FilterParams::Average => "Average",
            FilterParams::GaussianBlur { .. } => "Gaussian Blur",
            FilterParams::BoxBlur { .. } => "Box Blur",
            FilterParams::MotionBlur { .. } => "Motion Blur",
            FilterParams::RadialBlur { .. } => "Radial Blur",
            FilterParams::SurfaceBlur { .. } => "Surface Blur",
            FilterParams::UnsharpMask { .. } => "Unsharp Mask",
            FilterParams::SmartSharpen { .. } => "Smart Sharpen",
            FilterParams::HighPass { .. } => "High Pass",
            FilterParams::AddNoise { .. } => "Add Noise",
            FilterParams::Median { .. } => "Median",
            FilterParams::DustAndScratches { .. } => "Dust & Scratches",
            FilterParams::Minimum { .. } => "Minimum",
            FilterParams::Maximum { .. } => "Maximum",
            FilterParams::Offset { .. } => "Offset",
            FilterParams::Mosaic { .. } => "Mosaic",
            FilterParams::Emboss { .. } => "Emboss",
            FilterParams::FindEdges => "Find Edges",
            FilterParams::Solarize => "Solarize",
            FilterParams::Invert => "Invert",
            FilterParams::Desaturate => "Desaturate",
            FilterParams::Twirl { .. } => "Twirl",
            FilterParams::Pinch { .. } => "Pinch",
            FilterParams::Spherize { .. } => "Spherize",
            FilterParams::Wave { .. } => "Wave",
            FilterParams::Ripple { .. } => "Ripple",
            FilterParams::PolarCoordinates { .. } => "Polar Coordinates",
            FilterParams::ColorHalftone { .. } => "Color Halftone",
            FilterParams::Crystallize { .. } => "Crystallize",
            FilterParams::Facet => "Facet",
            FilterParams::Fragment => "Fragment",
            FilterParams::Mezzotint { .. } => "Mezzotint",
            FilterParams::Pointillize { .. } => "Pointillize",
            FilterParams::Diffuse { .. } => "Diffuse",
            FilterParams::Extrude { .. } => "Extrude",
            FilterParams::OilPaint { .. } => "Oil Paint",
            FilterParams::Tiles { .. } => "Tiles",
            FilterParams::TraceContour { .. } => "Trace Contour",
            FilterParams::Wind { .. } => "Wind",
            FilterParams::Displace { .. } => "Displace",
            FilterParams::Shear { .. } => "Shear",
            FilterParams::ZigZag { .. } => "ZigZag",
            FilterParams::Clouds { difference: false, .. } => "Clouds",
            FilterParams::Clouds { difference: true, .. } => "Difference Clouds",
            FilterParams::Fibers { .. } => "Fibers",
            FilterParams::LensFlare { .. } => "Lens Flare",
            FilterParams::LightingEffects { .. } => "Lighting Effects",
            FilterParams::Relight { .. } => "Relight",
            FilterParams::ReduceNoise { .. } => "Reduce Noise",
            FilterParams::SmartBlur { .. } => "Smart Blur",
            FilterParams::LensBlur { .. } => "Lens Blur",
            FilterParams::ShapeBlur { .. } | FilterParams::CustomShapeBlur { .. } => "Shape Blur",
            FilterParams::TiltShift { .. } => "Tilt-Shift",
            FilterParams::IrisBlur { .. } => "Iris Blur",
            FilterParams::FieldBlur { .. } => "Field Blur",
            FilterParams::SpinBlur { .. } => "Spin Blur",
            FilterParams::PathBlur { .. } => "Path Blur",
            FilterParams::Custom { .. } => "Custom",
            FilterParams::HsbHsl { .. } => "HSB/HSL",
            FilterParams::ColorToAlpha { .. } => "Color to Alpha",
            FilterParams::HdrToning(_) => "HDR Toning",
            FilterParams::Percentile(_) => "Percentile",
            FilterParams::ChannelNoise(_) => "Channel Noise",
            FilterParams::Convolution(_) => "Convolution",
            FilterParams::AlphaToColor => "Alpha to Color",
            FilterParams::AlphaCurve { .. } => "Alpha Curve",
            FilterParams::SetAlpha { .. } => "Set Alpha",
            FilterParams::ClampAlpha { .. } => "Clamp Alpha",
            FilterParams::ThresholdAlpha { .. } => "Threshold Alpha",
            FilterParams::FillHoles { .. } => "Fill Holes",
            FilterParams::DeInterlace { .. } => "De-Interlace",
            FilterParams::NtscColors => "NTSC Colors",
            FilterParams::FilterGallery { effects } => match effects.as_slice() {
                [one] => one.filter.name(),
                _ => "Filter Gallery",
            },
        }
    }
}

/// Halos of the second filter batch.
fn halo_ext(p: &FilterParams) -> Halo {
    let r = |v: f32| Halo::Radius((v.max(0.0).ceil() as i32).saturating_add(1));
    match p {
        FilterParams::ColorHalftone { max_radius, .. } => r(max_radius * 3.0),
        FilterParams::Crystallize { cell_size, .. } => r(cell_size.max(1.0) * 3.0),
        FilterParams::Pointillize { cell_size, .. } => r(cell_size.max(1.0) * 2.0),
        FilterParams::Facet => r(3.0),
        FilterParams::Fragment => r(4.0),
        FilterParams::Mezzotint { .. } | FilterParams::HsbHsl { .. } | FilterParams::ColorToAlpha { .. } | FilterParams::NtscColors => Halo::Radius(0),
        FilterParams::Diffuse { .. } => r(1.0),
        FilterParams::Extrude { size, depth, .. } => r(stylize2::extrude_reach(*depth) + size.clamp(2.0, 255.0) * 3.0 + 1.0),
        FilterParams::OilPaint { stylization, scale, .. } => r(oil::reach(*stylization, *scale)),
        FilterParams::Tiles { .. } => Halo::Bounds,
        FilterParams::TraceContour { .. } => r(1.0),
        FilterParams::Wind { method, .. } => r(stylize2::wind_reach(*method)),
        FilterParams::Displace { .. } | FilterParams::Shear { .. } | FilterParams::ZigZag { .. } | FilterParams::SpinBlur { .. } => Halo::Bounds,
        // Generators and per-pixel renders only need the bounds geometry (always in the context).
        FilterParams::Fibers { .. } | FilterParams::LensFlare { .. } | FilterParams::Clouds { .. } => Halo::Radius(0),
        FilterParams::LightingEffects { .. } => r(1.0),
        FilterParams::Relight { intensity, .. } if *intensity == 0.0 => Halo::Radius(0),
        FilterParams::Relight { .. } => Halo::Radius(relight::halo_radius_max()),
        FilterParams::ReduceNoise { .. } => r(denoise::reach()),
        // The kernels clamp the radius to 100 px: size the source window by what they use.
        FilterParams::SmartBlur { radius, .. } => r(radius.min(100.0)),
        FilterParams::LensBlur { radius, .. } => r(radius.min(100.0)),
        FilterParams::ShapeBlur { radius, .. } | FilterParams::CustomShapeBlur { radius, .. } => r(shape_blur::radius(*radius)),
        FilterParams::TiltShift { blur, .. } => r(gallery::reach(*blur)),
        FilterParams::IrisBlur { pins } => r(gallery::reach(pins.iter().map(|p| p.blur).fold(0.0, f32::max))),
        FilterParams::FieldBlur { pins } => r(gallery::reach(pins.iter().map(|p| p.blur).fold(0.0, f32::max))),
        FilterParams::PathBlur { paths } => r(paths.iter().map(|p| p.speed.abs()).fold(0.0, f32::max) / 2.0 + 1.0),
        FilterParams::Custom { .. } => r(2.0),
        FilterParams::DeInterlace { .. } => r(1.0),
        FilterParams::FilterGallery { effects } if artistic_fx::is_global(effects) => Halo::Bounds,
        FilterParams::FilterGallery { effects } => Halo::Radius(artistic_fx::reach(effects)),
        _ => Halo::Radius(0),
    }
}

/// Number of workers the current native filter pool can use (one on WebAssembly).
/// Callers admitting temporary filter work can bound live tile buffers with the same pool.
pub fn filter_worker_count() -> usize {
    par::threads()
}

/// Target byte allowance for retained native tile results in one filter group.
/// A group also holds at least one tile per worker; callers must account for that minimum.
pub const FILTER_RESULT_BUDGET: usize = RESULT_BUDGET;

/// Context a filter runs in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ctx {
    /// Reference area: distortions are centred on it and sample within it
    /// (Photoshop uses the selection bounds, else the canvas).
    pub bounds: Rect,
    /// Colour model of the samples (the last channel is alpha if `alpha`).
    pub mode: ColorMode,
    /// Whether the last channel is alpha.
    pub alpha: bool,
}

/// Runs the filter kernel for `out` from `src` (which covers `out` grown by
/// the halo, or the bounds for global filters). Returns interleaved samples.
pub fn kernel(params: &FilterParams, src: &Image, out: Rect, ctx: &Ctx) -> Vec<f32> {
    match params {
        FilterParams::Average => average::kernel(src, out, ctx),
        FilterParams::GaussianBlur { radius } => blur::gaussian(src, out, ctx, *radius),
        FilterParams::BoxBlur { radius } => blur::boxed(src, out, ctx, *radius),
        FilterParams::MotionBlur { angle, distance } => blur::motion(src, out, ctx, *angle, *distance),
        FilterParams::RadialBlur { amount, method, quality, center_x, center_y } => {
            blur::radial(src, out, ctx, *amount, *method, *quality, (*center_x, *center_y))
        }
        FilterParams::SurfaceBlur { radius, threshold } => blur::surface(src, out, ctx, *radius, *threshold),
        FilterParams::UnsharpMask { amount, radius, threshold } => sharpen::unsharp(src, out, ctx, *amount, *radius, *threshold),
        FilterParams::SmartSharpen { amount, radius, reduce_noise } => sharpen::smart(src, out, ctx, *amount, *radius, *reduce_noise),
        FilterParams::HighPass { radius } => sharpen::high_pass(src, out, ctx, *radius),
        FilterParams::AddNoise { amount, distribution, monochromatic, seed } => noise::add(src, out, ctx, *amount, *distribution, *monochromatic, *seed),
        FilterParams::Median { radius } => noise::median(src, out, *radius, None),
        FilterParams::DustAndScratches { radius, threshold } => noise::median(src, out, *radius, Some(*threshold)),
        FilterParams::Minimum { radius, preserve } => min_max_ink(src, out, ctx, *radius, false, *preserve),
        FilterParams::Maximum { radius, preserve } => min_max_ink(src, out, ctx, *radius, true, *preserve),
        FilterParams::Offset { horizontal, vertical, undefined } => other::offset(src, out, ctx, *horizontal, *vertical, *undefined),
        FilterParams::Mosaic { cell_size } => stylize::mosaic(src, out, ctx, *cell_size),
        FilterParams::Emboss { angle, height, amount } => stylize::emboss(src, out, ctx, *angle, *height, *amount),
        FilterParams::FindEdges => stylize::find_edges(src, out, ctx),
        FilterParams::Solarize => stylize::solarize(src, out, ctx),
        FilterParams::Invert => stylize::per_pixel(src, out, ctx, |v| 1.0 - v),
        FilterParams::Desaturate => stylize::desaturate(src, out, ctx),
        FilterParams::Twirl { angle } => distort::twirl(src, out, ctx, *angle),
        FilterParams::Pinch { amount } => distort::pinch(src, out, ctx, *amount),
        FilterParams::Spherize { amount, mode } => distort::spherize(src, out, ctx, *amount, *mode),
        FilterParams::Wave { generators, wavelength_min, wavelength_max, amplitude_min, amplitude_max, wave_type, undefined, seed } => distort::wave(
            src,
            out,
            ctx,
            distort::WaveSpec {
                generators: *generators,
                wavelength: (*wavelength_min, *wavelength_max),
                amplitude: (*amplitude_min, *amplitude_max),
                wave_type: *wave_type,
                undefined: *undefined,
                seed: *seed,
            },
        ),
        FilterParams::Ripple { amount, size } => distort::ripple(src, out, ctx, *amount, *size),
        FilterParams::PolarCoordinates { mode } => distort::polar(src, out, ctx, *mode),
        FilterParams::ColorHalftone { max_radius, angles } => pixelate::color_halftone(src, out, ctx, *max_radius, *angles),
        FilterParams::Crystallize { cell_size, seed } => pixelate::crystallize(src, out, ctx, *cell_size, *seed),
        FilterParams::Facet => pixelate::facet(src, out, ctx),
        FilterParams::Fragment => pixelate::fragment(src, out, ctx),
        FilterParams::Mezzotint { kind, seed } => pixelate::mezzotint(src, out, ctx, *kind, *seed),
        FilterParams::Pointillize { cell_size, seed, background } => pixelate::pointillize(src, out, ctx, *cell_size, *seed, *background),
        FilterParams::Diffuse { mode, seed } => stylize2::diffuse(src, out, ctx, *mode, *seed),
        FilterParams::Extrude { kind, size, depth, level_based, solid_front, mask_incomplete, seed } => stylize2::extrude(
            src,
            out,
            ctx,
            &stylize2::ExtrudeSpec {
                kind: *kind,
                size: *size,
                depth: *depth,
                level_based: *level_based,
                solid_front: *solid_front,
                mask_incomplete: *mask_incomplete,
                seed: *seed,
            },
        ),
        FilterParams::OilPaint { stylization, cleanliness, scale, bristle_detail, lighting, angle, shine } => oil::oil_paint(
            src,
            out,
            ctx,
            &oil::OilSpec {
                stylization: *stylization,
                cleanliness: *cleanliness,
                scale: *scale,
                bristle_detail: *bristle_detail,
                lighting: *lighting,
                angle: *angle,
                shine: *shine,
            },
        ),
        FilterParams::Tiles { count, max_offset, fill, foreground, background, seed } => {
            stylize2::tiles(src, out, ctx, *count, *max_offset, *fill, (*foreground, *background), *seed)
        }
        FilterParams::TraceContour { level, upper } => stylize2::trace_contour(src, out, ctx, *level, *upper),
        FilterParams::Wind { method, from_right, seed } => stylize2::wind(src, out, ctx, *method, *from_right, *seed),
        FilterParams::Displace { horizontal, vertical, stretch, undefined, map } => {
            distort2::displace(src, out, ctx, (*horizontal, *vertical), *stretch, *undefined, map.as_deref())
        }
        FilterParams::Shear { points, undefined } => distort2::shear(src, out, ctx, points, *undefined),
        FilterParams::ZigZag { amount, ridges, style } => distort2::zigzag(src, out, ctx, *amount, *ridges, *style),
        FilterParams::Clouds { seed, difference, foreground, background } => render::clouds(src, out, ctx, *seed, *difference, (*foreground, *background)),
        FilterParams::Fibers { variance, strength, seed, foreground, background } => {
            render::fibers(src, out, ctx, *variance, *strength, *seed, (*foreground, *background))
        }
        FilterParams::LensFlare { brightness, center_x, center_y, lens } => lens_flare::lens_flare(src, out, ctx, *brightness, (*center_x, *center_y), *lens),
        FilterParams::LightingEffects { lights, gloss, metallic, exposure, ambience, texture, height, white_is_high } => render::lighting(
            src,
            out,
            ctx,
            &render::LightingSpec {
                lights,
                gloss: *gloss,
                metallic: *metallic,
                exposure: *exposure,
                ambience: *ambience,
                texture: *texture,
                height: *height,
                white_is_high: *white_is_high,
            },
        ),
        FilterParams::Relight { angle, elevation, intensity, ambient, warmth, softness } => relight::relight(
            src,
            out,
            ctx,
            relight::Params { angle: *angle, elevation: *elevation, intensity: *intensity, ambient: *ambient, warmth: *warmth, softness: *softness },
        ),
        FilterParams::ReduceNoise { strength, preserve_details, reduce_color_noise, sharpen_details, remove_jpeg_artifact } => denoise::reduce_noise(
            src,
            out,
            ctx,
            &denoise::DenoiseSpec {
                strength: *strength,
                preserve: *preserve_details,
                color: *reduce_color_noise,
                sharpen: *sharpen_details,
                jpeg: *remove_jpeg_artifact,
            },
        ),
        FilterParams::SmartBlur { radius, threshold, quality, mode } => blur2::smart_blur(src, out, ctx, *radius, *threshold, *quality, *mode),
        FilterParams::LensBlur {
            radius,
            blades,
            curvature,
            rotation,
            depth,
            focal_distance,
            invert_depth,
            brightness,
            threshold,
            noise,
            distribution,
            monochromatic,
            seed,
            depth_map,
        } => blur2::lens_blur(
            src,
            out,
            ctx,
            &blur2::LensSpec {
                radius: *radius,
                blades: *blades,
                curvature: *curvature,
                rotation: *rotation,
                depth: *depth,
                focal: *focal_distance,
                invert: *invert_depth,
                brightness: *brightness,
                threshold: *threshold,
                noise: *noise,
                distribution: *distribution,
                mono: *monochromatic,
                seed: *seed,
                depth_map: depth_map.as_deref(),
            },
        ),
        FilterParams::ShapeBlur { radius, shape } => blur2::shape_blur(src, out, ctx, *radius, *shape),
        FilterParams::CustomShapeBlur { radius, kernel } => kernel
            .as_ref()
            .and_then(|mask| shape_blur::Prepared::custom(*radius, mask, &photocraft_raster::Interrupt::NONE))
            .map_or_else(Vec::new, |prepared| prepared.run(src, out, ctx)),
        FilterParams::TiltShift { blur, center_x, center_y, angle, focus, transition } => {
            gallery::tilt_shift(src, out, ctx, *blur, (*center_x, *center_y), *angle, *focus, *transition)
        }
        FilterParams::IrisBlur { pins } => gallery::iris(src, out, ctx, pins),
        FilterParams::FieldBlur { pins } => gallery::field(src, out, ctx, pins),
        FilterParams::SpinBlur { pins } => gallery::spin(src, out, ctx, pins),
        FilterParams::PathBlur { paths } => gallery::path(src, out, ctx, paths),
        FilterParams::Custom { kernel, scale, offset } => other2::custom(src, out, ctx, kernel, *scale, *offset),
        FilterParams::HsbHsl { input, output } => other2::hsb_hsl(src, out, ctx, *input, *output),
        FilterParams::HdrToning(options) => tone::checked_hdr::run_image(src, out, ctx, options),
        FilterParams::Percentile(options) => rank::run_image(src, out, ctx, options),
        FilterParams::ChannelNoise(options) => channel_noise::run_image(src, out, ctx, options),
        FilterParams::Convolution(options) => convolution::run_image(src, out, ctx, options),
        FilterParams::AlphaToColor => coverage::run_image(src, out, ctx, coverage::Operation::AlphaToColor),
        FilterParams::AlphaCurve { values } => coverage::run_image(src, out, ctx, coverage::Operation::AlphaCurve(values)),
        FilterParams::SetAlpha { value } => coverage::run_image(src, out, ctx, coverage::Operation::SetAlpha(*value)),
        FilterParams::ClampAlpha { low, high } => coverage::run_image(src, out, ctx, coverage::Operation::ClampAlpha { low: *low, high: *high }),
        FilterParams::ThresholdAlpha { value } => coverage::run_image(src, out, ctx, coverage::Operation::ThresholdAlpha(*value)),
        FilterParams::FillHoles { connectivity, alpha_only } => {
            coverage::run_image(src, out, ctx, coverage::Operation::FillHoles { connectivity: *connectivity, alpha_only: *alpha_only })
        }
        FilterParams::ColorToAlpha { color, transparency_threshold, opacity_threshold } => {
            color_to_alpha::color_to_alpha(src, out, ctx, *color, *transparency_threshold, *opacity_threshold)
        }
        FilterParams::DeInterlace { eliminate_even, interpolate } => video::deinterlace(src, out, ctx, *eliminate_even, *interpolate),
        FilterParams::NtscColors => video::ntsc(src, out, ctx),
        FilterParams::FilterGallery { effects } => artistic_fx::run(effects, src, out, ctx),
    }
}

/// Minimum / Maximum in the document's polarity. CMYK samples are ink, so there Maximum spreads
/// paper white and Minimum spreads ink (as Photoshop does): the colour channels run inverted,
/// alpha keeps its usual polarity.
fn min_max_ink(src: &Image, out: Rect, ctx: &Ctx, radius: f32, max: bool, preserve: Preserve) -> Vec<f32> {
    if !fxutil::subtractive(ctx) {
        return other::min_max_preserve(src, out, radius, max, preserve);
    }
    let n = src.ch.max(1);
    let cc = if ctx.alpha { n - 1 } else { n };
    let flip = |data: &mut [f32]| data.chunks_exact_mut(n).for_each(|px| px.iter_mut().take(cc).for_each(|v| *v = 1.0 - *v));
    let mut inv = src.clone();
    flip(&mut inv.data);
    let mut res = other::min_max_preserve(&inv, out, radius, max, preserve);
    flip(&mut res);
    res
}

/// Output tile size used by [`apply`].
pub const TILE: i32 = 256;

/// The area a filter writes for a layer whose pixels cover `content`:
/// global filters and renders that ignore the layer's pixels (Fibers) write the reference
/// bounds; others the content grown by the halo (blurs spread into transparent areas).
/// Clipped to the selection's bounds when there is one.
pub fn output_area(params: &FilterParams, content: Rect, bounds: Rect, selection_bounds: Option<Rect>) -> Rect {
    let mut area = match params.halo_for(bounds) {
        Halo::Bounds => bounds,
        Halo::Radius(_) if params.renders_from_nothing() => bounds,
        Halo::Radius(r) => {
            if content.is_empty() {
                Rect::EMPTY
            } else {
                content.inflate(r)
            }
        }
    };
    if let Some(sb) = selection_bounds {
        area = area.intersect(&sb);
    }
    area
}

/// Applies a filter to `area` of `surface`, mixing with the original by the
/// selection coverage (channel 0 of `selection`). Returns the new surface.
pub fn apply(surface: &Surface, params: &FilterParams, area: Rect, bounds: Rect, selection: Option<&Surface>) -> Surface {
    apply_tiled(surface, params, area, bounds, selection, auto_tile(params, bounds), None)
}

/// [`apply`] for a layer in a document: neighbourhood filters repeat the edge pixels of `extent`
/// (the canvas plus any off-canvas pixels the layer has) instead of reading transparency beyond
/// it, and the output is clipped to `extent`, as Photoshop does at the canvas edge.
pub fn apply_in(surface: &Surface, params: &FilterParams, area: Rect, bounds: Rect, selection: Option<&Surface>, extent: Rect) -> Surface {
    apply_tiled(surface, params, area.intersect(&extent), bounds, selection, auto_tile(params, bounds), Some(extent))
}

/// [`apply_in`] that can be cancelled (checked before each tile) and reports progress per tile
/// group. `None` when cancelled, or when a checked filter rejects geometry/allocation;
/// the input surface is never modified.
pub fn apply_in_with(
    surface: &Surface,
    params: &FilterParams,
    area: Rect,
    bounds: Rect,
    selection: Option<&Surface>,
    extent: Rect,
    ctl: &photocraft_raster::Interrupt,
) -> Option<Surface> {
    try_apply_in_with(surface, params, area, bounds, selection, extent, ctl).ok()
}

/// A checked native kernel's original failure, or failure of a legacy tiled kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ApplyError {
    Cancelled,
    Native(coverage::Error),
    Hdr(tone::checked_hdr::Error),
    WorkingData,
}

impl std::fmt::Display for ApplyError {
    /// Preserve the checked kernel's diagnostic instead of guessing why it produced no output.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("filter cancelled"),
            Self::Native(error) => error.fmt(f),
            Self::Hdr(error) => error.fmt(f),
            Self::WorkingData => f.write_str("the filter could not prepare its working data (not enough memory, or an unusable kernel)"),
        }
    }
}
impl std::error::Error for ApplyError {}

impl ApplyError {
    /// Classify cancellation independently of the selected native kernel's error type.
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled | Self::Native(coverage::Error::Cancelled) | Self::Hdr(tone::checked_hdr::Error::Cancelled))
    }
}

/// [`apply_in_with`] with specific checked-kernel diagnostics; compatibility APIs retain their optional result.
pub fn try_apply_in_with(
    surface: &Surface,
    params: &FilterParams,
    area: Rect,
    bounds: Rect,
    selection: Option<&Surface>,
    extent: Rect,
    ctl: &photocraft_raster::Interrupt,
) -> Result<Surface, ApplyError> {
    if ctl.cancelled() {
        return Err(ApplyError::Cancelled);
    }
    let area = area.intersect(&extent);
    if let Some(result) = checked_native_filter(surface, params, area, bounds, selection, Some(extent), ctl) {
        return result;
    }
    apply_tiled_with(surface, params, area, bounds, selection, auto_tile(params, bounds), Some(extent), ctl)
        .ok_or_else(|| if ctl.cancelled() { ApplyError::Cancelled } else { ApplyError::WorkingData })
}

/// Keep native error dispatch shared by diagnostic and legacy optional entry points.
fn checked_native_filter(
    surface: &Surface,
    params: &FilterParams,
    area: Rect,
    bounds: Rect,
    selection: Option<&Surface>,
    extent: Option<Rect>,
    ctl: &photocraft_raster::Interrupt,
) -> Option<Result<Surface, ApplyError>> {
    let domain = extent.unwrap_or(bounds);
    Some(match params {
        FilterParams::HdrToning(options) => tone::checked_hdr::apply_with(surface, options, area, domain, selection, ctl).map_err(ApplyError::Hdr),
        FilterParams::Percentile(options) => rank::apply_with(surface, options, area, domain, selection, ctl).map_err(ApplyError::Native),
        FilterParams::ChannelNoise(options) => channel_noise::apply_with(surface, options, area, domain, selection, ctl).map_err(ApplyError::Native),
        FilterParams::Convolution(options) => convolution::apply_with(surface, options, area, domain, selection, ctl).map_err(ApplyError::Native),
        FilterParams::Average => {
            // Without an owner extent, Average's whole-operation domain is the requested area.
            average::apply_preserving_alpha_with(surface, area, extent.unwrap_or(area), selection, ctl).map_err(ApplyError::Native)
        }
        _ => coverage::apply_with(surface, coverage_operation(params)?, area, domain, selection, ctl).map_err(ApplyError::Native),
    })
}

/// Results do not depend on the tiling, so wide-halo filters use bigger tiles to keep the
/// re-read margin (and its cost) below ~2× the tile area. The radius is input-derived, so the
/// halo arithmetic is done in `i64` and the result capped: an `i32::MAX` radius must not
/// overflow in debug builds, and must not produce a tile bigger than the hard cap.
fn auto_tile(params: &FilterParams, bounds: Rect) -> i32 {
    match params.halo_for(bounds) {
        // The radius is input-derived: widen to i64 before the arithmetic and cap the
        // conversion, so an i32::MAX radius cannot overflow (debug panic) and cannot make a
        // tile bigger than the hard cap below (131_072 = 2048 * 64, one tile row).
        Halo::Radius(r) => {
            let halo = ((2 * i64::from(r) + 63) / 64 * 64).min(131_072);
            TILE.max(halo as i32).min(2048)
        }
        Halo::Bounds => TILE,
    }
}

/// Conservative transient allocation estimate for filter admission. Output tiles remain in
/// the paged store; whole-image kernels must admit their float input before reading it.
pub fn working_bytes(params: &FilterParams, area: Rect, bounds: Rect, channels: usize) -> u64 {
    if area.is_empty() {
        return 0;
    }
    #[cfg(not(target_arch = "wasm32"))]
    let threads = rayon::current_num_threads().max(1) as u64;
    #[cfg(target_arch = "wasm32")]
    let threads = 1u64;
    // A tile is clipped to the affected area before its halo is read. A small
    // selection cannot require a full tile's scratch buffers.
    let tile = (auto_tile(params, bounds).max(1) as u64).min(u64::from(area.width().max(area.height())));
    // Each worker holds one tile's windows at a time, so no more workers than tiles hold them
    // at once (a 24 MP image at a 1024 px tile has 24 tiles, fewer than 32 threads).
    let tiles = u64::from(area.width()).div_ceil(tile).saturating_mul(u64::from(area.height()).div_ceil(tile)).max(1);
    let threads = threads.min(tiles);
    let floats = (channels as u64).saturating_mul(4);
    let halo = params.halo_for(bounds);
    let base = area.size().area().saturating_mul(floats).min(result_budget(halo) as u64).saturating_mul(3);
    let windows = match halo {
        Halo::Bounds => base.saturating_add(bounds.union(&area).size().area().saturating_mul(floats)),
        Halo::Radius(r) => {
            let side = tile.saturating_add((r.max(0) as u64).saturating_mul(2));
            base.saturating_add(
                side.saturating_mul(side).saturating_add(tile.saturating_mul(tile).saturating_mul(3)).saturating_mul(floats).saturating_mul(threads),
            )
        }
    };
    windows.saturating_add(shape_blur_bytes(params, bounds, tile, channels as u64, threads))
}

/// What Shape Blur holds beyond the float windows: each worker's f64 prefix sums over its
/// halo-expanded tile, and for a custom shape the kernel mask kept for the whole run plus its
/// prepared coverage runs (at most [`shape_blur::max_spans`], 20 bytes each).
fn shape_blur_bytes(params: &FilterParams, bounds: Rect, tile: u64, channels: u64, threads: u64) -> u64 {
    let (FilterParams::ShapeBlur { .. } | FilterParams::CustomShapeBlur { .. }) = params else { return 0 };
    let Halo::Radius(r) = params.halo_for(bounds) else { return 0 };
    let side = tile.min(2048).saturating_add((r.max(0) as u64).saturating_mul(2)).saturating_add(1);
    let prefix = side.saturating_mul(side).saturating_mul(channels).saturating_mul(8).saturating_mul(threads);
    let FilterParams::CustomShapeBlur { kernel: Some(mask), .. } = params else { return prefix };
    let size = (mask.rect.width() as usize).max(mask.rect.height() as usize);
    let spans = (shape_blur::max_spans(size) as u64).saturating_mul(20);
    prefix.saturating_add((mask.data.len() as u64).saturating_mul(4)).saturating_add(spans)
}

/// [`apply`] / [`apply_in`] with an explicit tile size (tests use it to check tile independence).
/// Nonpositive tile sizes are treated as one pixel.
pub fn apply_tiled(
    surface: &Surface,
    params: &FilterParams,
    area: Rect,
    bounds: Rect,
    selection: Option<&Surface>,
    tile: i32,
    extent: Option<Rect>,
) -> Surface {
    // Preserve the input if a checked filter allocation cannot be completed.
    apply_tiled_with(surface, params, area, bounds, selection, tile, extent, &photocraft_raster::Interrupt::NONE).unwrap_or_else(|| surface.clone())
}

/// [`apply_tiled`] with cancellation (checked before each tile, so a cancel takes effect within
/// one tile's work) and progress (after each group of tiles). `None` when cancelled,
/// or when a checked filter rejects geometry or cannot allocate a tile.
#[allow(clippy::too_many_arguments)]
pub fn apply_tiled_with(
    surface: &Surface,
    params: &FilterParams,
    area: Rect,
    bounds: Rect,
    selection: Option<&Surface>,
    tile: i32,
    extent: Option<Rect>,
    ctl: &photocraft_raster::Interrupt,
) -> Option<Surface> {
    apply_tiled_with_impl(surface, params, area, bounds, selection, tile, extent, ctl, true)
}

/// Map native coverage filters once so the tiled dispatcher only handles their execution.
fn coverage_operation(params: &FilterParams) -> Option<coverage::Operation<'_>> {
    match params {
        FilterParams::AlphaToColor => Some(coverage::Operation::AlphaToColor),
        FilterParams::AlphaCurve { values } => Some(coverage::Operation::AlphaCurve(values)),
        FilterParams::SetAlpha { value } => Some(coverage::Operation::SetAlpha(*value)),
        FilterParams::ClampAlpha { low, high } => Some(coverage::Operation::ClampAlpha { low: *low, high: *high }),
        FilterParams::ThresholdAlpha { value } => Some(coverage::Operation::ThresholdAlpha(*value)),
        FilterParams::FillHoles { connectivity, alpha_only } => Some(coverage::Operation::FillHoles { connectivity: *connectivity, alpha_only: *alpha_only }),
        _ => None,
    }
}

/// Working-copy samples per pixel a Filter Gallery stack holds beside the source read: none for an
/// empty stack, which returns the cropped source.
fn gallery_working_samples(params: &FilterParams) -> usize {
    match params {
        FilterParams::FilterGallery { effects } if !effects.is_empty() => 12,
        _ => 0,
    }
}

#[allow(clippy::too_many_arguments)]
/// Dispatch checked whole-domain filters or bounded native tiles, publishing a result only after successful processing
/// and cancellation checks.
fn apply_tiled_with_impl(
    surface: &Surface,
    params: &FilterParams,
    area: Rect,
    bounds: Rect,
    selection: Option<&Surface>,
    tile: i32,
    extent: Option<Rect>,
    ctl: &photocraft_raster::Interrupt,
    prepare_fast_paths: bool,
) -> Option<Surface> {
    // Every dispatch path needs a positive step, including Motion Blur's fallback.
    let tile = tile.max(1);
    if ctl.cancelled() {
        return None;
    }
    if let FilterParams::UnsharpMask { amount, radius, threshold } = *params
        && (!sharpen::exact::valid_params(amount, radius, threshold)
            || !sharpen::exact::valid_area(area)
            || !sharpen::exact::valid_area(bounds)
            || extent.is_some_and(|e| !sharpen::exact::valid_area(e)))
    {
        return None;
    }
    if let Some(result) = checked_native_filter(surface, params, area, bounds, selection, extent, ctl) {
        return result.ok();
    }
    let mut out = surface.clone();
    if area.is_empty() {
        return Some(out);
    }
    if matches!(params, FilterParams::Average) {
        return average::apply(surface, extent.map_or(area, |e| area.intersect(&e)), selection, ctl);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if prepare_fast_paths && let Some(result) = sharpen::fft::apply(surface, params, area, selection, extent, ctl) {
        return result;
    }
    if let Some(boxes) = blur::box_widths(params) {
        return apply_box_blur(out, surface, area, extent, selection, &boxes, ctl);
    }
    if let Some(result) = blur::motion_apply::apply(surface, params, area, bounds, selection, extent, tile, ctl) {
        return result;
    }
    // The public tile override must not create a zero-step loop or an
    // unbounded scratch buffer for these checked filters. Automatic tiles are unchanged.
    let tile = if matches!(params, FilterParams::ShapeBlur { .. } | FilterParams::CustomShapeBlur { .. } | FilterParams::UnsharpMask { .. }) {
        tile.clamp(1, 2048)
    } else {
        tile
    };
    let fmt = surface.format();
    let ctx = Ctx { bounds, mode: fmt.mode, alpha: fmt.alpha };
    // Prepare the immutable sample transforms once for all output tiles. If the
    // optional table allocation fails, use the existing sampler; only a real
    // cancellation returns None. Source reads keep their upstream semantics.
    let radial = match params {
        FilterParams::RadialBlur { amount, method, quality, center_x, center_y } if prepare_fast_paths => {
            blur::radial::Plan::for_area(bounds, *amount, *method, *quality, (*center_x, *center_y), area, ctl)
        }
        _ => None,
    };
    if ctl.cancelled() {
        return None;
    }
    let halo = params.halo_for(bounds);
    // Every windowed filter: a Filter Gallery stack sums its effects' reach, and a radius is
    // caller-supplied, so a short parameter set can ask for a huge source window per tile.
    if let Halo::Radius(reach) = halo {
        let (w, h) = (area.width().min(tile as u32) as usize, area.height().min(tile as u32) as usize);
        // A Filter Gallery applies every effect to one working window. Beside the source read (`channels`
        // samples per pixel) one effect holds the three-channel window plus its worst temporaries: two more
        // three-channel copies and a plane or gradient set, 12 samples per pixel however many effects there
        // are. An empty stack makes no working window (it returns the cropped source), so it is not charged.
        let per_pixel = fmt.channels().checked_add(gallery_working_samples(params))?;
        let read_samples = w.checked_add(2 * reach as usize)?.checked_mul(h.checked_add(2 * reach as usize)?)?.checked_mul(per_pixel)?;
        let tile_count = u64::from(area.width()).div_ceil(tile as u64).checked_mul(u64::from(area.height()).div_ceil(tile as u64))?;
        // Reject hostile source-window sizes before Image::read allocates them.
        // Ordinary filter parameters and automatic tiles fit these bounds.
        let too_many_tiles = matches!(params, FilterParams::UnsharpMask { .. }) && tile_count > 1_048_576;
        if read_samples > 512 * 1024 * 1024 || read_samples.checked_mul(std::mem::size_of::<f32>())? > isize::MAX as usize || too_many_tiles {
            return None;
        }
    }
    let shared = (halo == Halo::Bounds).then(|| Image::read(surface, bounds.union(&area)));
    // A Filter Gallery stack with a Cutout traces the whole image once; tiles only fill it in.
    let gallery = match (params, &shared) {
        (FilterParams::FilterGallery { effects }, Some(src)) => artistic_fx::Prepared::new(effects, src, &ctx),
        _ => None,
    };
    if ctl.cancelled() {
        return None;
    }
    // Shape rasterization depends only on params, not on a tile's pixels.
    let shape = match params {
        FilterParams::CustomShapeBlur { radius, kernel } => {
            if ctl.cancelled() {
                return None;
            }
            let prepared = shape_blur::Prepared::custom(*radius, kernel.as_ref()?, ctl)?;
            Some(prepared)
        }
        FilterParams::ShapeBlur { radius, shape } => {
            if ctl.cancelled() {
                return None;
            }
            Some(shape_blur::Prepared::new(*radius, *shape))
        }
        _ => None,
    };
    let mut tiles = Vec::new();
    let mut y = area.y0;
    while y < area.y1 {
        let mut x = area.x0;
        while x < area.x1 {
            tiles.push(Rect::new(x, y, x.saturating_add(tile).min(area.x1), y.saturating_add(tile).min(area.y1)));
            x = x.saturating_add(tile);
        }
        y = y.saturating_add(tile);
    }
    // Tiles finished so far, for progress reported per tile (from any worker thread).
    let finished = std::sync::atomic::AtomicUsize::new(0);
    let total = tiles.len().max(1);
    enum TileData {
        Samples(Vec<f32>),
        Encoded(Vec<u8>),
    }
    // Cell filters become writeback-bound once their geometry is reused. Encode
    // on the tile workers; committing the group then only copies native bytes.
    let finish = |data: Vec<f32>| {
        if matches!(params, FilterParams::Crystallize { .. } | FilterParams::Pointillize { .. })
            && let Some(bytes) = pixelate::cells::encode(fmt, &data)
        {
            TileData::Encoded(bytes)
        } else {
            TileData::Samples(data)
        }
    };
    let run = |t: &Rect| -> (Rect, TileData) {
        // Cancelled: skip the remaining tiles of the group (the result is discarded).
        if ctl.cancelled() {
            return (*t, TileData::Samples(Vec::new()));
        }
        let tick = || {
            let n = finished.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            // The last few percent are the writes after each group.
            ctl.progress(0.98 * n as f32 / total as f32);
        };
        let sparse = match *params {
            FilterParams::Crystallize { cell_size, seed } => pixelate::cells::tile(surface, *t, &ctx, cell_size, seed, None, extent),
            FilterParams::Pointillize { cell_size, seed, background } => pixelate::cells::tile(surface, *t, &ctx, cell_size, seed, Some(background), extent),
            _ => None,
        };
        if let Some((src, mut data)) = sparse {
            if let Some(sel) = selection {
                mix_selection(&mut data, *t, sel, &src, fmt.alpha);
            }
            tick();
            return (*t, finish(data));
        }
        let owned;
        let src = match (&shared, halo) {
            (Some(s), _) => s,
            (None, Halo::Radius(r)) => {
                owned = match extent {
                    Some(e) => Image::read_clamped(surface, t.inflate(r), e),
                    None => Image::read(surface, t.inflate(r)),
                };
                &owned
            }
            // `shared` is always read for global filters; read the same image if it weren't.
            (None, Halo::Bounds) => {
                owned = Image::read(surface, bounds.union(&area));
                &owned
            }
        };
        let Some(mut data) = (match (&shape, &radial) {
            _ if gallery.is_some() => gallery.as_ref().map(|g| g.run(src, *t, &ctx)),
            (Some(shape), _) => shape.checked_run(src, *t, &ctx, ctl),
            (None, Some(plan)) => match plan.filter(src, *t, &ctx, ctl) {
                Some(data) => Some(data),
                None if ctl.cancelled() => None,
                None => Some(kernel(params, src, *t, &ctx)),
            },
            (None, None) => match *params {
                FilterParams::UnsharpMask { amount, radius, threshold } => sharpen::exact::run(src, *t, &ctx, amount, radius, threshold, ctl),
                _ => Some(kernel(params, src, *t, &ctx)),
            },
        }) else {
            return (*t, TileData::Samples(Vec::new()));
        };
        if let Some(sel) = selection {
            mix_selection(&mut data, *t, sel, src, fmt.alpha);
        }
        tick();
        (*t, finish(data))
    };
    // Tiles are filtered in bounded groups (at least one per core) and each
    // group is written before the next starts, so a huge layer never holds all its results as
    // floats at once.
    #[cfg(not(target_arch = "wasm32"))]
    let threads = rayon::current_num_threads();
    #[cfg(target_arch = "wasm32")]
    let threads = 1;
    let per_tile = (tile.max(1) as usize).pow(2) * fmt.channels() * std::mem::size_of::<f32>();
    let group = (result_budget(halo) / per_tile.max(1)).max(threads).max(1);
    for chunk in tiles.chunks(group) {
        if ctl.cancelled() {
            return None;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let results: Vec<(Rect, TileData)> = {
            use rayon::prelude::*;
            chunk.par_iter().map(run).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let results: Vec<(Rect, TileData)> = chunk.iter().map(run).collect();
        if ctl.cancelled() {
            return None;
        }
        // Checked filters can reject malformed geometry or an allocation failure.
        // Do not hand an incomplete tile to Surface::write_region.
        if (shape.is_some() || matches!(params, FilterParams::UnsharpMask { .. }))
            && results.iter().any(|(t, data)| {
                let pixels = t.width() as usize * t.height() as usize;
                match data {
                    TileData::Samples(v) => v.len() != pixels * fmt.channels(),
                    TileData::Encoded(v) => v.len() != pixels * fmt.bytes_per_pixel(),
                }
            })
        {
            return None;
        }
        for (t, data) in results {
            match data {
                TileData::Samples(data) => {
                    out.write_region(t, &data);
                    photocraft_raster::scratch::give(data);
                }
                TileData::Encoded(data) => out.write_interleaved(t, &data),
            }
        }
    }
    out.prune();
    ctl.progress(1.0);
    Some(out)
}

/// [`apply_tiled_with`] for the blurs run as box passes ([`blur::box_widths`]): the whole area at
/// once (in bounded column bands), so the wide halo of a large
/// radius is read once rather than around every tile. Pixels beyond `extent` repeat its edge, as
/// [`Image::read_clamped`] does for tiles; without one the surface is read (transparent where empty).
fn apply_box_blur(
    mut out: Surface,
    surface: &Surface,
    area: Rect,
    extent: Option<Rect>,
    selection: Option<&Surface>,
    boxes: &[usize],
    ctl: &photocraft_raster::Interrupt,
) -> Option<Surface> {
    let fmt = surface.format();
    let n = fmt.channels();
    let reach = i32::try_from(boxes.iter().map(|w| w / 2).sum::<usize>()).unwrap_or(i32::MAX);
    let grown = area.inflate(reach);
    let src = extent.map(|e| grown.intersect(&e)).filter(|r| !r.is_empty()).unwrap_or(grown);
    let read = |r: Rect, buf: &mut Vec<f32>| surface.read_region_into(r, buf);
    // Per output column: the horizontal results for every source row, plus the final samples.
    let column_bytes = (src.height() as usize + area.height() as usize) * n * std::mem::size_of::<f32>();
    let band = i32::try_from(result_budget(Halo::Radius(reach)) / column_bytes.max(1)).unwrap_or(i32::MAX).max(blur::STRIP) / blur::STRIP * blur::STRIP;
    let bands: Vec<Rect> = (area.x0..area.x1).step_by(band as usize).map(|x| Rect::new(x, area.y0, x.saturating_add(band).min(area.x1), area.y1)).collect();
    for (i, b) in bands.iter().enumerate() {
        let strips = blur::box_blur(src, &read, *b, n, fmt.alpha, boxes, ctl)?;
        // Each strip lies in one tile column: the columns' tiles are written in parallel.
        let mut columns: Vec<(Surface, Vec<blur::Strip>)> = Vec::new();
        for (t, data) in strips {
            match columns.last_mut() {
                Some((_, v)) if v.first().is_some_and(|(r, _)| r.x0.div_euclid(photocraft_geom::TILE_SIZE) == t.x0.div_euclid(photocraft_geom::TILE_SIZE)) => {
                    v.push((t, data))
                }
                _ => columns.push((Surface::with_default(fmt, &surface.default_pixel()), vec![(t, data)])),
            }
        }
        for (s, v) in &mut columns {
            let r = v.iter().fold(Rect::EMPTY, |acc, (t, _)| if acc.is_empty() { *t } else { acc.union(t) });
            s.put_tiles(out.take_tiles(r));
        }
        let write = |(s, v): &mut (Surface, Vec<blur::Strip>)| {
            for (t, data) in v.iter_mut() {
                if let Some(sel) = selection {
                    mix_selection(data, *t, sel, &Image::read(surface, *t), fmt.alpha);
                }
                s.write_region(*t, data);
                photocraft_raster::scratch::give(std::mem::take(data));
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            columns.par_iter_mut().for_each(write);
        }
        #[cfg(target_arch = "wasm32")]
        columns.iter_mut().for_each(write);
        for (s, _) in columns {
            out.put_tiles(s.tiles().map(|(c, t)| (*c, t.clone())));
        }
        ctl.progress(0.98 * (i + 1) as f32 / bands.len() as f32);
    }
    out.prune();
    ctl.progress(1.0);
    Some(out)
}

/// Mixes filtered `data` for `t` back toward the original pixels in `orig` by the selection's
/// coverage (channel 0 of `sel`). Changing alpha requires premultiplied colour interpolation;
/// otherwise hidden colours leak into feathered edges and alpha-removing filters darken them.
fn mix_selection(data: &mut [f32], t: Rect, sel: &Surface, orig: &Image, alpha: bool) {
    let w = t.width() as usize;
    // The selection over `t` read once, not a lookup and an allocation per pixel (#4533).
    let mask = sel.read_region(t);
    let sc = sel.channels().max(1);
    for (i, px) in data.chunks_exact_mut(orig.ch.max(1)).enumerate() {
        let (x, y) = (t.x0 + (i % w) as i32, t.y0 + (i / w) as i32);
        let k = mask.get(i * sc).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        if k >= 1.0 {
            continue;
        }
        if k <= 0.0 {
            for (c, v) in px.iter_mut().enumerate() {
                *v = orig.get(x, y, c);
            }
            continue;
        }
        if alpha {
            let a = px.len() - 1;
            let original_alpha = orig.get(x, y, a);
            let filtered_alpha = px[a];
            if original_alpha != filtered_alpha {
                let mut mixed_alpha = original_alpha + (filtered_alpha - original_alpha) * k;
                if !mixed_alpha.is_finite() && original_alpha.is_finite() && filtered_alpha.is_finite() && k.is_finite() {
                    let precise = f64::from(original_alpha) + (f64::from(filtered_alpha) - f64::from(original_alpha)) * f64::from(k);
                    if precise.is_finite() && precise.abs() <= f64::from(f32::MAX) {
                        mixed_alpha = precise as f32;
                    }
                }
                let original_weight = original_alpha * (1.0 - k);
                let filtered_weight = filtered_alpha * k;
                for (c, v) in px[..a].iter_mut().enumerate() {
                    let original = orig.get(x, y, c);
                    let filtered = *v;
                    *v = if mixed_alpha > 0.0 { (original * original_weight + filtered * filtered_weight) / mixed_alpha } else { 0.0 };
                    if !v.is_finite() && [original, filtered, original_alpha, filtered_alpha, k].into_iter().all(f32::is_finite) {
                        let ow = f64::from(original_alpha) * (1. - f64::from(k));
                        let fw = f64::from(filtered_alpha) * f64::from(k);
                        let alpha = ow + fw;
                        let precise = if alpha > 0. { f64::from(original) + (f64::from(filtered) - f64::from(original)) * (fw / alpha) } else { 0. };
                        if precise.is_finite() && precise.abs() <= f64::from(f32::MAX) {
                            *v = precise as f32;
                        }
                    }
                }
                px[a] = mixed_alpha;
                continue;
            }
        }
        for (c, v) in px.iter_mut().enumerate() {
            let o = orig.get(x, y, c);
            let filtered = *v;
            *v = o + (filtered - o) * k;
            if !v.is_finite() && [o, filtered, k].into_iter().all(f32::is_finite) {
                let precise = f64::from(o) + (f64::from(filtered) - f64::from(o)) * f64::from(k);
                if precise.is_finite() && precise.abs() <= f64::from(f32::MAX) {
                    *v = precise as f32;
                }
            }
        }
    }
}

/// Bytes of float filter results held at once by [`apply_tiled`].
const RESULT_BUDGET: usize = 256 << 20;

/// Web admission uses only the transient allowance. Stream local filters in
/// smaller groups so three result buffers leave room for the worker's window.
/// A whole-image kernel still needs its full working set.
fn result_budget(halo: Halo) -> usize {
    if cfg!(target_arch = "wasm32") && matches!(halo, Halo::Radius(_)) {
        RESULT_BUDGET.min((photocraft_raster::memory::stats().1.transient_bytes / 4) as usize)
    } else {
        RESULT_BUDGET
    }
}

#[cfg(test)]
mod tests;
/// The current upstream sampler through the identical source/selection/tile pipeline.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn apply_radial_reference(
    surface: &Surface,
    params: &FilterParams,
    area: Rect,
    bounds: Rect,
    selection: Option<&Surface>,
    extent: Rect,
    ctl: &photocraft_raster::Interrupt,
) -> Option<Surface> {
    apply_tiled_with_impl(surface, params, area.intersect(&extent), bounds, selection, auto_tile(params, bounds), Some(extent), ctl, false)
}

#[cfg(test)]
mod selected_alpha_tests {
    use super::*;
    use photocraft_color::{ColorMode, PixelFormat, SampleType};

    #[test]
    /// Compare declared alpha capability to actual channel-selective noise/convolution pixels across native models and
    /// depths.
    fn selective_filters_declare_transparency_only_for_selected_alpha() {
        let bounds = Rect::new(0, 0, 4, 3);
        for mode in [ColorMode::Grayscale, ColorMode::Rgb, ColorMode::Cmyk] {
            for depth in SampleType::ALL {
                let format = PixelFormat::new(mode, depth, true);
                let mut source = Surface::new(format);
                let mut pixel = vec![0.4; format.channels()];
                *pixel.last_mut().unwrap() = 0.6;
                source.fill_rect(bounds, &pixel);
                for alpha in [false, true] {
                    let mut amounts = vec![30.; format.channels()];
                    *amounts.last_mut().unwrap() = if alpha { 100. } else { 0. };
                    let noise = FilterParams::ChannelNoise(channel_noise::Params {
                        amounts,
                        distribution: Distribution::Uniform,
                        monochromatic: false,
                        relative: false,
                        seed: 71,
                    });
                    let mut channels = vec![true; format.channels()];
                    *channels.last_mut().unwrap() = alpha;
                    let mut kernel = vec![0.; 25];
                    kernel[12] = 0.5;
                    let convolution = FilterParams::Convolution(convolution::Params {
                        kernel,
                        scale: 1.,
                        offset: 0.,
                        channels,
                        alpha_weighted: false,
                        edge: convolution::Edge::Repeat,
                    });
                    for filter in [noise, convolution] {
                        assert_eq!(filter.makes_transparency(), alpha, "{mode:?} {depth:?}");
                        let out = apply_in_with(&source, &filter, bounds, bounds, None, bounds, &photocraft_raster::Interrupt::NONE).unwrap();
                        if alpha {
                            assert_ne!(out.pixel(1, 1).last(), source.pixel(1, 1).last());
                        } else {
                            for y in 0..3 {
                                for x in 0..4 {
                                    assert_eq!(out.pixel(x, y).last(), source.pixel(x, y).last());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod paint_bucket_alpha_edge_tests;
#[cfg(test)]
mod paint_bucket_transparent_seed_tests;
