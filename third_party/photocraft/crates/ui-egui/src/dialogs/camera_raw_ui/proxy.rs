#[cfg(not(target_arch = "wasm32"))]
use super::PARALLEL_MIN_PIXELS;
use super::open::raw_stage;
use craft::imaging::raw::RawDevelopSettings as CameraRaw;
#[cfg(test)]
use craft::imaging::ui::raw_develop::RawPreviewRequest;
use photocraft_algo::camera_raw::DevelopInputs;
use photocraft_io::raw::Tone;
use std::sync::{Arc, Mutex};

/// What every develop of one open raw shares: the proxy and the inputs the source keeps between
/// requests. A request adds the settings.
#[derive(Clone)]
pub(crate) struct ProxyBase {
    pub(crate) proxy: std::sync::Arc<Vec<[f32; 4]>>,
    pub(crate) selection: Option<std::sync::Arc<Vec<f32>>>,
    pub(crate) raw_curve: Option<std::sync::Arc<Vec<[f32; 2]>>>,
    pub(crate) float: bool,
    pub(crate) size: (usize, usize),
    pub(crate) full_w: usize,
    pub(crate) gpu: Option<crate::camera_raw_gpu::CameraRawGpu>,
    pub(crate) source_key: u64,
    /// The develop's inputs besides the settings (seed, pixel scale, encoding gamma).
    pub(crate) inputs: DevelopInputs,
    /// The open-time dialog's last re-toned proxy, shared by every job of the dialog.
    pub(crate) retoned: Arc<Mutex<Option<Retoned>>>,
}

/// The proxy re-toned for one raw-stage setting ([`raw_stage`]) under one camera tone curve: kept while
/// those stay, so a change of another setting neither copies nor re-tones the proxy, and the GPU reuses
/// the upload `key` names.
pub(crate) struct Retoned {
    tone: Tone,
    curve: Arc<Vec<[f32; 2]>>,
    px: Arc<Vec<[f32; 4]>>,
    key: u64,
}

impl ProxyBase {
    /// The pixels a develop with the raw-stage setting `tone` starts from, and the key of their GPU
    /// upload: the proxy itself outside the open-time dialog and for a neutral `tone` (re-toning
    /// changes nothing then), else the proxy re-toned, kept for the next job with the same `tone`.
    pub(crate) fn retoned(&self, tone: Tone) -> (Arc<Vec<[f32; 4]>>, u64) {
        let Some(curve) = self.raw_curve.as_ref().filter(|_| !tone.is_neutral()) else { return (self.proxy.clone(), self.source_key) };
        let mut kept = self.retoned.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(r) = kept.as_ref().filter(|r| r.tone == tone && Arc::ptr_eq(&r.curve, curve)) {
            return (r.px.clone(), r.key);
        }
        let (pw, ph) = self.size;
        let mut px = self.proxy.to_vec();
        photocraft_io::raw::retone(&mut px, pw, ph, curve, tone);
        let r = Retoned { tone, curve: curve.clone(), px: Arc::new(px), key: crate::camera_raw_gpu::source_key() };
        let out = (r.px.clone(), r.key);
        *kept = Some(r);
        out
    }
}

/// Everything one develop of the proxy reads, owned, so it can run off the UI thread.
pub(crate) struct ProxyJob {
    pub(crate) base: ProxyBase,
    /// The settings as the request carries them.
    pub(crate) params: CameraRaw,
}

/// A developed proxy. Its histogram and the picture the canvas shows are made only for a frame that is
/// shown (`PcRawSource::develop`), not for one a newer develop has already replaced.
pub(crate) struct ProxyFrame {
    pub(crate) px: Vec<[f32; 4]>,
    pub(crate) ms: f64,
    pub(crate) develop_ms: f64,
    pub(crate) backend: &'static str,
}

/// `px` (straight RGBA, `w` × `h`) as the canvas shows it, converted in bands across cores (#4682),
/// not as a whole copy on one thread.
pub(crate) fn display_pixels(px: &[[f32; 4]], w: usize, h: usize, display: &photocraft_engine::display_color::CanvasDisplay) -> egui::ColorImage {
    crate::dialogs::camera_raw_detail_ui::display_image(photocraft_geom::Rect::new(0, 0, w as i32, h as i32), display, |r, out| {
        let start = (r.y0.max(0) as usize).saturating_mul(w);
        if let Some(src) = px.get(start..start.saturating_add(out.len())) {
            out.copy_from_slice(src);
        }
    })
}

impl ProxyJob {
    /// The develop of `request` over `base`: its settings as they are.
    #[cfg(test)]
    pub(crate) fn from_request(request: &RawPreviewRequest, base: &ProxyBase) -> Self {
        Self { base: base.clone(), params: request.settings.clone() }
    }

    pub(crate) fn run(self) -> ProxyFrame {
        // Never asked to stop, the develop finishes: the fallback is not reached.
        let fallback = self.base.proxy.clone();
        self.run_until(&|| false).unwrap_or_else(|| ProxyFrame { px: fallback.to_vec(), ms: 0.0, develop_ms: 0.0, backend: "cpu" })
    }

    /// [`run`](Self::run), asking `stop` between the CPU develop's stages: `None` when it ended early. The GPU's
    /// develop is one pass and runs to its end.
    pub(crate) fn run_until(self, stop: &dyn Fn() -> bool) -> Option<ProxyFrame> {
        let ProxyJob { base, params } = self;
        let t0 = crate::gpu_canvas::now_ms();
        let (pw, ph) = base.size;
        let mut p = params;
        let inputs = DevelopInputs { pixel_scale: (pw as f32 / base.full_w.max(1) as f32).min(1.0), ..base.inputs };
        // The open-time dialog applies the raw-stage sliders to the proxy by re-toning it (kept per
        // raw-stage setting); the develop then leaves them out.
        let tone = raw_stage(&p);
        let (input, key) = base.retoned(tone);
        if base.raw_curve.is_some() {
            (p.shadows, p.highlights, p.clarity, p.texture, p.dehaze) = (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let ProxyBase { proxy, selection, float, gpu, .. } = base;
        let develop_start = crate::gpu_canvas::now_ms();
        let (mut px, backend) =
            match gpu.as_ref().and_then(|g| g.develop(crate::camera_raw_gpu::ProxyPixels { px: &input, key: Some(key), w: pw, h: ph }, &p, &inputs, float)) {
                Some(out) => (out, "gpu"),
                None => {
                    let mut px = input.to_vec();
                    if !photocraft_algo::camera_raw::develop_until(&mut px, pw, ph, &p, &inputs, float, stop) {
                        return None;
                    }
                    (px, "cpu")
                }
            };
        let develop_ms = crate::gpu_canvas::now_ms() - develop_start;
        if let Some(mask) = &selection {
            let blend = |(out, (original, coverage)): (&mut [f32; 4], (&[f32; 4], &f32))| {
                for (out, original) in out.iter_mut().zip(original) {
                    *out = *original + (*out - *original) * coverage;
                }
            };
            // Each pixel is independent, so bands of the proxy blend in parallel (#211, P36).
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                px.par_iter_mut().zip(proxy.par_iter().zip(mask.par_iter())).with_min_len(PARALLEL_MIN_PIXELS).for_each(blend);
            }
            #[cfg(target_arch = "wasm32")]
            px.iter_mut().zip(proxy.iter().zip(mask.iter())).for_each(blend);
        }
        Some(ProxyFrame { px, ms: crate::gpu_canvas::now_ms() - t0, develop_ms, backend })
    }
}
