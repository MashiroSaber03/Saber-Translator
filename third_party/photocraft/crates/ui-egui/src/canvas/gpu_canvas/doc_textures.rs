use super::budget::canvas_texture_bytes;
use super::residency::alloc_with_room;
use super::resources::{DocTextures, Resources, Tile, f32_bytes};
use super::texels::texel_bytes;
use super::{Ordering, WHOLE_MIP_SIDE, wgpu};

pub(super) fn mip_count(w: u32, h: u32) -> u32 {
    32 - w.max(h).max(1).leading_zeros()
}

/// The rect (x0, y0, x1, y1) of a `lw`×`lh` mip level to redraw when `prev` changed in the level
/// above: that damage halved and padded by one texel for odd-size rounding, or the whole level
/// when it is at most [`WHOLE_MIP_SIDE`] on either side. On AMD's Vulkan driver a pass that draws
/// only part of a level of 64 px or less corrupts texels outside its scissor, at the level's
/// top-left (#6418: RX 6900 XT, driver 26.8.1; DX12 on the same card is fine). Such a level costs
/// next to nothing to redraw, so this holds for every adapter; the levels after it are smaller
/// still, so the rest of the chain is redrawn whole too.
pub(super) fn mip_damage([x0, y0, x1, y1]: [u32; 4], lw: u32, lh: u32) -> [u32; 4] {
    if lw.max(lh) <= WHOLE_MIP_SIDE {
        return [0, 0, lw, lh];
    }
    [(x0 / 2).saturating_sub(1), (y0 / 2).saturating_sub(1), (x1.div_ceil(2) + 1).min(lw), (y1.div_ceil(2) + 1).min(lh)]
}

/// A buffer holding `contents`, like `DeviceExt::create_buffer_init` but without its panic when
/// the device was lost (an invalid buffer has no mapped range): the buffer is then just invalid.
pub(super) fn init_buffer(device: &wgpu::Device, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    let size = (contents.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT).max(wgpu::COPY_BUFFER_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: true });
    if let Ok(mut view) = buffer.slice(..).get_mapped_range_mut()
        && view.len() >= contents.len()
    {
        view.slice(..contents.len()).copy_from_slice(contents);
    }
    buffer.unmap();
    buffer
}

/// A tile's uniform: its document rect (x, y, w, h) and the exclusive document bounds it draws
/// (x0, y0, x1, y1). A whole-document tile draws all its quad covers (no bound, so rounding at a
/// shared edge cannot open a seam); a viewport page only its core, so the one-texel apron around
/// it filters its edge without being drawn twice.
pub(super) fn tile_uniform([x, y, w, h]: [u32; 4], core: Option<[i32; 4]>) -> [f32; 8] {
    let [cx0, cy0, cx1, cy1] = core.map_or([-1e30, -1e30, 1e30, 1e30], |c| c.map(|v| v as f32));
    [x as f32, y as f32, w as f32, h as f32, cx0, cy0, cx1, cy1]
}

/// Run `f` with its validation and out-of-memory errors caught, rather than reaching the
/// device's uncaptured-error handler (which takes the GPU canvas down for the session): what `f`
/// returned, and the first error. Native wgpu reports these synchronously; where they arrive
/// later (WebGPU) none is seen.
pub(super) fn catch_gpu_errors<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> (T, Option<wgpu::Error>) {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let out = f();
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let mut error = None;
    for pop in [memory.pop(), validation.pop()] {
        if let std::task::Poll::Ready(Some(e)) = std::pin::pin!(pop).poll(&mut cx) {
            error.get_or_insert(e);
        }
    }
    (out, error)
}

impl DocTextures {
    /// The texture set for a `size` canvas, or `None` (nothing created) when it doesn't fit
    /// the canvas budget or the GPU's memory. A set the GPU can't hold (a 3 GP canvas is 16 GB
    /// of textures, #4017) lowers the budget below it, so that canvas and larger ones are drawn
    /// on the CPU canvas instead of the out-of-memory error disabling the GPU for the session.
    #[cfg(test)]
    pub(super) fn new(device: &wgpu::Device, res: &Resources, size: [u32; 2], tile: u32, format: wgpu::TextureFormat) -> Option<Self> {
        let bytes = canvas_texture_bytes(size, tile, texel_bytes(format));
        if bytes > res.canvas_budget.load(Ordering::Relaxed) {
            return None;
        }
        Self::try_create(device, res, size, tile, format).inspect_err(|e| Self::lower_budget(res, bytes, e)).ok()
    }

    /// [`DocTextures::new`] for key `key`, first freeing the textures of documents no window
    /// shows when the open documents' together wouldn't fit the canvas budget, and freeing
    /// strictly within it and trying once more when the GPU refuses the set
    /// ([`alloc_with_room`]).
    pub(super) fn new_for(device: &wgpu::Device, res: &mut Resources, key: u64, size: [u32; 2], tile: u32, format: wgpu::TextureFormat) -> Option<Self> {
        let bytes = canvas_texture_bytes(size, tile, texel_bytes(format));
        if bytes > res.canvas_budget.load(Ordering::Relaxed) {
            return None;
        }
        alloc_with_room(res, |r, strict| r.make_room(key, bytes, strict), |r| Self::try_create(device, r, size, tile, format))
            .inspect_err(|e| Self::lower_budget(res, bytes, e))
            .ok()
    }

    /// The texture set, or the GPU's error (the set it refused already dropped).
    fn try_create(device: &wgpu::Device, res: &Resources, size: [u32; 2], tile: u32, format: wgpu::TextureFormat) -> Result<Self, wgpu::Error> {
        match catch_gpu_errors(device, || Self::create(device, res, size, tile, format)) {
            (_, Some(e)) => Err(e),
            (set, None) => Ok(set),
        }
    }

    /// Lower the canvas budget below a `bytes` set the GPU refused (`e`), so that canvas and
    /// larger ones are drawn on the CPU canvas.
    fn lower_budget(res: &Resources, bytes: u64, e: &wgpu::Error) {
        log::warn!("{} MB of canvas textures failed ({e}); larger canvases are drawn on the CPU", bytes >> 20);
        res.canvas_budget.fetch_min(bytes.saturating_sub(1), Ordering::Relaxed);
    }

    fn create(device: &wgpu::Device, res: &Resources, size: [u32; 2], tile: u32, format: wgpu::TextureFormat) -> Self {
        let mut tiles = Vec::new();
        for ty in (0..size[1]).step_by(tile as usize) {
            for tx in (0..size[0]).step_by(tile as usize) {
                let (w, h) = (tile.min(size[0] - tx), tile.min(size[1] - ty));
                let levels_n = mip_count(w, h);
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("pc_canvas_tile"),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: levels_n,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let levels = (0..levels_n)
                    .map(|l| texture.create_view(&wgpu::TextureViewDescriptor { base_mip_level: l, mip_level_count: Some(1), ..Default::default() }))
                    .collect();
                let full = texture.create_view(&wgpu::TextureViewDescriptor::default());
                let uniform = init_buffer(device, "pc_canvas_tile", &f32_bytes(&tile_uniform([tx, ty, w, h], None)), wgpu::BufferUsages::UNIFORM);
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pc_canvas_tile"),
                    layout: &res.tile_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&full) },
                        wgpu::BindGroupEntry { binding: 1, resource: uniform.as_entire_binding() },
                    ],
                });
                tiles.push(Tile { rect: [tx, ty, w, h], texture, levels, bind_group, _uniform: uniform, page: None });
            }
        }
        Self { size, format, tiles }
    }

    /// Write `size` pixels at document `origin` from `texels` (in the texture format, row stride
    /// `stride` pixels) into every overlapping tile's level 0.
    pub(super) fn write(&self, queue: &wgpu::Queue, origin: [u32; 2], size: [u32; 2], stride: u32, texels: &[u8]) {
        self.write_level(queue, 0, origin, size, stride, texels);
    }

    /// [`Self::write`] into mip `level`: `origin` and `size` are in that level's pixels (document
    /// pixels / 2^level). Tiles that don't start on that level's grid are left alone.
    pub(super) fn write_level(&self, queue: &wgpu::Queue, level: u32, origin: [u32; 2], size: [u32; 2], stride: u32, texels: &[u8]) {
        let bpp = texel_bytes(self.format);
        let (x0, y0, x1, y1) = (origin[0], origin[1], origin[0] + size[0], origin[1] + size[1]);
        for t in &self.tiles {
            let Some([tx, ty, tw, th]) = t.level_rect(level) else { continue };
            let (ix0, iy0, ix1, iy1) = (x0.max(tx), y0.max(ty), x1.min(tx + tw), y1.min(ty + th));
            if ix0 >= ix1 || iy0 >= iy1 {
                continue;
            }
            let offset = ((iy0 - y0) as u64 * stride as u64 + (ix0 - x0) as u64) * bpp;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &t.texture,
                    mip_level: level,
                    origin: wgpu::Origin3d { x: ix0 - tx, y: iy0 - ty, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                texels,
                wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(stride * bpp as u32), rows_per_image: Some(iy1 - iy0) },
                wgpu::Extent3d { width: ix1 - ix0, height: iy1 - iy0, depth_or_array_layers: 1 },
            );
        }
    }

    /// Rebuild the mip chain inside document rect `r` (x0, y0, x1, y1): each texel is the area average
    /// of the texels it covers in the level above (two per side, up to three after an odd side).
    pub(super) fn regenerate_mips(&self, device: &wgpu::Device, queue: &wgpu::Queue, res: &Resources, r: [u32; 4]) {
        self.regenerate_mips_from(device, queue, res, 0, r);
    }

    /// Rebuild the levels below mip `from` inside `r`, in that level's pixels.
    pub(super) fn regenerate_mips_from(&self, device: &wgpu::Device, queue: &wgpu::Queue, res: &Resources, from: u32, r: [u32; 4]) {
        let (Some(mip_pipeline), Some(copy_pipeline)) = (res.mip_pipeline(self.format), res.mip_copy_pipeline(self.format)) else { return };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pc_mips") });
        for t in &self.tiles {
            let [tw, th] = [t.rect[2], t.rect[3]];
            let Some([tx, ty, lw, lh]) = t.level_rect(from) else { continue };
            let (mut x0, mut y0, mut x1, mut y1) = (r[0].max(tx), r[1].max(ty), r[2].min(tx + lw), r[3].min(ty + lh));
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            (x0, y0, x1, y1) = (x0 - tx, y0 - ty, x1 - tx, y1 - ty);
            for level in from as usize + 1..t.levels.len() {
                let (lw, lh) = ((tw >> level).max(1), (th >> level).max(1));
                [x0, y0, x1, y1] = mip_damage([x0, y0, x1, y1], lw, lh);
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pc_mip"),
                    layout: &res.mip_bgl,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&t.levels[level - 1]) }],
                });
                // Keep the sampled source and render attachment in separate resources on Intel
                // DX12 adapters ([`separate_mip_targets`]): some of their drivers corrupt reduced
                // previews when both are mip levels of the same texture, even though the
                // subresources do not overlap. The scratch level is then drawn into the canvas
                // texture, not copied: on an Intel Arc 140V (DX12, driver 32.0.101.9150) a texture
                // copy into a level that follows an odd-width level lands 16 texels to the left
                // (#9561). Elsewhere render straight into the level, which spares a scratch
                // texture and a second pass per level on every edit.
                let scratch = res.separate_mip_targets.then(|| {
                    let scratch = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("pc_mip_scratch"),
                        size: wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: self.format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    });
                    let view = scratch.create_view(&Default::default());
                    (scratch, view)
                });
                let (target, load) = match &scratch {
                    Some((_, view)) => (view, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)),
                    None => (&t.levels[level], wgpu::LoadOp::Load),
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("pc_mip"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(mip_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.set_scissor_rect(x0, y0, x1 - x0, y1 - y0);
                pass.draw(0..3, 0..1);
                drop(pass);
                if let Some((_, view)) = &scratch {
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("pc_mip_copy"),
                        layout: &res.mip_bgl,
                        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }],
                    });
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("pc_mip_copy"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &t.levels[level],
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(copy_pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.set_scissor_rect(x0, y0, x1 - x0, y1 - y0);
                    pass.draw(0..3, 0..1);
                }
            }
        }
        queue.submit([encoder.finish()]);
    }
}
