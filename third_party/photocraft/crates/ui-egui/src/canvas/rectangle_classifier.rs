//! Bounded identification of finite, fully selected rectangles.

use std::collections::HashMap;
use std::sync::Arc;

use photocraft_color::read_sample;
use photocraft_geom::{Rect, TILE_SIZE, TileCoord};
use photocraft_raster::{Surface, spill};

#[derive(Clone, Copy)]
struct TileStats {
    bounds: Rect,
    count: u64,
    binary: bool,
}

/// One immutable mask snapshot, scanned at most `budget` stored tiles per step.
pub(super) struct RectangleScan {
    surface: Surface,
    #[cfg(test)]
    generation: u64,
    scratch_generation: u64,
    after: Option<TileCoord>,
    seen: HashMap<usize, TileStats>,
    bounds: Rect,
    count: u64,
    terminal: Option<bool>,
}

impl RectangleScan {
    pub(super) fn new(surface: Surface) -> Self {
        #[cfg(test)]
        let generation = surface.generation();
        let scratch_generation = spill::read_error_generation();
        // A selected default is an infinite selection; an empty mask cannot be a rectangle.
        let terminal = (surface.channels() != 1 || surface.default_pixel().first().copied() != Some(0.0)).then_some(false);
        Self {
            surface,
            #[cfg(test)]
            generation,
            scratch_generation,
            after: None,
            seen: HashMap::new(),
            bounds: Rect::EMPTY,
            count: 0,
            terminal,
        }
    }

    /// None means more tiles remain; Err means a scratch read failed or its generation changed.
    pub(super) fn step(&mut self, budget: usize) -> Result<Option<bool>, ()> {
        if spill::read_error_generation() != self.scratch_generation {
            return Err(());
        }
        if let Some(result) = self.terminal {
            return Ok(Some(result));
        }
        for _ in 0..budget {
            let Some((&coord, tile)) = self.surface.tile_after(self.after) else {
                let result = !self.bounds.is_empty() && self.count == u64::from(self.bounds.width()) * u64::from(self.bounds.height());
                self.terminal = Some(result);
                return Ok(Some(result));
            };
            let id = Arc::as_ptr(tile) as usize;
            let stats = if let Some(stats) = self.seen.get(&id) {
                *stats
            } else {
                let bytes = tile.try_bytes().map_err(|_| ())?;
                let mut local = Rect::EMPTY;
                let mut count = 0u64;
                let mut binary = true;
                for i in 0..(TILE_SIZE as usize * TILE_SIZE as usize) {
                    let value = read_sample(&bytes, self.surface.format().sample, i);
                    if value == 1.0 {
                        let x = (i % TILE_SIZE as usize) as i32;
                        let y = (i / TILE_SIZE as usize) as i32;
                        local = local.union(&Rect::new(x, y, x + 1, y + 1));
                        count += 1;
                    } else if value != 0.0 {
                        binary = false;
                        break;
                    }
                }
                let stats = TileStats { bounds: local, count, binary };
                self.seen.insert(id, stats);
                stats
            };
            if spill::read_error_generation() != self.scratch_generation {
                return Err(());
            }
            if !stats.binary {
                self.terminal = Some(false);
                return Ok(Some(false));
            }
            if stats.count != 0 {
                let Some(x) = coord.tx.checked_mul(TILE_SIZE) else { return Err(()) };
                let Some(y) = coord.ty.checked_mul(TILE_SIZE) else { return Err(()) };
                let Some(x0) = x.checked_add(stats.bounds.x0) else { return Err(()) };
                let Some(y0) = y.checked_add(stats.bounds.y0) else { return Err(()) };
                let Some(x1) = x.checked_add(stats.bounds.x1) else { return Err(()) };
                let Some(y1) = y.checked_add(stats.bounds.y1) else { return Err(()) };
                self.bounds = self.bounds.union(&Rect::new(x0, y0, x1, y1));
                self.count = self.count.checked_add(stats.count).ok_or(())?;
            }
            self.after = Some(coord);
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::{ColorMode, PixelFormat, SampleType};

    fn mask() -> Surface {
        Surface::new(PixelFormat::new(ColorMode::Grayscale, SampleType::F32, false))
    }

    fn finish(scan: &mut RectangleScan) -> bool {
        loop {
            if let Some(result) = scan.step(1).unwrap() {
                return result;
            }
        }
    }

    #[test]
    fn rectangles_holes_notches_and_partial_pixels() {
        let mut s = mask();
        s.fill_rect(Rect::new(-100, -90, 700, 600), &[1.0]);
        assert!(finish(&mut RectangleScan::new(s.clone())));
        for (x, y, value) in [(0, 0, 0.0), (-100, 11, 0.0), (0, 0, 0.9995)] {
            let mut irregular = s.clone();
            irregular.write_pixel(x, y, &[value]);
            assert!(!finish(&mut RectangleScan::new(irregular)));
        }
        assert!(!finish(&mut RectangleScan::new(mask())));
        let inverted = Surface::with_default(s.format(), &[1.0]);
        assert!(!finish(&mut RectangleScan::new(inverted)));
    }

    #[test]
    fn steps_are_bounded_and_shared_tiles_are_reused() {
        let mut s = mask();
        s.fill_rect(Rect::new(0, 0, 1024, 1024), &[1.0]);
        let mut scan = RectangleScan::new(s.clone());
        assert_eq!(scan.generation, s.generation());
        assert_eq!(scan.step(0), Ok(None));
        assert_eq!(scan.step(1), Ok(None));
        assert_eq!(scan.seen.len(), 1);
        assert_eq!(scan.step(1), Ok(None));
        assert_eq!(scan.seen.len(), 1, "shared full tiles are inspected only once");
        assert!(finish(&mut scan));
        s.write_pixel(0, 0, &[0.0]);
        assert_ne!(scan.generation, s.generation(), "mutation invalidates a cached result");
        assert!(!finish(&mut RectangleScan::new(s)));
    }
}
