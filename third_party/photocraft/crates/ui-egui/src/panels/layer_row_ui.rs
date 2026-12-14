//! What the Layers panel rows read from the document that only PhotoCraft knows: the adjustments it keeps as imported
//! but cannot render ([`unsupported_key`]), and the rows a pending crop shows in place of the layers ([`CropRows`]).

use craft::layers::ui::filter::LayerFilter;
use craft::layers::ui::thumbs::{LayerThumb, LayerThumbKind};
use craft::layers::ui::tree::{LayerInfo, LayerKind, LayerPart, LayerProperties, LayerSelection, LayerTree, SubRowGroup, SubRows};
use craft::ui::contract::{Entry, PlainData};
use craft::ui::primitives::textures::{Revision, ThumbRender, ThumbRequest, ThumbSource, thumb_image};
use photocraft_doc::{Adjustment, Document, Layer, LayerContent, LayerId};

use crate::PhotocraftApp;

/// The PSD key of the adjustment `l` holds when PhotoCraft keeps it as imported but cannot
/// render it.
pub fn unsupported_key(l: &Layer) -> Option<&str> {
    match &l.content {
        LayerContent::Adjustment(Adjustment::Unsupported { psd_key, .. }) => Some(psd_key),
        _ => None,
    }
}

/// The Crop Preview row's id when the layer list has no first row: no layer of a document takes it, ids count up from 1.
pub(crate) const CROP_PREVIEW: LayerId = LayerId(u64::MAX);
/// The id of the Background row a pending crop shows when the layer list has no second row.
pub(crate) const CROP_BACKGROUND: LayerId = LayerId(u64::MAX - 1);

/// The rows the Layers panel lists while a crop is pending in the Crop tool's default mode, in place of the layers
/// (#17661): **Crop Preview**, the picture the crop works on, and below it a **Background** row while the document
/// has a Background and Delete Cropped Pixels is on. The rows are display only: the document's layers stay as they
/// are, and the real rows come back when the crop is committed or cancelled.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PlainData)]
pub(crate) struct CropRows {
    /// The Background row is listed.
    pub(crate) background: bool,
    /// The rows' keys: the layers listed first and second once the crop is committed. A press that commits the crop
    /// stays with the key of the row it fell on, so it acts on the row in that place in the cropped document's list
    /// (#17660).
    pub(crate) keys: [LayerId; 2],
}

impl CropRows {
    /// The rows while a crop is pending on the active document in default mode; `None` in Classic Mode, with the
    /// untouched default frame and with any other tool, where the panel lists the layers.
    pub(crate) fn of(app: &PhotocraftApp) -> Option<Self> {
        if !crate::crop_ui::pending(app) || !app.ui.tool_options.crop.image_mode() {
            return None;
        }
        let st = app.session.active()?;
        let picked = crate::smart_ui::selected(&app.smart_filter_picks, &st.doc, st.active_layer);
        let layers = super::layers_tree::PhotoLayers::new(app, st, &app.ui.layer_filter, false, picked);
        let mut shown = first_rows(&layers, &app.ui.layer_filter, None, 2).into_iter();
        let keys = [shown.next().unwrap_or(CROP_PREVIEW), shown.next().unwrap_or(CROP_BACKGROUND)];
        // The options the tool crops with: Indexed, Bitmap and Multichannel force Delete Cropped Pixels on.
        Some(Self { background: crate::crop_ui::settings(app).delete_pixels && st.doc.background().is_some(), keys })
    }

    /// The Crop Preview row's key.
    pub(crate) fn preview(&self) -> LayerId {
        self.keys[0]
    }

    /// The Background row's key.
    pub(crate) fn background_row(&self) -> LayerId {
        self.keys[1]
    }
}

/// The first `count` rows `tree` lists under `parent`, in panel order: a listed layer, then the rows of an open group.
fn first_rows(tree: &impl LayerTree<Id = LayerId>, filter: &LayerFilter, parent: Option<&LayerId>, count: usize) -> Vec<LayerId> {
    let mut rows = Vec::new();
    for id in tree.children(parent) {
        if rows.len() == count {
            break;
        }
        if tree.listed(&id, filter) {
            rows.push(id);
        }
        if tree.is_open(&id) {
            rows.extend(first_rows(tree, filter, Some(&id), count - rows.len()));
        }
    }
    rows
}

impl LayerTree for CropRows {
    type Id = LayerId;

    fn children(&self, parent: Option<&LayerId>) -> Vec<LayerId> {
        match parent {
            None if self.background => vec![self.preview(), self.background_row()],
            None => vec![self.preview()],
            Some(_) => Vec::new(),
        }
    }

    fn parent(&self, _id: &LayerId) -> Option<LayerId> {
        None
    }

    fn is_open(&self, _id: &LayerId) -> bool {
        false
    }

    fn effects_open(&self, _id: &LayerId) -> bool {
        false
    }

    /// Both rows are visible pixel rows in upright type; the Background row has no lock, unlike the real one.
    fn info(&self, id: &LayerId) -> LayerInfo {
        let name = if *id == self.preview() { tl!("Crop Preview") } else { tl!("Background") };
        let mut info = LayerInfo::new(name.to_string(), LayerKind::Pixel);
        info.visible = true;
        info.renamable = false;
        info
    }

    /// The filter does not apply to the session's rows: both always show.
    fn listed(&self, _id: &LayerId, _filter: &LayerFilter) -> bool {
        true
    }

    fn selection(&self) -> LayerSelection<LayerId> {
        LayerSelection::new(vec![self.preview()], Some(self.preview()), LayerPart::Pixels)
    }

    fn sub_rows(&self, _id: &LayerId, _group: SubRowGroup) -> Option<SubRows> {
        None
    }

    /// No properties: the blend mode, Opacity, the locks and Fill are greyed for the session.
    fn properties(&self) -> Option<LayerProperties> {
        None
    }

    fn blend_modes(&self, _group: bool, _current: &str) -> Vec<Entry<String>> {
        Vec::new()
    }
}

/// The thumbnails of [`CropRows`]: Crop Preview shows the composite of the visible layers, the Background row a flat
/// swatch of the current background colour (not the Background's pixels).
pub(crate) struct CropThumbs<'a> {
    doc: &'a Document,
    /// The rows' keys, as [`CropRows::keys`].
    keys: [LayerId; 2],
    /// The tracked document's revision, which moves with every change to it.
    revision: craft::tracked::Revision,
    background: [f32; 4],
}

impl<'a> CropThumbs<'a> {
    pub(crate) fn new(doc: &'a Document, keys: [LayerId; 2], revision: craft::tracked::Revision, background: [f32; 4]) -> Self {
        Self { doc, keys, revision, background }
    }

    fn swatch(&self) -> [u8; 4] {
        let [r, g, b, _] = self.background.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        [r, g, b, 255]
    }
}

impl ThumbSource<LayerThumb<LayerId>> for CropThumbs<'_> {
    fn revision(&self, key: &LayerThumb<LayerId>, _request: &ThumbRequest) -> Revision {
        match key.layer {
            id if id == self.keys[0] => Revision::of(&(self.revision, self.doc.size.width, self.doc.size.height)),
            id if id == self.keys[1] => Revision::of(&self.swatch()),
            _ => Revision::new(0),
        }
    }

    fn render(&self, key: &LayerThumb<LayerId>, request: &ThumbRequest) -> ThumbRender {
        if key.kind != LayerThumbKind::Pixels {
            return ThumbRender::Blank;
        }
        let canvas = self.doc.bounds();
        match key.layer {
            id if id == self.keys[0] => {
                // The composite at about the thumbnail's size: hidden layers draw nothing in it.
                let side = request.side.max(1);
                let k = canvas.width().max(canvas.height()).div_ceil(side).max(1);
                let (w, h) = (canvas.width().div_ceil(k).max(1), canvas.height().div_ceil(k).max(1));
                let image = photocraft_compose::render_reduced_rect(self.doc, canvas, w, h).to_rgba8();
                let width = image.width.max(1);
                let px = image.pixels.as_chunks::<4>().0;
                ThumbRender::Ready(thumb_image(craft::behavior::PixelSize::new(width, image.height.max(1)), request.side, |x, y| {
                    px.get(y as usize * width as usize + x as usize).copied().unwrap_or([0; 4])
                }))
            }
            id if id == self.keys[1] => {
                let swatch = self.swatch();
                let size = craft::behavior::PixelSize::new(canvas.width().max(1), canvas.height().max(1));
                ThumbRender::Ready(thumb_image(size, request.side, |_, _| swatch))
            }
            _ => ThumbRender::Blank,
        }
    }
}

#[cfg(test)]
#[path = "crop_preview_rows_tests.rs"]
mod crop_preview_rows_tests;
