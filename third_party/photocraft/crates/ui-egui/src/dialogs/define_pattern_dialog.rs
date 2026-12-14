//! Edit > Define Pattern's compact Pattern Name dialog. The thumbnail is made once, from the
//! command's default capture bounds, and confirmation still uses the normal parameter result path.

use std::hash::{Hash, Hasher};

use craft::ui::contract::{Bind, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Picture, PictureSize};
use craft::ui::form::Field;
use craft::ui::layout_components::Row;
use craft::ui::list::ThumbSize;
use craft::ui::patterns::form_dialogs::{DialogFields, FieldValue, Param};
use craft::ui::runtime::env::Label;
use craft::ui::text::TextField;
use egui::{Color32, ColorImage};
use photocraft_engine::color_cmds::ColorExt;
use serde_json::Value;

use crate::PhotocraftApp;

const PREVIEW_EDGE: u32 = 64;

/// A bounded display-colour thumbnail, preserving the command's merged-visible capture. Alpha
/// is shown over white here only; the command retains the tile's real transparency and depth.
pub(super) fn thumbnail(app: &PhotocraftApp) -> Result<ColorImage, String> {
    let bounds = photocraft_engine::pattern_cmds::default_capture_bounds(&app.session).map_err(|e| e.to_string())?;
    let doc = &app.session.active().ok_or_else(|| "No document is open".to_owned())?.doc;
    let longest = bounds.width().max(bounds.height());
    let scale = (PREVIEW_EDGE as f64 / f64::from(longest)).min(1.0);
    let w = (f64::from(bounds.width()) * scale).round().max(1.0) as u32;
    let h = (f64::from(bounds.height()) * scale).round().max(1.0) as u32;
    let reduced = photocraft_compose::render_reduced_rect(doc, bounds, w, h);
    let image = app.session.color().canvas_display(doc).map_err(|e| e.to_string())?.to_rgba8(&reduced);
    if image.width != w || image.height != h || image.pixels.len() != w as usize * h as usize * 4 {
        return Err("Could not render the pattern thumbnail".to_owned());
    }
    let edge = w.max(h) as usize;
    let mut square = ColorImage::filled([edge, edge], Color32::WHITE);
    let (left, top) = ((edge - w as usize) / 2, (edge - h as usize) / 2);
    let (pixels, _) = image.pixels.as_chunks::<4>();
    for (i, rgba) in pixels.iter().enumerate() {
        let alpha = u32::from(rgba[3]);
        let over_white = |channel: u8| ((u32::from(channel) * alpha + 255 * (255 - alpha) + 127) / 255) as u8;
        // The dimensions above bound both sides and the byte count before indexing the destination.
        if let Some(pixel) = square.pixels.get_mut((top + i / w as usize) * edge + left + i % w as usize) {
            *pixel = Color32::from_rgb(over_white(rgba[0]), over_white(rgba[1]), over_white(rgba[2]));
        }
    }
    Ok(square)
}

/// One normal hosted parameter form, with the name and image sharing a single full-width row.
pub(super) fn rows(app: &PhotocraftApp, fields: &DialogFields, mut params: Vec<Param>) -> Result<Vec<Param>, String> {
    let preview = thumbnail(app)?;
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    preview.size.hash(&mut hash);
    preview.pixels.hash(&mut hash);
    let preview_key = hash.finish();
    let initial = fields.text("name").unwrap_or_default().to_owned();
    let name = Param::custom("name", Label::Empty, move |ui, fields, cx| {
        let name = fields.text("name").unwrap_or_default().to_owned();
        Row::new()
            .show(ui, |ui, _| {
                Picture::new(tl!("Pattern preview"), preview_key, &|| preview.clone()).extent(PictureSize::Thumb(ThumbSize::Large)).checker(false).show(ui);
                Field::new(tl!("Name:")).show(ui, |ui, _| {
                    let shown = TextField::new(tl!("Name:"), Bind::given(name.clone())).width_chars(24).default_stop().select_on_focus().show(ui);
                    if let Some(value) = shown.value() {
                        fields.set("name", FieldValue::Text(value.clone()));
                    }
                    cx.gesture(&shown.events);
                    cx.unparsed(shown.unparsed);
                });
            })
            .output
    })
    .opens_with(FieldValue::Text(initial))
    .on_set(set_name)
    .not_remembered()
    .full_width();
    let row = params.iter_mut().find(|p| p.key == "name").ok_or_else(|| "Define Pattern has no name field".to_owned())?;
    *row = name;
    Ok(params)
}

/// Keep the schema text field's set-time type rule while drawing it as a custom row.
fn set_name(fields: &mut DialogFields, key: &str, value: Value) -> Result<(), String> {
    let name = value.as_str().ok_or_else(|| "name must be text".to_owned())?;
    fields.set(key, FieldValue::Text(name.to_owned()));
    Ok(())
}
