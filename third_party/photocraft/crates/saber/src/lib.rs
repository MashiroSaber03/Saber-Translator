//! Saber host adapter. One document owns text, graphics and history in both workspaces.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use std::collections::HashMap;

use base64::Engine as _;
use photocraft_doc::text::BlockAlign;
use photocraft_doc::{ColorMode, Document, Layer, LayerContent, LayerId, PixelFormat};
use photocraft_engine::Session;
use serde_json::{Value, json};
use skrifa::{MetadataProvider, string::StringId};

mod manga_styles;
pub use manga_styles::{apply_bubble_style, manga_styles};
#[cfg(not(target_arch = "wasm32"))]
pub mod lettering;

const KEY: &str = "saber.page";
type Result<T> = std::result::Result<T, String>;

pub fn metadata(doc: &Document) -> Value {
    doc.metadata.text.iter().find(|(key, _)| key == KEY).and_then(|(_, value)| serde_json::from_str(value).ok()).unwrap_or_else(|| json!({}))
}

fn put_metadata(doc: &mut Document, value: &Value) {
    doc.metadata.text.retain(|(key, _)| key != KEY);
    doc.metadata.text.push((KEY.into(), value.to_string()));
}

fn bubble_entries(meta: &Value) -> HashMap<LayerId, &Value> {
    let mut by_layer = HashMap::new();
    for entry in meta.get("bubbles").and_then(Value::as_object).into_iter().flat_map(|entries| entries.values()) {
        if let Some(id) = entry.get("layer").and_then(Value::as_u64) {
            by_layer.entry(LayerId(id)).or_insert(entry);
        }
    }
    by_layer
}

pub fn user_mask(session: &mut Session, bytes: Option<&[u8]>) -> Result<()> {
    let mut meta = metadata(active(session)?);
    meta["userMask"] = bytes.map(|v| json!(base64::engine::general_purpose::STANDARD.encode(v))).unwrap_or(Value::Null);
    session
        .edit("手动修复范围", |doc, _| {
            put_metadata(doc, &meta);
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

pub fn register_font(bytes: Vec<u8>) -> Result<Value> {
    let postscript = skrifa::FontRef::from_index(&bytes, 0)
        .ok()
        .and_then(|font| font.localized_strings(StringId::POSTSCRIPT_NAME).english_or_first().map(|name| name.to_string()));
    let mut engine = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner());
    let families = engine.fonts.register_font_data(bytes);
    let face = families.iter().flat_map(|family| engine.fonts.faces(family)).find(|face| face.postscript_name == postscript).ok_or("无法读取字体字形")?;
    Ok(json!({"family":face.family,"fontStyle":face.style,"postscriptName":face.postscript_name,"weight":face.weight,"italic":face.italic}))
}

/// Let the browser choose the exact style before it requests a font file.
pub fn set_served_fonts(catalog: &[Value]) -> Result<()> {
    let styles = catalog
        .iter()
        .map(|font| serde_json::from_value(font["style"].clone()))
        .collect::<serde_json::Result<Vec<photocraft_doc::text::CharStyle>>>()
        .map_err(|e| format!("无效字体目录：{e}"))?;
    photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner()).fonts.set_served_faces(styles);
    Ok(())
}

/// The native renderer and the browser load the same families for the page.
pub fn page_fonts<'a>(doc: Option<&Document>, request: &'a Value) -> Vec<&'a Value> {
    use photocraft_text::{cjk, fonts};
    use std::collections::HashSet;

    let catalog = request.get("fonts").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    if request["commands"]
        .as_array()
        .is_some_and(|commands| commands.iter().any(|c| ["font", "postscriptName", "runs"].iter().any(|key| c["params"].get(*key).is_some())))
    {
        // A type command may introduce a face not present on the page yet.
        return catalog.iter().collect();
    }
    let mut names: HashSet<_> = fonts::fallback_candidates(&cjk::ui_script_order()).into_iter().map(str::to_lowercase).collect();
    for (_, _, layer) in doc.into_iter().flat_map(Document::walk) {
        if let LayerContent::Text(text) = &layer.content {
            names.insert(text.font_family.to_lowercase());
            for run in &text.runs {
                names.insert(run.style.font_family.to_lowercase());
                names.extend(run.style.postscript_name.as_deref().map(str::to_lowercase));
            }
        }
    }
    let mut ids: HashSet<_> = request.get("defaultFontId").and_then(Value::as_str).into_iter().collect();
    for command in request["commands"].as_array().into_iter().flatten() {
        ids.extend(command["params"]["fontId"].as_str());
    }
    for bubble in request.get("bubbles").and_then(Value::as_array).into_iter().flatten() {
        ids.extend(bubble.get("fontId").and_then(Value::as_str));
        for run in bubble.pointer("/payload/richText/runs").and_then(Value::as_array).into_iter().flatten() {
            names.extend(run.pointer("/style/font_family").and_then(Value::as_str).map(str::to_lowercase));
            names.extend(run.pointer("/style/postscript_name").and_then(Value::as_str).map(str::to_lowercase));
        }
    }
    catalog
        .iter()
        .filter(|font| {
            font.get("id").and_then(Value::as_str).is_some_and(|id| ids.contains(id))
                || font
                    .get("names")
                    .and_then(Value::as_array)
                    .is_none_or(|aliases| aliases.iter().filter_map(Value::as_str).any(|alias| names.contains(&alias.to_lowercase())))
        })
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn register_page_fonts(session: &Session, request: &Value) -> Result<Value> {
    let selected = page_fonts(session.active().map(|state| state.doc.as_ref()), request);
    register_font_paths(&selected)
}

/// File-backed registration is native-only; the browser keeps its existing byte
/// registration. Both paths use the same FontDb and shaping/fallback rules.
#[cfg(not(target_arch = "wasm32"))]
fn register_font_paths(fonts: &[&Value]) -> Result<Value> {
    let paths: Vec<_> = fonts
        .iter()
        .map(|font| {
            let path = std::path::PathBuf::from(font.get("path").and_then(Value::as_str).ok_or("font path required")?);
            if !path.is_file() {
                return Err("字体文件不存在或不可读取".to_string());
            }
            Ok(path)
        })
        .collect::<Result<_>>()?;
    let mut engine = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner());
    let faces = engine.fonts.register_font_paths(&paths);
    let mut catalog = serde_json::Map::new();
    for (font, path) in fonts.iter().zip(paths) {
        let face = faces.get(&path).ok_or_else(|| format!("无法读取字体字形：{}", path.display()))?;
        let id = font.get("id").and_then(Value::as_str).ok_or("font id required")?;
        catalog.insert(
            id.into(),
            json!({"family":face.family,"fontStyle":face.style,
            "postscriptName":face.postscript_name,"weight":face.weight,"italic":face.italic}),
        );
    }
    Ok(Value::Object(catalog))
}

fn font_family(font: &Value) -> Option<&str> {
    font.as_str().or_else(|| font.get("family").and_then(Value::as_str))
}

fn apply_face(style: &mut Value, font: &Value) {
    style["font"] = json!(font_family(font).unwrap_or("Inter"));
    for key in ["fontStyle", "postscriptName", "weight", "italic"] {
        if let Some(value) = font.get(key) {
            style[key] = value.clone();
        }
    }
}

pub fn set_fonts(session: &mut Session, fonts: &Value) -> Result<()> {
    let mut meta = metadata(active(session)?);
    meta["fonts"] = fonts.clone();
    session
        .edit("字体目录", |doc, _| {
            put_metadata(doc, &meta);
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Loads the page model. Its text pixels are drawn with the current fonts and layout on refresh.
pub fn open(session: &mut Session, bytes: &[u8], page_id: &str) -> Result<()> {
    let mut imported = photocraft_io::import("page.pcraft", bytes).map_err(|e| e.to_string())?;
    let meta = metadata(&imported.document);
    if meta.get("pageId").and_then(Value::as_str) != Some(page_id) {
        return Err("编辑文档不属于当前页面".into());
    }
    rgb_document(&mut imported.document);
    let background = meta["background"].as_u64().map(LayerId).ok_or("页面缺少背景图层")?;
    normalize_background(&mut imported.document, background)?;
    let entries = bubble_entries(&meta);
    for id in imported.document.walk().iter().map(|(_, _, layer)| layer.id).collect::<Vec<_>>() {
        if let Some(Layer { content: LayerContent::Text(text), psd_blocks, .. }) = imported.document.layer_mut(id) {
            text.overflow_visible = true;
            text.cache = None;
            // Early Saber projects saved a generated TySh alongside the typed model.
            // Only imported layers have a PSD template to carry across edits.
            if text.psd_raw.is_some() && !psd_blocks.iter().any(|(key, _)| key == b"TySh") {
                text.psd_raw = None;
            }
            // Previous dev documents kept this preference in host metadata and tried to
            // implement it with first-paragraph spacing, which the type engine ignores.
            if let Some(align) = entries.get(&id).and_then(|entry| entry.pointer("/payload/blockAlign")) {
                text.block_align = serde_json::from_value(align.clone()).unwrap_or_default();
                if text.block_align != BlockAlign::Start {
                    photocraft_engine::type_cmds::style_paragraphs(text, 0, 0, &|style| style.space_before_pt = 0.0);
                }
            }
        }
    }
    add_page(session, imported.document, background)
}

/// A host replacement is another revision of this page, not a new pixel history.
pub fn reuse_pixels(updated: &mut Document, previous: &Document) {
    for id in updated.walk().iter().map(|(_, _, layer)| layer.id).collect::<Vec<_>>() {
        let (Some(layer), Some(old)) = (updated.layer_mut(id), previous.layer(id)) else { continue };
        let surface = match &mut layer.content {
            LayerContent::Raster(surface) => Some(surface),
            LayerContent::Text(text) => text.cache.as_mut(),
            LayerContent::Shape(shape) => shape.cache.as_mut(),
            LayerContent::Smart(smart) => smart.cache.as_mut(),
            _ => None,
        };
        if let (Some(surface), Some(old)) = (surface, old.surface()) {
            surface.reuse_tiles_from(old);
        }
        if let (Some(mask), Some(old)) = (&mut layer.mask, &old.mask) {
            mask.surface.reuse_tiles_from(&old.surface);
        }
    }
    if let (Some(selection), Some(old)) = (&mut updated.selection, &previous.selection) {
        selection.reuse_tiles_from(old);
    }
}

pub fn create(session: &mut Session, source: &[u8], clean: Option<&[u8]>, page_id: &str) -> Result<()> {
    let mut doc = photocraft_io::import("source.png", source).map_err(|e| e.to_string())?.document;
    doc.resolution_dpi = 72.0;
    doc.name = "漫画页面".into();
    if let Some(bytes) = clean {
        let clean_doc = photocraft_io::import("clean.png", bytes).map_err(|e| e.to_string())?.document;
        if clean_doc.size != doc.size {
            return Err("修复图尺寸与原图不一致".into());
        }
        doc.layers.extend(clean_doc.layers);
    }
    rgb_document(&mut doc);
    let background = doc.layers.first().ok_or("页面缺少背景图层")?.id;
    let pixels = doc.clone();
    replace_background(&mut doc, background, &pixels)?;
    doc.layers.truncate(1);
    put_metadata(&mut doc, &json!({"pageId":page_id, "background":background.0, "bubbles":{}, "fonts":{}}));
    add_page(session, doc, background)
}

fn add_page(session: &mut Session, doc: Document, background: LayerId) -> Result<()> {
    session.type_overflow_visible = true;
    session.add_document(doc, Some("page.pcraft".into()));
    let state = session.active_mut().ok_or("没有打开的文档")?;
    state.required_layer = Some((background, "修复背景不能删除。如需隐藏，请点击图层旁的眼睛图标。"));
    Ok(())
}

fn background_id(session: &Session) -> Result<LayerId> {
    session.active().and_then(|state| state.required_layer).map(|(id, _)| id).ok_or_else(|| "页面缺少背景图层".into())
}

// Gray source pixels keep their values; editing still needs RGB for coloured text and paint.
fn rgb_document(doc: &mut Document) {
    // Palette images already have decoded RGBA pixels. Keep them and lift the
    // indexed document's single-layer restriction before adding editable text.
    if doc.mode == ColorMode::Indexed {
        doc.mode = ColorMode::Rgb;
        doc.color_table = None;
        doc.color_indices = None;
    }
    if !matches!(doc.mode, ColorMode::Grayscale | ColorMode::Rgb) {
        return;
    }
    let grayscale = doc.mode == ColorMode::Grayscale;
    for id in doc.walk().into_iter().map(|(_, _, layer)| layer.id).collect::<Vec<_>>() {
        if let Some(layer) = doc.layer_mut(id) {
            let surface = match &mut layer.content {
                LayerContent::Raster(surface) => Some(surface),
                LayerContent::Text(text) => text.cache.as_mut(),
                LayerContent::Shape(shape) => shape.cache.as_mut(),
                LayerContent::Smart(smart) => smart.cache.as_mut(),
                _ => None,
            };
            for surface in surface.into_iter().chain(layer.fill_cache.as_mut().map(|cache| &mut cache.surface)) {
                if grayscale && surface.format().mode != ColorMode::Grayscale {
                    *surface = surface.convert(PixelFormat { mode: ColorMode::Grayscale, ..surface.format() });
                }
                if surface.format().mode == ColorMode::Grayscale {
                    *surface = surface.convert(PixelFormat { mode: ColorMode::Rgb, ..surface.format() });
                }
            }
        }
    }
    if doc.mode == ColorMode::Grayscale {
        doc.mode = ColorMode::Rgb;
        doc.icc_profile = None;
    }
}

fn active(session: &Session) -> Result<&Document> {
    session.active().map(|st| st.doc.as_ref()).ok_or_else(|| "没有打开的页面".into())
}

// Text, character runs and block alignment live only in native layers.
// Disabled stroke preferences still need to survive here.
fn text_entry(bubble: &Value) -> Value {
    let mut payload = serde_json::Map::new();
    for key in ["strokeColor", "strokeWidth"] {
        if let Some(value) = bubble.pointer(&format!("/payload/{key}")) {
            payload.insert(key.into(), value.clone());
        }
    }
    json!({"bubbleId":bubble["bubbleId"],"fontId":bubble["fontId"],"layer":bubble["layer"],"payload":payload})
}

/// Existing bubble mutations are translated into engine operations, never a second text store.
pub fn set_bubbles(session: &mut Session, bubbles: &[Value], fonts: &Value) -> Result<()> {
    let before = session.active().cloned().ok_or("没有打开的页面")?;
    if let Err(error) = set_bubbles_inner(session, bubbles, fonts) {
        if let Some(st) = session.active_mut() {
            *st = before;
        }
        return Err(error);
    }
    let after = session.active().cloned().ok_or("没有打开的页面")?;
    if let Some(st) = session.active_mut() {
        *st = before;
    }
    session
        .edit("修改文字", move |doc, active| {
            *doc = after.doc.as_ref().clone();
            *active = after.active_layer;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn set_bubbles_inner(session: &mut Session, bubbles: &[Value], fonts: &Value) -> Result<()> {
    let mut auto_frames = Vec::new();
    let mut meta = metadata(active(session)?);
    // Compare with the current native text, including edits made in the fine
    // workspace since the last save. Metadata supplies identity and preferences.
    let previous: serde_json::Map<String, Value> = project(session)?["bubbles"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|bubble| bubble["bubbleId"].as_str().map(|id| (id.to_owned(), bubble.clone())))
        .collect();
    let mut entries = serde_json::Map::new();
    for bubble in bubbles {
        let id = bubble.get("bubbleId").and_then(Value::as_str).ok_or("缺少文字对象 ID")?;
        let incoming = bubble.get("payload").and_then(Value::as_object).ok_or("缺少文字数据")?;
        let source = bubble.get("sourceBubbleId").and_then(Value::as_str);
        let prior = previous.get(id).or_else(|| source.and_then(|id| previous.get(id)));
        let mut existing =
            prior.and_then(|v| v.get("layer")).and_then(Value::as_u64).filter(|id| active(session).ok().and_then(|d| d.layer(LayerId(*id))).is_some());
        if !previous.contains_key(id) && source.is_some() {
            let original = existing.ok_or("复制的文字层不存在")?;
            existing = Some(
                session
                    .execute(
                        "layer.duplicate",
                        json!({"layer":original,"inPlace":true,
                "name":format!("译文 {}", entries.len()+1)}),
                    )
                    .map_err(|e| e.to_string())?
                    .get("layer")
                    .and_then(Value::as_u64)
                    .ok_or("无法复制文字层")?,
            );
        }
        let old = prior.and_then(|v| v.get("payload")).unwrap_or(&Value::Null);
        // Sparse host edits take all other values from the current native layer.
        let value = |key: &str| incoming.get(key).or_else(|| old.get(key));
        let number = |key, fallback| value(key).and_then(Value::as_f64).unwrap_or(fallback);
        let coords = value("coords").and_then(Value::as_array).filter(|v| v.len() == 4).ok_or("无效的文本框")?;
        let at = |i: usize| coords.get(i).and_then(Value::as_f64).unwrap_or(0.0);
        let offset = |axis: &str| value("position").and_then(|pos| pos.get(axis)).and_then(Value::as_f64).unwrap_or(0.0);
        let x = at(0) + offset("x");
        let y = at(1) + offset("y");
        let w = (at(2) - at(0)).max(1.0);
        let h = (at(3) - at(1)).max(1.0);
        let prior_font = prior.and_then(|v| v.get("fontId"));
        let font_value = bubble.get("fontId").or(prior_font);
        let font_id = font_value.and_then(Value::as_str).unwrap_or("");
        let font = fonts.get(font_id).or_else(|| fonts.get("__default")).unwrap_or(&Value::Null);
        let family = font_family(font).unwrap_or("Inter");
        let text = value("translatedText").and_then(Value::as_str).unwrap_or("");
        let layer = if let Some(layer) = existing {
            layer
        } else {
            session
                .execute(
                    "type.create",
                    json!({"text":text,"box":[x,y,w,h],"font":family,
                "size":number("fontSize",24.0),"color":value("textColor").cloned().unwrap_or(json!("#000000")),
                "blockAlign":value("blockAlign").cloned().unwrap_or(json!("start")),
                "orientation":value("textDirection").cloned().unwrap_or(json!("horizontal")),
                "name":format!("译文 {}", entries.len()+1)}),
                )
                .map_err(|e| e.to_string())?
                .get("layer")
                .and_then(Value::as_u64)
                .ok_or("无法建立文字层")?
        };
        let requested = |key: &str| bubble.get("fields").and_then(Value::as_array).is_some_and(|fields| fields.iter().any(|field| field.as_str() == Some(key)));
        let changed = |key: &str| requested(key) || old.get(key) != value(key);
        if old.get("translatedText") != value("translatedText") && existing.is_some() {
            // Reuse the engine's range edit so unchanged characters keep their styles.
            let before = old.get("translatedText").and_then(Value::as_str).unwrap_or("");
            let prefix = before.chars().zip(text.chars()).take_while(|(a, b)| a == b).count();
            let (old_len, new_len) = (before.chars().count(), text.chars().count());
            let suffix = before.chars().rev().zip(text.chars().rev()).take(old_len.min(new_len) - prefix).take_while(|(a, b)| a == b).count();
            let inserted: String = text.chars().skip(prefix).take(new_len - prefix - suffix).collect();
            session.execute("type.edit", json!({"layer":layer,"replace":{"start":prefix,"end":old_len-suffix,"text":inserted}})).map_err(|e| e.to_string())?;
        }
        let rich = value("richText").filter(|v| !v.is_null());
        if (changed("richText") || existing.is_none())
            && let Some(rich) = rich
        {
            let runs = serde_json::from_value(rich.get("runs").cloned().unwrap_or(json!([]))).map_err(|e| format!("无效字符样式：{e}"))?;
            let paragraphs = serde_json::from_value(rich.get("paragraphs").cloned().unwrap_or(json!([]))).map_err(|e| format!("无效段落样式：{e}"))?;
            session
                .edit("字符样式", |doc, _| {
                    if let Some(Layer { content: LayerContent::Text(t), .. }) = doc.layer_mut(LayerId(layer)) {
                        t.runs = runs;
                        t.paragraphs = paragraphs;
                        t.sync_summary();
                        t.cache = None;
                    }
                    Ok(())
                })
                .map_err(|e| e.to_string())?;
        }
        let mut style = json!({"layer":layer});
        for (field, param) in [("fontSize", "size"), ("textColor", "color")] {
            if changed(field) && (existing.is_some() || rich.is_none()) {
                style[param] = value(field).cloned().unwrap_or(Value::Null);
            }
        }
        if existing.is_some() && changed("blockAlign") {
            style["blockAlign"] = value("blockAlign").cloned().unwrap_or(json!("start"));
        }
        if changed("inlineAlign") && (existing.is_some() || rich.is_none()) {
            style["align"] = json!(match value("inlineAlign").and_then(Value::as_str) {
                Some("start") => "left",
                Some("end") => "right",
                _ => "center",
            });
        }
        let font_changed = requested("fontId") || prior_font != font_value;
        // A document patch may restore the font ID and its exact character runs together.
        let keep_rich_faces = rich.is_some() && (existing.is_none() || requested("richText"));
        if font_changed && !keep_rich_faces {
            apply_face(&mut style, font);
        }
        if style.as_object().is_some_and(|s| s.len() > 1) {
            if let Some(size) = style.get("size").and_then(Value::as_f64) {
                // Ordinary size edits retain the spacing multiplier shown in the host UI.
                // Native type.setStyle keeps its PS-style absolute leading semantics.
                session
                    .edit("行间距", |doc, _| {
                        if let Some(Layer { content: LayerContent::Text(t), .. }) = doc.layer_mut(LayerId(layer)) {
                            t.runs = t.char_runs();
                            for run in &mut t.runs {
                                run.style.leading_pt = run.style.leading_pt.map(|leading| leading * size as f32 / run.style.size_pt.max(0.001));
                            }
                            t.cache = None;
                        }
                        Ok(())
                    })
                    .map_err(|e| e.to_string())?;
            }
            session.execute("type.setStyle", style).map_err(|e| e.to_string())?;
        }
        let geometry_changed = ["coords", "position", "rotationAngle"].iter().any(|key| changed(key)) || existing.is_none();
        if geometry_changed {
            let doc = active(session)?;
            let Some(Layer { content: LayerContent::Text(t), .. }) = doc.layer(LayerId(layer)) else { return Err("文字层不存在".into()) };
            let bounds = text_bounds(t, doc.resolution_dpi);
            let mut m = t.transform.m;
            let prior_coords = old.get("coords").and_then(Value::as_array);
            let prior_at = |i: usize, fallback: f64| prior_coords.and_then(|c| c.get(i)).and_then(Value::as_f64).unwrap_or(fallback);
            let (ox, oy) = (prior_at(0, x), prior_at(1, y));
            let (ow, oh) = ((prior_at(2, x + w) - ox).max(1.0), (prior_at(3, y + h) - oy).max(1.0));
            let resized = w != ow || h != oh;
            let angle = (number("rotationAngle", 0.0) - m[1].atan2(m[0]).to_degrees()).to_radians();
            let (sin, cos) = angle.sin_cos();
            let (a, b, c, d) = (m[0], m[1], m[2], m[3]);
            m[0] = cos * a - sin * b;
            m[1] = sin * a + cos * b;
            m[2] = cos * c - sin * d;
            m[3] = sin * c + cos * d;
            let sx = m[0].hypot(m[1]).max(0.001);
            let sy = m[2].hypot(m[3]).max(0.001);
            let mut params = json!({"layer":layer});
            let (mut lx, mut ly) = ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0);
            let original = t.transform.m;
            let cx = original[4] + original[0] * lx + original[2] * ly + x - ox + (w - ow) / 2.0;
            let cy = original[5] + original[1] * lx + original[3] * ly + y - oy + (h - oh) / 2.0;
            if resized && matches!(t.shape, photocraft_doc::text::TextShape::Box { .. }) {
                // Keep the native affine (including skew/scale). The ordinary panel only
                // changes the paragraph dimensions, angle and centre it exposes.
                let (nw, nh) = (w / sx, h / sy);
                params["box"] = json!([0, 0, nw, nh]);
                (lx, ly) = (nw / 2.0, nh / 2.0);
            } else if resized {
                m[0] *= w / ow;
                m[1] *= w / ow;
                m[2] *= h / oh;
                m[3] *= h / oh;
            }
            m[4] = cx - m[0] * lx - m[2] * ly;
            m[5] = cy - m[1] * lx - m[3] * ly;
            if !resized && angle == 0.0 {
                params["move"] = json!([x - ox, y - oy]);
            } else {
                params["transform"] = json!(m);
            }
            session.execute("type.edit", params).map_err(|e| e.to_string())?;
        }
        if changed("textDirection") || existing.is_none() {
            let command =
                if value("textDirection").and_then(Value::as_str) == Some("vertical") { "type.orientation.vertical" } else { "type.orientation.horizontal" };
            session.execute(command, json!({"layer":layer})).map_err(|e| e.to_string())?;
        }
        if changed("lineSpacing") && (existing.is_some() || rich.is_none()) {
            let spacing = number("lineSpacing", 1.0) as f32;
            session
                .edit("行间距", |doc, _| {
                    if let Some(Layer { content: LayerContent::Text(t), .. }) = doc.layer_mut(LayerId(layer)) {
                        t.runs = t.char_runs();
                        for run in &mut t.runs {
                            run.style.leading_pt = None;
                        }
                        t.paragraphs = t.paragraph_runs();
                        for paragraph in &mut t.paragraphs {
                            paragraph.style.auto_leading = spacing;
                        }
                        t.cache = None;
                    }
                    Ok(())
                })
                .map_err(|e| e.to_string())?;
        }
        if bubble["fitCanvas"] == true && !text.is_empty() {
            let outline = if value("strokeEnabled") == Some(&Value::Bool(true)) { number("strokeWidth", 1.0) } else { 0.0 };
            auto_frames.push((LayerId(layer), w * h, outline));
        }
        if ["strokeEnabled", "strokeColor", "strokeWidth"].iter().any(|key| changed(key)) {
            let enabled = value("strokeEnabled").and_then(Value::as_bool) == Some(true);
            let toggle = changed("strokeEnabled");
            let params = json!({
                "enabled": toggle.then_some(enabled),
                "size": changed("strokeWidth").then(|| number("strokeWidth", 1.0)),
                "color": value("strokeColor").filter(|_| changed("strokeColor")),
            });
            session
                .edit("描边", |doc, _| {
                    use photocraft_engine::layer_style::{effect_from_params, overlay_effect};
                    let mode = doc.mode;
                    let id = LayerId(layer);
                    let effects = &mut doc.layer_mut(id).ok_or(photocraft_engine::EngineError::NoLayer(id))?.effects;
                    // The ordinary controls expose the first stroke. The remaining effect stack has its own controls.
                    if let Some(stroke) = effects.items.iter_mut().find(|effect| matches!(effect, photocraft_doc::Effect::Stroke(_))) {
                        overlay_effect(stroke, &params);
                        if changed("strokeColor") {
                            *stroke = stroke.clone().in_mode(mode);
                        }
                    } else if enabled {
                        // Manga outlines surround the glyph. A pre-existing fine-editor
                        // stroke keeps its own position when the ordinary controls edit it.
                        let stroke = effect_from_params("stroke", &json!({"position":"outside","size":number("strokeWidth",1.0),"color":value("strokeColor")}))
                            .ok_or_else(|| photocraft_engine::EngineError::Other("无效描边".into()))?;
                        effects.items.push(stroke.in_mode(mode));
                    }
                    if toggle && enabled {
                        effects.enabled = true;
                    }
                    effects.psd_raw = None;
                    Ok(())
                })
                .map_err(|e| e.to_string())?;
        }
        let mut entry = text_entry(bubble);
        entry["layer"] = json!(layer);
        entry["fontId"] = json!(font_value);
        for key in ["strokeColor", "strokeWidth"] {
            if let Some(preference) = value(key) {
                entry["payload"][key] = preference.clone();
            }
        }
        entries.insert(id.into(), entry);
    }
    {
        for (id, entry) in &previous {
            if !entries.contains_key(id)
                && let Some(layer) = entry.get("layer").and_then(Value::as_u64)
            {
                session.execute("layer.delete", json!({"layer":layer})).map_err(|e| e.to_string())?;
            }
        }
    }
    meta["bubbles"] = Value::Object(entries);
    meta["fonts"] = fonts.clone();
    session
        .edit("页面数据", |doc, _| {
            if !auto_frames.is_empty() {
                place_auto_text(doc, &mut auto_frames);
            }
            put_metadata(doc, &meta);
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    render_pending_text(session);
    Ok(())
}

/// Rebuilds the cache of loaded or invalidated layers. Engine commands already draw their edits.
pub fn render_pending_text(session: &mut Session) {
    let layers = session
        .active()
        .map(|st| {
            st.doc
                .walk()
                .into_iter()
                .filter_map(|(_, _, layer)| match &layer.content {
                    LayerContent::Text(text) if text.cache.is_none() => {
                        Some(photocraft_engine::TypeLayerRef { doc: st.doc.id, layer: layer.id, first_snapshot: false })
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    session.refresh_type_layers(&layers);
}

// Place automatic text in its existing frame. Short labels have less room to
// move, so solve them first. A correction must clear both the page and the
// already placed ink. Manual edits never enter this pass.
fn place_auto_text(doc: &mut Document, frames: &mut [(LayerId, f64, f64)]) {
    use photocraft_doc::text::TextAlign;

    let (width, height, dpi) = (f64::from(doc.size.width), f64::from(doc.size.height), doc.resolution_dpi);
    let mut occupied: Vec<[f64; 4]> = Vec::new();
    let mut engine = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner());
    frames.sort_by(|a, b| a.1.total_cmp(&b.1));
    for &(id, _, outline) in frames.iter() {
        let Some(Layer { content: LayerContent::Text(text), .. }) = doc.layer_mut(id) else { continue };
        if text.warp.is_some() {
            continue;
        }
        let measure = |layout: &photocraft_text::TextLayout| photocraft_text::render::ink_bounds_warped(layout, &text.transform, None);
        let fits = |[x, y, right, bottom]: [f64; 4]| {
            x >= outline && y >= outline && right + outline <= width && bottom + outline <= height
                && !occupied.iter().any(|&[l, t, r, b]| l < right && r > x && t < bottom && b > y)
        };
        let layout = engine.layout(text, dpi);
        let Some(mut ink) = measure(&layout) else { continue };
        if !fits(ink) && matches!(text.block_align, BlockAlign::Start | BlockAlign::CenterCenter) {
            let penalty = wrap_penalty(&text.text, &layout);
            let runs = text.char_runs();
            let size = text.size_pt.round().max(1.0) as u32;
            let mut candidate = text.clone();
            candidate.cache = None;
            candidate.runs.clone_from(&runs);
            candidate.paragraphs = text.paragraph_runs();
            let legacy = text.block_align == BlockAlign::Start;
            let left = legacy && candidate.paragraphs.iter().all(|p| p.style.align == TextAlign::Left);
            // The new default can move as a unit without changing paragraph alignment.
            let positions = if legacy {
                [(BlockAlign::Start, false), (BlockAlign::Center, false), (BlockAlign::End, false), (BlockAlign::Start, true), (BlockAlign::Center, true)]
            } else {
                [BlockAlign::CenterCenter, BlockAlign::TopCenter, BlockAlign::BottomCenter, BlockAlign::CenterLeft, BlockAlign::CenterRight]
                    .map(|position| (position, false))
            };
            // Try alignment before reducing type. Avoid making either caption
            // unreadable just to resolve a badly overlapping detection.
            'search: for trial in ((size * 4).div_ceil(5)..=size).rev() {
                scale_runs(&mut candidate, &runs, f64::from(trial) / f64::from(size));
                for (block, center) in positions {
                    if center && !left {
                        continue;
                    }
                    candidate.block_align = block;
                    if left {
                        for paragraph in &mut candidate.paragraphs {
                            paragraph.style.align = if center { TextAlign::Center } else { TextAlign::Left };
                        }
                    }
                    let next = engine.layout(&candidate, dpi);
                    if let Some(bounds) = measure(&next)
                        && fits(bounds)
                        && wrap_penalty(&candidate.text, &next) <= penalty
                    {
                        ink = bounds;
                        *text = candidate;
                        break 'search;
                    }
                }
            }
        }
        occupied.push(ink);
    }
}

fn scale_runs(text: &mut photocraft_doc::TextLayer, original: &[photocraft_doc::text::TextRun], factor: f64) {
    // Round only the resulting size. Rounding the ratio to f32 first can
    // push an exact fit over the line break boundary.
    let scale = |value: f32| (f64::from(value) * factor) as f32;
    for (run, source) in text.runs.iter_mut().zip(original) {
        run.style.size_pt = scale(source.style.size_pt);
        run.style.leading_pt = source.style.leading_pt.map(scale);
    }
    text.sync_summary();
}

fn text_bounds(t: &photocraft_doc::TextLayer, dpi: f32) -> [f64; 4] {
    if let photocraft_doc::text::TextShape::Box { x, y, width, height } = t.shape {
        return [x as f64, y as f64, (x + width) as f64, (y + height) as f64];
    }
    photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner()).layout(t, dpi).bounds().unwrap_or([0.0, 0.0, 1.0, 1.0]).map(f64::from)
}

/// Read-only font fitting uses the renderer's shaping, wrapping and glyph bounds.
/// Scale a copy so rich runs keep their relative sizes; never change repair frames.
pub fn project_with_fits(session: &Session, limits: &HashMap<&str, u64>, minimum: u64) -> Result<Value> {
    let doc = active(session)?;
    let mut projection = project(session)?;
    let minimum = minimum.clamp(1, 1000) as u32;
    let mut engine = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner());
    let mut fitted = Vec::new();
    for bubble in projection.get("bubbles").and_then(Value::as_array).into_iter().flatten() {
        let Some(id) = bubble.get("bubbleId").and_then(Value::as_str) else { continue };
        let Some(&maximum) = limits.get(id) else { continue };
        let Some(layer) = bubble.get("layer").and_then(Value::as_u64).and_then(|id| doc.layer(LayerId(id))) else { continue };
        let LayerContent::Text(text) = &layer.content else { continue };
        if text.text.trim().is_empty() {
            continue;
        }
        let (width, height) = match text.shape {
            photocraft_doc::text::TextShape::Box { width, height, .. } => (width, height),
            _ => {
                let [x0, y0, x1, y1] = engine.layout(text, doc.resolution_dpi).bounds().unwrap_or([0.0, 0.0, 1.0, 1.0]);
                (x1 - x0, y1 - y0)
            }
        };
        let reference = bubble.pointer("/payload/fontSize").and_then(Value::as_f64).unwrap_or(1.0).max(1.0);
        let maximum = maximum.clamp(u64::from(minimum), 1000) as u32;
        let mut best = minimum;
        let mut best_penalty = (usize::MAX, usize::MAX);
        let mut lower_bound = minimum;
        let runs = text.char_runs();
        let mut candidate = text.clone();
        candidate.runs.clone_from(&runs);
        candidate.overflow_visible = true;
        // Rewrapping can make larger text fit even after a smaller size overflowed.
        for size in (minimum + 1..=maximum).rev() {
            if size < lower_bound {
                break;
            }
            scale_runs(&mut candidate, &runs, f64::from(size) / reference);
            let layout = engine.layout_lines(&candidate, doc.resolution_dpi);
            let [x0, y0, x1, y1] = layout.bounds().unwrap_or_default();
            // Line metrics can round to the frame. Actual ink must fit before rotation.
            if x1 - x0 > width + 0.5 || y1 - y0 > height + 0.5 {
                continue;
            }
            if photocraft_text::render::ink_bounds(&layout)
                .is_some_and(|[x0, y0, x1, y1]| x1 - x0 > f64::from(width) + 0.001 || y1 - y0 > f64::from(height) + 0.001)
            {
                continue;
            }
            let penalty = wrap_penalty(&text.text, &layout);
            if penalty < best_penalty {
                // Limit word fitting from the largest fit. Once words are intact,
                // measure the smaller punctuation allowance from that size.
                if penalty.0 == 0 && best_penalty.0 != 0 {
                    // A dangling symbol in unspaced dialogue is cosmetic.
                    let keep = if text.text.contains([' ', '\n']) { 80 } else { 85 };
                    lower_bound = (size * keep).div_ceil(100);
                } else if best == minimum {
                    lower_bound = (size * 2).div_ceil(3);
                }
                best = size;
                best_penalty = penalty;
            }
            if penalty == (0, 0) {
                break;
            }
        }
        fitted.push(json!({"bubbleId":id,"fontSize":best}));
    }
    projection["fontFits"] = Value::Array(fitted);
    Ok(projection)
}

// Extra wraps in explicitly broken text get the smaller punctuation budget.
// If reflow doubles the line count, treat it like a word broken in two.
fn wrap_penalty(text: &str, layout: &photocraft_text::TextLayout) -> (usize, usize) {
    if layout.lines.len() < 2 {
        return (0, 0);
    }
    let letter = |ch: char| ch.is_lowercase() || ch.is_uppercase();
    let mut breaks = (0, 0);
    if text.contains('\n') {
        let lines = text.split('\n').count();
        let extra = layout.lines.len().saturating_sub(lines);
        breaks = (usize::from(extra >= lines), usize::from(extra > 0));
    } else if !layout.vertical && !text.contains(' ') && let Some(last) = layout.lines.last() {
        // Keep a single word together within the usual word-fitting budget.
        // A natural break at a hyphen already fits.
        if text.contains(letter) && text.chars().filter(|c| c.is_alphabetic()).all(letter) {
            let split = layout.lines.iter().skip(1).any(|line| !text[..line.range.start].ends_with('-'));
            return (usize::from(split), 0);
        }
        // In unspaced scripts only penalize a trailing run of symbols.
        let (body, tail) = text.split_at(last.range.start);
        breaks.1 = usize::from(!tail.is_empty() && !tail.contains(char::is_alphanumeric)
            && body.contains(char::is_alphanumeric));
    }
    if layout.vertical || !text.contains(' ') || !text.chars().any(letter) {
        return breaks;
    }
    let word = |ch: char| letter(ch) || ch.is_ascii_digit();
    let token = |ch: char| word(ch) || ch.is_ascii_punctuation();
    for line in layout.lines.iter().skip(1) {
        let (left, right) = text.split_at(line.range.start);
        if left.ends_with(word) && right.starts_with(word) {
            breaks.0 += 1;
        } else if !left.ends_with('-') && left.ends_with(token) && right.starts_with(token) {
            breaks.1 += 1;
        }
    }
    breaks
}

fn text_id(page: &str, layer: u64) -> String {
    let hash = blake3::hash(format!("{page}:{layer}").as_bytes()).to_hex().to_string();
    format!("{}-{}-4{}-a{}-{}", &hash[..8], &hash[8..12], &hash[13..16], &hash[17..20], &hash[20..32])
}

/// Read models for the existing APIs are generated from the authoritative text layers.
pub fn project(session: &Session) -> Result<Value> {
    let doc = active(session)?;
    let meta = metadata(doc);
    let page = meta.get("pageId").and_then(Value::as_str).unwrap_or("");
    let entries = bubble_entries(&meta);
    let fonts = meta.get("fonts").and_then(Value::as_object);
    let mut bubbles = Vec::new();
    for (_, _, layer) in doc.walk() {
        let LayerContent::Text(t) = &layer.content else { continue };
        let entry = entries.get(&layer.id).copied();
        let id = entry.and_then(|e| e.get("bubbleId")).and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| text_id(page, layer.id.0));
        let mut bubble = entry.map(text_entry).unwrap_or_else(|| json!({"bubbleId":id,"fontId":fonts.and_then(|f|f.get("__defaultId")),"payload":{}}));
        let p = &mut bubble["payload"];
        p["translatedText"] = json!(t.text);
        p["blockAlign"] = json!(t.block_align);
        let runs = t.char_runs();
        let style = runs.first().map(|r| &r.style);
        if let Some(style) = style {
            p["fontSize"] = json!(style.size_pt.round().max(1.0) as u32);
            let spacing = style
                .leading_pt
                .map(|leading| leading / style.size_pt.max(0.001))
                .unwrap_or_else(|| t.paragraph_runs().first().map(|p| p.style.auto_leading).unwrap_or(1.0));
            p["lineSpacing"] = json!((spacing.max(0.01) as f64 * 1_000_000.0).round() / 1_000_000.0);
            let c = style.color.to_rgba8();
            p["textColor"] = json!(format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]));
            // Files can share a family: match the actual face, keeping old
            // family-only metadata readable until the next ordinary edit.
            let matches = |font: &Value| {
                font_family(font) == Some(&style.font_family)
                    && (font.is_string() || font.get("postscriptName").and_then(Value::as_str) == style.postscript_name.as_deref())
            };
            let current = bubble.get("fontId").and_then(Value::as_str).and_then(|id| fonts.and_then(|f| f.get(id)));
            if !current.is_some_and(matches)
                && let Some((font, _)) = fonts.and_then(|f| f.iter().find(|(k, v)| !k.starts_with("__") && matches(v)))
            {
                bubble["fontId"] = json!(font);
            }
        }
        let p = &mut bubble["payload"];
        let paragraphs = t.paragraph_runs();
        if let Some(paragraph) = paragraphs.first() {
            p["inlineAlign"] = json!(match paragraph.style.align {
                photocraft_doc::text::TextAlign::Left => "start",
                photocraft_doc::text::TextAlign::Right => "end",
                _ => "center",
            });
        }
        if let Some(photocraft_doc::Effect::Stroke(stroke)) = layer.effects.items.iter().find(|e| matches!(e, photocraft_doc::Effect::Stroke(_))) {
            p["strokeEnabled"] = json!(layer.effects.enabled && stroke.common.enabled);
            p["strokeWidth"] = json!((stroke.size as f64 * 1_000_000.0).round() / 1_000_000.0);
            if let photocraft_doc::FxPaint::Color(color) = stroke.paint {
                let c = color.to_rgba8();
                p["strokeColor"] = json!(format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]));
            }
        } else {
            p["strokeEnabled"] = json!(false);
        }
        p["richText"] = json!({"runs":runs,"paragraphs":t.paragraph_runs()});
        let bounds = text_bounds(t, doc.resolution_dpi);
        let m = t.transform.m;
        let (lx, ly) = ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0);
        let (w, h) = ((bounds[2] - bounds[0]) * m[0].hypot(m[1]), (bounds[3] - bounds[1]) * m[2].hypot(m[3]));
        let center = (m[4] + m[0] * lx + m[2] * ly, m[5] + m[1] * lx + m[3] * ly);
        let x = (center.0 - w / 2.0).round() as i64;
        let y = (center.1 - h / 2.0).round() as i64;
        p["coords"] = json!([x, y, x + (w.round() as i64).max(1), y + (h.round() as i64).max(1)]);
        p["position"] = json!({"x":0,"y":0});
        p["rotationAngle"] = json!(m[1].atan2(m[0]).to_degrees());
        p["textDirection"] = json!(if matches!(t.orientation, photocraft_doc::text::Orientation::Vertical) { "vertical" } else { "horizontal" });
        bubble["layer"] = json!(layer.id.0);
        bubbles.push(bubble);
    }
    Ok(json!({"pageId":page,"width":doc.size.width,"height":doc.size.height,"bubbles":bubbles,"userMask":meta.get("userMask")}))
}

pub fn snapshot(session: &Session) -> Result<Vec<u8>> {
    let mut doc = active(session)?.clone();
    let mut meta = metadata(&doc);
    let projection = project(session)?;
    let mut entries = serde_json::Map::new();
    for bubble in projection.get("bubbles").and_then(Value::as_array).into_iter().flatten() {
        if let Some(id) = bubble.get("bubbleId").and_then(Value::as_str) {
            entries.insert(id.into(), text_entry(bubble));
        }
    }
    meta["bubbles"] = Value::Object(entries);
    put_metadata(&mut doc, &meta);
    // Saber redraws these layers from the typed model after opening a page.
    let ids = doc.walk().into_iter().filter_map(|(_, _, layer)| matches!(layer.content, LayerContent::Text(_)).then_some(layer.id)).collect::<Vec<_>>();
    for id in ids {
        if let Some(Layer { content: LayerContent::Text(text), .. }) = doc.layer_mut(id) {
            text.cache = None;
        }
    }
    let cache = session.pcraft_cache(doc.id).ok_or("页面未打开")?;
    cache.encode(&doc, &Default::default()).map_err(|e| e.to_string())
}

pub fn png(session: &Session, background: bool) -> Result<Vec<u8>> {
    let mut doc = active(session)?.clone();
    // The page binding and other host data belong to the editable project.
    doc.metadata.text.retain(|(key, _)| key != KEY);
    if background {
        let ids = doc.walk().into_iter().filter_map(|(_, _, l)| matches!(l.content, LayerContent::Text(_)).then_some(l.id)).collect::<Vec<_>>();
        for id in ids {
            if let Some(layer) = doc.layer_mut(id) {
                layer.visible = false;
            }
        }
    }
    photocraft_io::export(&doc, "page.png", &Default::default()).map(|r| r.bytes).map_err(|e| e.to_string())
}

/// Project export uses the same editable layers and writer as the web editor.
pub fn psd(session: &Session) -> Result<Vec<u8>> {
    photocraft_io::export(active(session)?, "page.psd", &Default::default()).map(|r| r.bytes).map_err(|e| e.to_string())
}

// Only the host-owned background is flattened; other layers stay editable.
fn normalize_background(doc: &mut Document, id: LayerId) -> Result<()> {
    let layer = doc.layer(id).ok_or("页面背景图层不存在")?;
    if !matches!(layer.content, LayerContent::Raster(_)) {
        let mut solo = doc.clone();
        solo.layers = vec![layer.clone()].into();
        replace_background(doc, id, &solo)?;
    }
    let layer = doc.layer_mut(id).ok_or("页面背景图层不存在")?;
    layer.name = "修复背景".into();
    // Standard Background locks let Auto-Select start its layer marquee on the backdrop,
    // instead of falling through to a previously selected text layer.
    layer.locks.all = false;
    layer.locks.position = true;
    layer.locks.transparency = true;
    Ok(())
}

fn replace_background(doc: &mut Document, id: LayerId, pixels: &Document) -> Result<()> {
    let mut surface = photocraft_compose::flatten_to_surface(pixels, doc.pixel_format(), None);
    if let Some(previous) = doc.layer(id).and_then(Layer::surface) {
        surface.reuse_tiles_from(previous);
    }
    let mut layer = Layer::new("修复背景", LayerContent::Raster(surface));
    layer.id = id;
    layer.locks.position = true;
    layer.locks.transparency = true;
    *doc.layer_mut(id).ok_or("页面背景图层不存在")? = layer;
    Ok(())
}

/// Commit a repair into the fixed background, retaining the engine's existing undo history.
pub fn repair(session: &mut Session, bytes: &[u8]) -> Result<()> {
    let mut patch = photocraft_io::import("repair.png", bytes).map_err(|e| e.to_string())?.document;
    rgb_document(&mut patch);
    if patch.size != active(session)?.size {
        return Err("修复区域尺寸与原图不一致".into());
    }
    let background = background_id(session)?;
    session
        .edit("背景修复", move |doc, _| {
            let layer = doc.layer(background).ok_or_else(|| photocraft_engine::EngineError::Other("页面背景图层不存在".into()))?;
            let mut solo = doc.clone();
            solo.layers = vec![layer.clone()].into();
            solo.layers.extend(patch.layers);
            replace_background(doc, background, &solo).map_err(photocraft_engine::EngineError::Other)?;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn text_document(session: &Session, background: Option<LayerId>) -> Result<Document> {
    let mut doc = active(session)?.clone();
    let ids = doc
        .walk()
        .into_iter()
        .filter_map(|(_, _, layer)| {
            (Some(layer.id) != background && !matches!(layer.content, LayerContent::Text(_) | LayerContent::Group(_))).then_some(layer.id)
        })
        .collect::<Vec<_>>();
    for id in ids {
        if let Some(layer) = doc.layer_mut(id) {
            layer.visible = false;
        }
    }
    Ok(doc)
}

pub fn text_png(session: &Session) -> Result<Vec<u8>> {
    photocraft_io::export(&text_document(session, None)?, "text.png", &Default::default()).map(|r| r.bytes).map_err(|e| e.to_string())
}

/// Render a transient, scaled copy after the editable page has been saved in its source coordinates.
pub fn upscaled_png(session: &mut Session, bytes: &[u8]) -> Result<Vec<u8>> {
    let clean = photocraft_io::import("clean.png", bytes).map_err(|e| e.to_string())?.document;
    let original = active(session)?;
    if original.size.width.checked_mul(2) != Some(clean.size.width) || original.size.height.checked_mul(2) != Some(clean.size.height) {
        return Err("超分底图必须是原图尺寸的两倍".into());
    }
    let background = background_id(session)?;
    session.execute("image.imageSize", json!({"percent": 200, "resample": "nearest"})).map_err(|e| e.to_string())?;
    let mut doc = text_document(session, Some(background))?;
    // The clean image already includes the page's non-text layers.
    replace_background(&mut doc, background, &clean)?;
    photocraft_io::export(&doc, "translated.png", &Default::default()).map(|r| r.bytes).map_err(|e| e.to_string())
}

pub fn selection_png(session: &Session) -> Result<Vec<u8>> {
    let doc = active(session)?;
    let selection = doc.selection.as_ref().ok_or("请先使用选框、套索或魔棒选择要修复的区域")?;
    let length = (doc.size.width as usize).checked_mul(doc.size.height as usize).ok_or("选区尺寸过大")?;
    let mut pixels = Vec::with_capacity(length);
    for y in 0..doc.size.height {
        for x in 0..doc.size.width {
            pixels.push(if selection.sample_channel(x as i32, y as i32, 0) >= 0.5 { 255 } else { 0 });
        }
    }
    if !pixels.contains(&255) {
        return Err("当前选区为空".into());
    }
    let image =
        photocraft_codecs::Image::from_u8(doc.size.width, doc.size.height, photocraft_codecs::ChannelLayout::Gray, pixels).map_err(|e| e.to_string())?;
    photocraft_codecs::encode(&image, photocraft_codecs::Format::Png, &Default::default()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> Session {
        let mut session = Session::new();
        create(&mut session, &image_png([0, 0, 0, 0]), None, "p").unwrap();
        session
    }

    fn image_png(rgba: [u8; 4]) -> Vec<u8> {
        let image = photocraft_codecs::Image::from_u8(200, 200, photocraft_codecs::ChannelLayout::Rgba, rgba.repeat(200 * 200)).unwrap();
        photocraft_codecs::encode(&image, photocraft_codecs::Format::Png, &Default::default()).unwrap()
    }
    fn bubble() -> Value {
        json!({"bubbleId":"text-1","fontId":"font-1","payload":{
            "translatedText":"A中😀B","coords":[10,10,150,150],"fontSize":18,"textDirection":"horizontal",
            "rotationAngle":0,"position":{"x":0,"y":0},"textColor":"#000000",
            "strokeEnabled":false,"strokeWidth":2,"strokeColor":"#ffffff","lineSpacing":1,"inlineAlign":"start","blockAlign":"start"
        }})
    }
    fn fonts() -> Value {
        json!({"font-1":"Inter"})
    }

    #[test]
    fn only_auto_layout_moves_clipped_ink_and_keeps_the_frame() {
        for (auto, top, expected) in [(false, 0, "start"), (true, 0, "center"), (true, 60, "start")] {
            let mut session = session();
            let mut initial = bubble();
            initial["payload"]["coords"] = json!([25, top, 175, top + 100]);
            initial["payload"]["translatedText"] = json!("Word");
            initial["payload"]["rotationAngle"] = json!(20);
            initial["fitCanvas"] = json!(auto);
            set_bubbles(&mut session, &[initial.clone()], &fonts()).unwrap();
            let result = &project(&session).unwrap()["bubbles"][0]["payload"];
            assert_eq!(result["blockAlign"], expected);
            assert_eq!(result["coords"], initial["payload"]["coords"]);
            assert_eq!(result["fontSize"], initial["payload"]["fontSize"]);
        }
    }

    #[test]
    fn centered_auto_layout_separates_overlaps_without_realigning_lines() {
        let mut session = session();
        let mut large = bubble();
        large["payload"]["coords"] = json!([20, 20, 180, 180]);
        large["payload"]["translatedText"] = json!("Another line\nshort");
        large["payload"]["blockAlign"] = json!("center-center");
        large["fitCanvas"] = json!(true);
        let mut small = large.clone();
        small["bubbleId"] = json!("second");
        small["payload"]["coords"] = json!([65, 85, 135, 115]);
        small["payload"]["translatedText"] = json!("Name");
        set_bubbles(&mut session, &[large, small], &fonts()).unwrap();
        for b in project(&session).unwrap()["bubbles"].as_array().unwrap() {
            let p = &b["payload"];
            assert_eq!(p["inlineAlign"], "start");
            assert_eq!(p["fontSize"], 18);
            assert_eq!(p["blockAlign"], if b["bubbleId"] == "second" { "center-center" } else { "top-center" });
        }
    }

    #[test]
    fn automatic_layout_separates_the_printed_text_without_moving_the_boxes() {
        for auto in [false, true] {
            let mut session = session();
            let mut large = bubble();
            large["payload"]["coords"] = json!([15, 30, 175, 150]);
            large["payload"]["translatedText"] = json!("Another line");
            large["fitCanvas"] = json!(auto);
            let mut small = large.clone();
            small["bubbleId"] = json!("second");
            small["payload"]["coords"] = json!([15, 30, 85, 57]);
            small["payload"]["translatedText"] = json!("Name");
            set_bubbles(&mut session, &[large.clone(), small.clone()], &fonts()).unwrap();
            let result = project(&session).unwrap();
            for b in result["bubbles"].as_array().unwrap() {
                let label = b["bubbleId"] == "second";
                let original = if label { &small } else { &large };
                assert_eq!(b["payload"]["coords"], original["payload"]["coords"]);
                assert_eq!(b["payload"]["fontSize"], original["payload"]["fontSize"]);
                assert_eq!(b["payload"]["blockAlign"], if auto && !label { "center" } else { "start" });
            }
        }
    }

    #[test]
    fn horizontal_caption_can_clear_the_page_edge_along_the_reading_axis() {
        let mut session = session();
        let mut frame = bubble();
        frame["fitCanvas"] = json!(true);
        frame["payload"]["translatedText"] = json!("Tale");
        frame["payload"]["coords"] = json!([0, 50, 145, 130]);
        frame["payload"]["strokeEnabled"] = json!(true);
        frame["payload"]["strokeWidth"] = json!(4);
        set_bubbles(&mut session, &[frame.clone()], &fonts()).unwrap();
        let payload = &project(&session).unwrap()["bubbles"][0]["payload"];
        assert_eq!(payload["inlineAlign"], "center");
        assert_eq!(payload["coords"], frame["payload"]["coords"]);
        assert_eq!(payload["fontSize"], frame["payload"]["fontSize"]);
    }

    #[test]
    fn fit_preserves_words_and_explicit_lines_within_the_size_budget() {
        for (phrase, expect_smaller) in [
            ("WWWW go", true),
            ("WWWW", true),
            ("WW-WW", false),
            ("WW\nWW", false),
            ("go WWW!!", true),
            ("WWW!!", true),
            ("WWW\n!!", false),
            ("!!!!!!!!!!!!!!!!", false),
            ("WWWWWWWWWW", false),
            ("WWWW\nWW", true),
            ("WWWW\nWWWW", true),
            ("WWWWWWWWWWWW\nWW", false),
        ] {
            let mut session = session();
            let mut initial = bubble();
            initial["payload"]["coords"] = json!([10, 10, 110, 195]);
            initial["payload"]["translatedText"] = json!(phrase);
            set_bubbles(&mut session, &[initial], &fonts()).unwrap();
            let result = project_with_fits(&session, &HashMap::from([("text-1", 30)]), 1).unwrap();
            let size = result["fontFits"][0]["fontSize"].as_u64().unwrap();
            assert!((20..=30).contains(&size));
            assert_eq!(size < 30, expect_smaller, "{phrase}: {size}px");
        }
    }

    #[test]
    fn punctuation_stays_with_a_word_after_fitting_a_narrow_frame() {
        let mut session = session();
        let mut initial = bubble();
        initial["payload"]["coords"] = json!([10, 10, 70, 105]);
        initial["payload"]["translatedText"] = json!("Two words?");
        set_bubbles(&mut session, &[initial], &fonts()).unwrap();
        let fit = |limit| {
            let result = project_with_fits(&session, &HashMap::from([("text-1", limit)]), 1).unwrap();
            result["fontFits"][0]["fontSize"].as_u64().unwrap()
        };
        // At 20 px only the question mark wraps. Starting with a larger
        // search must not strand it after the word itself fits.
        let with_punctuation = fit(20);
        assert!(with_punctuation < 20);
        assert_eq!(fit(36), with_punctuation);
    }

    #[test]
    fn indexed_pages_keep_their_pixels_and_accept_text() {
        let pixels: Vec<_> = (0..200 * 200).map(|i| (i % 3) as u8).collect();
        let palette = [[22, 65, 104], [255, 253, 231], [0, 0, 0]];
        let source = photocraft_codecs::encode_png_indexed(200, 200, &pixels, &palette, Some(2), None, None).unwrap();
        let mut session = Session::new();
        create(&mut session, &source, None, "p").unwrap();
        let doc = active(&session).unwrap();
        assert_eq!(doc.mode, ColorMode::Rgb);
        assert!(doc.color_table.is_none() && doc.color_indices.is_none());
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        let mut reopened = Session::new();
        open(&mut reopened, &snapshot(&session).unwrap(), "p").unwrap();
        assert_eq!(project(&reopened).unwrap()["bubbles"][0]["bubbleId"], "text-1");
        let original = photocraft_codecs::decode(&source).unwrap();
        let restored = photocraft_codecs::decode(&png(&reopened, true).unwrap()).unwrap();
        assert_eq!(original.to_rgba8(), restored.to_rgba8());
    }

    #[test]
    fn old_projects_keep_only_imported_psd_templates() {
        for imported in [false, true] {
            let mut session = session();
            set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
            let projection = project(&session).unwrap();
            let id = LayerId(projection["bubbles"][0]["layer"].as_u64().unwrap());
            session
                .edit("legacy fixture", |doc, _| {
                    let layer = doc.layer_mut(id).unwrap();
                    let LayerContent::Text(text) = &mut layer.content else { panic!("text layer") };
                    assert!(text.psd_raw.is_none(), "new native edits do not maintain a PSD copy");
                    let tysh = std::sync::Arc::new(photocraft_text::psd::build_tysh(text, 72.0, None).unwrap());
                    if imported {
                        layer.psd_blocks.push((*b"TySh", tysh.clone()));
                    }
                    text.psd_raw = Some(tysh);
                    Ok(())
                })
                .unwrap();
            let legacy = snapshot(&session).unwrap();
            let before = png(&session, false).unwrap();
            open(&mut session, &legacy, "p").unwrap();
            assert_eq!(project(&session).unwrap(), projection);
            let LayerContent::Text(text) = &active(&session).unwrap().layer(id).unwrap().content else { panic!("text layer") };
            assert_eq!(text.psd_raw.is_some(), imported);
            assert!(text.cache.is_none());
            render_pending_text(&mut session);
            let drawn = session.active().unwrap().revision;
            render_pending_text(&mut session);
            assert_eq!(session.active().unwrap().revision, drawn);
            assert_eq!(png(&session, false).unwrap(), before);
            assert!(psd(&session).unwrap().starts_with(b"8BPS"));
        }
    }

    #[test]
    fn auto_size_rejects_fractional_ink_overflow_before_rotation() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../src/backend_v2/resources/fonts/思源黑体SourceHanSansK-Bold.TTF");
        let font = register_font(std::fs::read(path).unwrap()).unwrap();
        let mut session = session();
        let mut frame = bubble();
        frame["payload"]["translatedText"] = json!("A|B");
        frame["payload"]["fontSize"] = json!(54);
        frame["payload"]["rotationAngle"] = json!(6);
        // At 54 px the bar occupies just over 61 px. A rounded measurement hides the overhang.
        for (height, expected) in [(61, 53), (62, 54)] {
            frame["payload"]["coords"] = json!([10, 10, 167, 10 + height]);
            set_bubbles(&mut session, &[frame.clone()], &json!({"font-1":font})).unwrap();
            let fit = project_with_fits(&session, &HashMap::from([("text-1", 54)]), 1).unwrap();
            assert_eq!(fit["fontFits"][0]["fontSize"], expected);
        }
    }

    #[test]
    fn font_fit_measures_rich_runs_without_changing_the_document_or_frame() {
        for direction in ["horizontal", "vertical"] {
            let mut session = session();
            let mut initial = bubble();
            initial["payload"]["coords"] = json!([10, 10, 110, 110]);
            initial["payload"]["translatedText"] = json!("WW\nWW");
            initial["payload"]["textDirection"] = json!(direction);
            initial["payload"]["richText"] = json!({"runs":[
                {"len":2,"style":{"font_family":"Inter","size_pt":18,"leading_pt":27,"horizontal_scale":4,"tracking":250}},
                {"len":3,"style":{"font_family":"Inter","size_pt":36,"leading_pt":72,"horizontal_scale":2,"vertical_scale":2}}
            ],"paragraphs":[]});
            set_bubbles(&mut session, &[initial], &fonts()).unwrap();
            let before = snapshot(&session).unwrap();
            let result = project_with_fits(&session, &HashMap::from([("text-1", 80)]), 1).unwrap();
            assert_eq!(snapshot(&session).unwrap(), before, "measurement is read-only");
            assert_eq!(result["bubbles"], project(&session).unwrap()["bubbles"]);
            let size = result["fontFits"][0]["fontSize"].as_f64().unwrap();
            assert!(size < 30.0, "wide/tall runs cannot be sized by character count");
            let mut projected = result["bubbles"][0].clone();
            let frame = projected["payload"]["coords"].clone();
            let factor = size / projected["payload"]["fontSize"].as_f64().unwrap();
            for run in projected["payload"]["richText"]["runs"].as_array_mut().unwrap() {
                run["style"]["size_pt"] = json!(run["style"]["size_pt"].as_f64().unwrap() * factor);
                run["style"]["leading_pt"] = json!(run["style"]["leading_pt"].as_f64().unwrap() * factor);
            }
            set_bubbles(&mut session, &[projected], &fonts()).unwrap();
            let projected = project(&session).unwrap();
            assert_eq!(projected["bubbles"][0]["payload"]["coords"], frame);
            let layer = projected["bubbles"][0]["layer"].as_u64().unwrap();
            let doc = active(&session).unwrap();
            let LayerContent::Text(text) = &doc.layer(LayerId(layer)).unwrap().content else { panic!("text") };
            let layout = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner()).layout(text, doc.resolution_dpi);
            let logical = layout.bounds().unwrap();
            let [x0, y0, x1, y1] = photocraft_text::render::ink_bounds(&layout).unwrap();
            assert!(f64::from(logical[2] - logical[0]).max(x1 - x0) <= 100.5);
            assert!(f64::from(logical[3] - logical[1]).max(y1 - y0) <= 100.5);
            assert_eq!(text.char_runs()[1].style.size_pt / text.char_runs()[0].style.size_pt, 2.0);
            for (run, ratio) in text.char_runs().iter().zip([1.5, 2.0]) {
                assert!((run.style.leading_pt.unwrap() / run.style.size_pt - ratio).abs() < 0.00001);
            }
        }
    }

    #[test]
    fn ordinary_reflow_keeps_block_alignment_in_local_text_space() {
        for direction in ["horizontal", "vertical"] {
            for align in ["center", "end"] {
                for field in ["fontSize", "lineSpacing", "coords", "textDirection", "translatedText"] {
                    let mut session = session();
                    let mut initial = bubble();
                    initial["payload"]["coords"] = json!([10, 10, 170, 150]);
                    initial["payload"]["translatedText"] = json!("AB\nCD");
                    initial["payload"]["textDirection"] = json!(direction);
                    initial["payload"]["blockAlign"] = json!(align);
                    set_bubbles(&mut session, &[initial], &fonts()).unwrap();
                    let layer = project(&session).unwrap()["bubbles"][0]["layer"].as_u64().unwrap();
                    session.execute("type.edit", json!({"layer":layer,"transform":[1.5,0,0,1.5,10,10]})).unwrap();
                    let mut changed = project(&session).unwrap()["bubbles"][0].clone();
                    changed["payload"][field] = match field {
                        "fontSize" => json!(30),
                        "lineSpacing" => json!(1.8),
                        "coords" => json!([10, 10, 280, 250]),
                        "textDirection" => json!(if direction == "horizontal" { "vertical" } else { "horizontal" }),
                        _ => json!("XY\nZZ\nEF"),
                    };
                    set_bubbles(&mut session, &[changed], &fonts()).unwrap();
                    let doc = active(&session).unwrap();
                    let LayerContent::Text(text) = &doc.layer(LayerId(layer)).unwrap().content else { panic!("text") };
                    let layout = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner()).layout(text, doc.resolution_dpi);
                    let bounds = layout.line_bounds().unwrap();
                    let photocraft_doc::text::TextShape::Box { x, y, width, height } = text.shape else { panic!("box") };
                    let extent = if layout.vertical { width } else { height };
                    let origin = if layout.vertical { -(x + width) } else { y };
                    if align == "center" {
                        let ink = photocraft_text::render::ink_rect(&layout, &Default::default());
                        let center = if layout.vertical { -(ink.x0 + ink.x1) } else { ink.y0 + ink.y1 } as f32 * 0.5;
                        assert!((center - (origin + extent * 0.5)).abs() <= 0.51, "{direction}/{align}/{field}: {ink:?}");
                    } else {
                        // A glyph can overhang its line. The outermost edge must still meet the frame.
                        let [left, _, _, bottom] = photocraft_text::render::ink_bounds(&layout).unwrap();
                        let ink_end = if layout.vertical { -left } else { bottom } as f32;
                        assert!((bounds[3].max(ink_end) - origin - extent).abs() < 0.001, "{direction}/{align}/{field}: {bounds:?}, ink ends at {ink_end}");
                    }
                    assert!(
                        text.paragraph_runs().iter().all(|p| p.style.space_before_pt == 0.0),
                        "{direction}/{align}/{field}: block alignment must not become paragraph spacing"
                    );
                }
            }
        }
    }

    #[test]
    fn ordinary_line_spacing_tracks_scaled_columns() {
        let mut session = session();
        let mut initial = bubble();
        initial["payload"]["translatedText"] = json!("1\n2");
        initial["payload"]["coords"] = json!([10, 10, 170, 150]);
        initial["payload"]["textDirection"] = json!("vertical");
        initial["payload"]["lineSpacing"] = json!(1);
        initial["payload"]["fontSize"] = json!(40);
        set_bubbles(&mut session, &[initial], &fonts()).unwrap();
        let layer = project(&session).unwrap()["bubbles"][0]["layer"].as_u64().unwrap();
        session.execute("type.setStyle", json!({"layer":layer,"horizontalScale":150})).unwrap();
        let doc = active(&session).unwrap();
        let LayerContent::Text(text) = &doc.layer(LayerId(layer)).unwrap().content else { panic!("text") };
        let layout = photocraft_text::shared().lock().unwrap_or_else(|e| e.into_inner()).layout(text, doc.resolution_dpi);
        assert_eq!(layout.lines.len(), 2);
        assert!((layout.lines[1].baseline - layout.lines[0].baseline - 60.0).abs() < 0.01);
        assert_eq!(project(&session).unwrap()["bubbles"][0]["payload"]["lineSpacing"], json!(1.0));
    }

    #[test]
    fn ordinary_size_edits_keep_spacing_relative_while_native_edits_keep_fixed_leading() {
        for direction in ["horizontal", "vertical"] {
            let mut session = session();
            let mut initial = bubble();
            initial["payload"]["textDirection"] = json!(direction);
            set_bubbles(&mut session, &[initial], &fonts()).unwrap();
            let layer = project(&session).unwrap()["bubbles"][0]["layer"].as_u64().unwrap();
            session.execute("type.setStyle", json!({"layer":layer,"leading":60,"size":32})).unwrap();
            assert_eq!(project(&session).unwrap()["bubbles"][0]["payload"]["richText"]["runs"][0]["style"]["leading_pt"], json!(60.0));
            let mut updated = project(&session).unwrap()["bubbles"][0].clone();
            updated["payload"]["fontSize"] = json!(48);
            updated["fields"] = json!(["fontSize"]);
            set_bubbles(&mut session, &[updated], &fonts()).unwrap();
            let projected = project(&session).unwrap();
            let payload = &projected["bubbles"][0]["payload"];
            assert_eq!(payload["richText"]["runs"][0]["style"]["leading_pt"], json!(90.0));
            assert_eq!(payload["lineSpacing"], json!(1.875));
            let bytes = snapshot(&session).unwrap();
            open(&mut session, &bytes, "p").unwrap();
            assert_eq!(project(&session).unwrap()["bubbles"], projected["bubbles"]);
            let mut updated = projected["bubbles"][0].clone();
            updated["payload"]["lineSpacing"] = json!(1.4);
            updated["fields"] = json!(["lineSpacing"]);
            set_bubbles(&mut session, &[updated], &fonts()).unwrap();
            let result = project(&session).unwrap();
            assert!(result["bubbles"][0]["payload"]["richText"]["runs"][0]["style"]["leading_pt"].is_null());
            let relative = result["bubbles"][0]["payload"]["richText"]["paragraphs"][0]["style"]["auto_leading"].as_f64().unwrap();
            assert!((relative - 1.4).abs() < 0.00001);
        }
    }

    #[test]
    fn host_replacements_share_pixels_and_keep_undo_redo() {
        let mut session = session();
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        session
            .edit("pixels", |doc, _| {
                for id in doc.walk().iter().map(|(_, _, layer)| layer.id).collect::<Vec<_>>() {
                    if let Some(Layer { content: LayerContent::Raster(surface), .. }) = doc.layer_mut(id) {
                        surface.write_pixel(10, 10, &[1.0, 0.0, 0.0, 1.0]);
                    }
                }
                Ok(())
            })
            .unwrap();
        session.active_mut().unwrap().history.clear();
        let before = project(&session).unwrap();
        for index in 0..60 {
            let bytes = snapshot(&session).unwrap();
            let mut imported = Session::new();
            open(&mut imported, &bytes, "p").unwrap();
            render_pending_text(&mut imported);
            let mut updated = imported.active().unwrap().doc.as_ref().clone();
            let mut meta = metadata(&updated);
            meta["hostRevision"] = json!(index);
            put_metadata(&mut updated, &meta);
            session
                .edit("host replace", move |doc, _| {
                    reuse_pixels(&mut updated, doc);
                    *doc = updated;
                    Ok(())
                })
                .unwrap();
            let st = session.active().unwrap();
            assert_eq!(st.history.unique_bytes(&st.doc), 0, "unchanged source pixels must not accumulate");
        }
        session.execute("edit.undo", json!({})).unwrap();
        assert_eq!(metadata(&session.active().unwrap().doc)["hostRevision"], 58);
        session.execute("edit.redo", json!({})).unwrap();
        assert_eq!(metadata(&session.active().unwrap().doc)["hostRevision"], 59);
        assert_eq!(project(&session).unwrap(), before);
    }

    #[test]
    fn unicode_runs_survive_native_roundtrip_and_ordinary_edits() {
        let mut session = session();
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        let layer = project(&session).unwrap()["bubbles"][0]["layer"].as_u64().unwrap();
        session.execute("type.setStyle", json!({"layer":layer,"range":[1,3],"size":36,"color":"#ff0000"})).unwrap();
        let before = project(&session).unwrap();
        let bytes = snapshot(&session).unwrap();
        let mut reopened = Session::new();
        open(&mut reopened, &bytes, "p").unwrap();
        assert_eq!(before, project(&reopened).unwrap());
        let mut values = before["bubbles"].as_array().unwrap().clone();
        values[0]["payload"]["coords"] = json!([20, 20, 160, 160]);
        set_bubbles(&mut reopened, &values, &fonts()).unwrap();
        let moved = project(&reopened).unwrap();
        assert_eq!(before["bubbles"][0]["payload"]["richText"], moved["bubbles"][0]["payload"]["richText"]);
        values = moved["bubbles"].as_array().unwrap().clone();
        values[0]["payload"]["fontSize"] = json!(24);
        set_bubbles(&mut reopened, &values, &fonts()).unwrap();
        let after = project(&reopened).unwrap();
        let runs = after["bubbles"][0]["payload"]["richText"]["runs"].as_array().unwrap();
        assert_eq!(runs.iter().map(|r| r["len"].as_u64().unwrap()).sum::<u64>(), 9);
        assert!(runs.iter().all(|r| r["style"]["size_pt"] == 24.0));
        assert_eq!(after["bubbles"][0]["payload"]["lineSpacing"], moved["bubbles"][0]["payload"]["lineSpacing"]);
        assert!(runs.iter().any(|r| r["style"]["color"] != runs[0]["style"]["color"]));
        reopened.execute("edit.undo", json!({})).unwrap();
        assert_eq!(moved, project(&reopened).unwrap(), "an ordinary action is one history step");
    }

    #[test]
    fn failed_mutation_keeps_the_entire_document() {
        let mut session = session();
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        let before = project(&session).unwrap();
        let mut invalid = bubble();
        invalid["payload"]["coords"] = json!([0]);
        assert!(set_bubbles(&mut session, &[invalid], &fonts()).is_err());
        assert_eq!(before, project(&session).unwrap());
        let bytes = snapshot(&session).unwrap();
        assert!(open(&mut session, &bytes, "another-page").is_err());
    }

    #[test]
    fn explicit_box_style_updates_every_character_when_the_summary_already_matches() {
        let mut session = session();
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        let layer = project(&session).unwrap()["bubbles"][0]["layer"].as_u64().unwrap();
        session.execute("type.setStyle", json!({"layer":layer,"range":[1,3],"size":36,"color":"#ff0000"})).unwrap();
        let mut values = project(&session).unwrap()["bubbles"].as_array().unwrap().clone();
        assert_eq!(values[0]["payload"]["fontSize"], 18);
        values[0]["fields"] = json!(["fontSize"]);
        set_bubbles(&mut session, &values, &fonts()).unwrap();
        let projected = project(&session).unwrap();
        let runs = projected["bubbles"][0]["payload"]["richText"]["runs"].as_array().unwrap();
        assert!(runs.iter().all(|run| run["style"]["size_pt"] == 18.0));
        assert!(runs.iter().any(|run| run["style"]["color"] != runs[0]["style"]["color"]));
    }

    #[test]
    fn snapshots_keep_text_in_native_layers_and_not_in_host_metadata() {
        let mut session = session();
        let mut value = bubble();
        value["payload"]["originalText"] = json!("database business data");
        set_bubbles(&mut session, &[value], &fonts()).unwrap();
        let before = png(&session, false).unwrap();
        let bytes = snapshot(&session).unwrap();
        let stored = photocraft_io::import("page.pcraft", &bytes).unwrap().document;
        let text = stored
            .walk()
            .into_iter()
            .find_map(|(_, _, layer)| match &layer.content {
                LayerContent::Text(text) => Some(text),
                _ => None,
            })
            .expect("saved text layer");
        assert!(text.cache.is_none(), "saved pages must not contain derived text pixels");
        assert_eq!(png(&session, false).unwrap(), before, "saving must keep the active canvas cache");
        let mut reopened = Session::new();
        open(&mut reopened, &bytes, "p").unwrap();
        let meta = metadata(active(&reopened).unwrap());
        let payload = &meta["bubbles"]["text-1"]["payload"];
        assert!(payload.get("translatedText").is_none());
        assert!(payload.get("richText").is_none());
        assert!(payload.get("blockAlign").is_none());
        assert!(payload.get("originalText").is_none());
        assert_eq!(project(&reopened).unwrap()["bubbles"][0]["payload"]["translatedText"], "A中😀B");
        render_pending_text(&mut reopened);
        assert_eq!(png(&reopened, false).unwrap(), before);
        let flat = photocraft_io::import("page.png", &before).unwrap().document;
        assert!(!flat.metadata.text.iter().any(|(key, _)| key == KEY));
    }

    #[test]
    fn ordinary_block_alignment_keeps_native_paragraph_spacing() {
        let mut session = session();
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        let layer = project(&session).unwrap()["bubbles"][0]["layer"].as_u64().unwrap();
        session.execute("type.setStyle", json!({"layer":layer,"spaceBefore":14})).unwrap();
        let mut updated = project(&session).unwrap()["bubbles"][0].clone();
        updated["payload"]["blockAlign"] = json!("center");
        set_bubbles(&mut session, &[updated], &fonts()).unwrap();
        let saved = project(&session).unwrap();
        let payload = &saved["bubbles"][0]["payload"];
        assert_eq!(payload["blockAlign"], "center");
        assert_eq!(payload["richText"]["paragraphs"][0]["style"]["space_before_pt"], 14.0);
        let mut reopened = Session::new();
        open(&mut reopened, &snapshot(&session).unwrap(), "p").unwrap();
        assert_eq!(project(&reopened).unwrap(), saved);
    }

    #[test]
    fn old_host_block_alignment_moves_into_native_text_without_moving_its_frame() {
        let mut session = session();
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        let mut doc = active(&session).unwrap().clone();
        let mut meta = metadata(&doc);
        let layer = LayerId(meta["bubbles"]["text-1"]["layer"].as_u64().unwrap());
        meta["bubbles"]["text-1"]["payload"]["blockAlign"] = json!("center");
        put_metadata(&mut doc, &meta);
        let LayerContent::Text(text) = &mut doc.layer_mut(layer).unwrap().content else { panic!("text") };
        let frame = (text.shape.clone(), text.transform);
        photocraft_engine::type_cmds::style_paragraphs(text, 0, 0, &|style| style.space_before_pt = 42.0);
        let (bytes, _) = photocraft_format::PcraftWriter::default().save_zip(&doc, &Default::default()).unwrap();
        let mut reopened = Session::new();
        open(&mut reopened, &bytes, "p").unwrap();
        let LayerContent::Text(text) = &active(&reopened).unwrap().layer(layer).unwrap().content else { panic!("text") };
        assert_eq!((text.shape.clone(), text.transform), frame);
        assert_eq!(text.block_align, photocraft_doc::text::BlockAlign::Center);
        assert_eq!(text.paragraph_runs()[0].style.space_before_pt, 0.0);
        let saved = snapshot(&reopened).unwrap();
        let mut final_session = Session::new();
        open(&mut final_session, &saved, "p").unwrap();
        assert_eq!(project(&final_session).unwrap()["bubbles"][0]["payload"]["blockAlign"], "center");
        assert!(metadata(active(&final_session).unwrap())["bubbles"]["text-1"]["payload"].get("blockAlign").is_none());
    }

    #[test]
    fn projection_keeps_selected_font_file_when_families_overlap() {
        let fonts = json!({"font-a":"Inter","font-z":"Inter","font-other":"Other"});
        for selected in ["font-a", "font-z"] {
            let mut session = session();
            let mut value = bubble();
            value["fontId"] = json!(selected);
            set_bubbles(&mut session, &[value], &fonts).unwrap();
            let projected = project(&session).unwrap();
            assert_eq!(projected["bubbles"][0]["fontId"], selected);
            let bytes = snapshot(&session).unwrap();
            let mut reopened = Session::new();
            open(&mut reopened, &bytes, "p").unwrap();
            let mut values = projected["bubbles"].as_array().unwrap().clone();
            values[0]["payload"]["strokeWidth"] = json!(3);
            set_bubbles(&mut reopened, &values, &fonts).unwrap();
            assert_eq!(project(&reopened).unwrap()["bubbles"][0]["fontId"], selected);
            let layer = projected["bubbles"][0]["layer"].as_u64().unwrap();
            reopened.execute("type.setStyle", json!({"layer":layer,"font":"Other"})).unwrap();
            assert_eq!(project(&reopened).unwrap()["bubbles"][0]["fontId"], "font-other");
        }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn file_backed_catalog_preserves_metadata_and_rejects_invalid_files() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let path = root.join("../../assets/fonts/Inter-Regular.ttf");
        let catalog = register_font_paths(&[&json!({"id":"a","path":path}), &json!({"id":"b","path":path})]).unwrap();
        assert_eq!(catalog["a"], catalog["b"]);
        assert_eq!(catalog["a"], register_font(photocraft_text::fonts::INTER_REGULAR.to_vec()).unwrap());
        for invalid in [json!({"id":"missing-path"}), json!({"id":"directory","path":root}), json!({"id":"invalid","path":root.join("Cargo.toml")})] {
            assert!(register_font_paths(&[&invalid]).is_err());
        }
    }

    #[test]
    fn choosing_a_served_family_keeps_the_face_when_the_file_arrives_after_the_edit() {
        let mut app = session();
        set_bubbles(&mut app, &[bubble()], &fonts()).unwrap();
        let layer = project(&app).unwrap()["bubbles"][0]["layer"].clone();
        let entry = |name: &str| json!({"style": {"font_family":"Served", "font_style":name, "postscript_name":format!("Served-{name}"), "weight":400}});
        set_served_fonts(&[entry("Thin"), entry("Regular")]).unwrap();
        app.execute("type.setStyle", json!({"layer": layer, "font":"Served"})).unwrap();
        let bytes = snapshot(&app).unwrap();
        let mut reopened = Session::new();
        open(&mut reopened, &bytes, "p").unwrap();
        set_fonts(
            &mut reopened,
            &json!({
                "regular":{"family":"Served", "postscriptName":"Served-Regular"},
                "thin":{"family":"Served", "postscriptName":"Served-Thin"}
            }),
        )
        .unwrap();
        let after = project(&reopened).unwrap();
        let item = &after["bubbles"][0];
        assert_eq!(item["fontId"], "regular");
        assert_eq!(item.pointer("/payload/richText/runs/0/style/postscript_name").unwrap(), "Served-Regular");
    }

    #[test]
    fn font_file_selection_sets_the_exact_face_and_projects_native_changes() {
        let regular = register_font(photocraft_text::fonts::INTER_REGULAR.to_vec()).unwrap();
        let bold = register_font(photocraft_text::fonts::INTER_SEMIBOLD.to_vec()).unwrap();
        assert_eq!(regular["postscriptName"], "Inter-Regular");
        assert_eq!(bold["postscriptName"], "Inter-SemiBold");
        assert_eq!(bold["weight"], 600.0);
        assert!(register_font(vec![0; 16]).is_err());
        let fonts = json!({"regular":regular,"bold":bold});
        let mut session = session();
        let mut value = bubble();
        value["fontId"] = json!("regular");
        set_bubbles(&mut session, &[value], &fonts).unwrap();
        let mut values = project(&session).unwrap()["bubbles"].as_array().unwrap().clone();
        values[0]["fontId"] = json!("bold");
        set_bubbles(&mut session, &values, &fonts).unwrap();
        let projected = project(&session).unwrap();
        assert_eq!(projected["bubbles"][0]["fontId"], "bold");
        let style = &projected["bubbles"][0]["payload"]["richText"]["runs"][0]["style"];
        assert_eq!(style["postscript_name"], "Inter-SemiBold");
        assert_eq!(style["weight"], 600);
        let layer = projected["bubbles"][0]["layer"].as_u64().unwrap();
        session.execute("type.setStyle", json!({"layer":layer,"weight":400})).unwrap();
        assert_eq!(project(&session).unwrap()["bubbles"][0]["fontId"], "regular");
        let bytes = snapshot(&session).unwrap();
        let mut reopened = Session::new();
        open(&mut reopened, &bytes, "p").unwrap();
        assert_eq!(project(&reopened).unwrap()["bubbles"][0]["fontId"], "regular");
    }

    #[test]
    fn background_repair_stays_below_grouped_type_layers() {
        let mut session = session();
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        session
            .edit("文字组", |doc, _| {
                let text = std::mem::take(&mut *doc.layers);
                doc.layers.push(Layer::group("译文", text));
                Ok(())
            })
            .unwrap();
        let before = png(&session, false).unwrap();
        let patch = photocraft_codecs::Image::from_u8(200, 200, photocraft_codecs::ChannelLayout::Rgba, vec![255; 200 * 200 * 4]).unwrap();
        let patch_png = photocraft_codecs::encode(&patch, photocraft_codecs::Format::Png, &Default::default()).unwrap();
        repair(&mut session, &patch_png).unwrap();
        let doc = active(&session).unwrap();
        assert!(matches!(doc.layers.last().unwrap().content, LayerContent::Group(_)));
        let background = LayerId(metadata(doc)["background"].as_u64().unwrap());
        assert!(matches!(doc.layer(background).unwrap().content, LayerContent::Raster(_)));
        assert!(doc.layer(background).unwrap().locks.position);
        session.execute("edit.undo", json!({})).unwrap();
        assert_eq!(active(&session).unwrap().layers.len(), 1);
        assert_eq!(png(&session, false).unwrap(), before);
    }

    #[test]
    fn repeated_repairs_update_one_background_with_undo_and_keep_other_layers() {
        let mut session = Session::new();
        create(&mut session, &image_png([30, 60, 90, 255]), None, "p").unwrap();
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        let text = project(&session).unwrap()["bubbles"].clone();
        let mut user = photocraft_io::import("draw.png", &image_png([0, 0, 0, 0])).unwrap().document.layers.remove(0);
        user.name = "手绘".into();
        let user_id = user.id;
        session
            .edit("手绘图层", |doc, _| {
                doc.layers.push(user);
                Ok(())
            })
            .unwrap();
        let background = LayerId(metadata(active(&session).unwrap())["background"].as_u64().unwrap());
        let mut pixels = [0_u8; 4].repeat(200 * 200);
        for y in 150..170 {
            for x in 150..170 {
                pixels[(y * 200 + x) * 4..(y * 200 + x + 1) * 4].copy_from_slice(&[200, 100, 50, 255]);
            }
        }
        let image = photocraft_codecs::Image::from_u8(200, 200, photocraft_codecs::ChannelLayout::Rgba, pixels).unwrap();
        let patch = photocraft_codecs::encode(&image, photocraft_codecs::Format::Png, &Default::default()).unwrap();
        for bytes in [&patch, &image_png([30, 60, 90, 255]), &patch] {
            let before = png(&session, true).unwrap();
            repair(&mut session, bytes).unwrap();
            let after = png(&session, true).unwrap();
            let doc = active(&session).unwrap();
            assert_eq!(doc.layers.len(), 3, "repairs must not create user-visible layers");
            assert_eq!(doc.layer(user_id).unwrap().name, "手绘");
            assert_eq!(project(&session).unwrap()["bubbles"], text);
            assert!(doc.layer(background).unwrap().locks.position);
            let surface = doc.layer(background).unwrap().surface().unwrap();
            assert!((surface.sample_channel(1, 1, 0) - 30.0 / 255.0).abs() < 0.001, "pixels outside a local patch stay unchanged");
            session.execute("edit.undo", json!({})).unwrap();
            assert_eq!(png(&session, true).unwrap(), before);
            session.execute("edit.redo", json!({})).unwrap();
            assert_eq!(png(&session, true).unwrap(), after);
            let mut reopened = Session::new();
            open(&mut reopened, &snapshot(&session).unwrap(), "p").unwrap();
            assert_eq!(png(&reopened, true).unwrap(), after, "a cached snapshot must contain the latest repair");
        }
        assert!(session.execute("layer.translate", json!({"layer":background.0,"dx":20,"dy":10})).is_err());
        let picked = session.execute("layer.pickAt", json!({"x":1,"y":1,"target":"group"})).unwrap();
        assert_eq!(picked["layer"], json!(background.0), "the standard Background is picked but cannot move");
        repair(&mut session, &image_png([120, 130, 140, 255])).unwrap();
        assert_eq!(active(&session).unwrap().layers.len(), 3);
        let surface = active(&session).unwrap().layer(background).unwrap().surface().unwrap();
        assert!((surface.sample_channel(160, 160, 0) - 120.0 / 255.0).abs() < 0.001, "a whole-page result replaces previous repair pixels");
    }

    #[test]
    fn deleting_the_repair_layer_never_commits_an_unsaveable_page() {
        let mut s = session();
        set_bubbles(&mut s, &[bubble()], &fonts()).unwrap();
        for _ in 0..2 {
            let id = background_id(&s).unwrap();
            let before = active(&s).unwrap().clone();
            let revision = s.active().unwrap().revision;
            assert!(s.execute("layer.delete", json!({"layer": id.0})).unwrap_err().to_string().contains("修复背景"));
            assert_eq!(active(&s).unwrap(), &before);
            assert_eq!(s.active().unwrap().revision, revision);
            let bytes = snapshot(&s).unwrap();
            open(&mut s, &bytes, "p").unwrap();
        }
        let text = project(&s).unwrap()["bubbles"][0]["layer"].clone();
        s.execute("layer.delete", json!({"layer": text})).unwrap();
        assert_eq!(project(&s).unwrap()["bubbles"], json!([]));
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(project(&s).unwrap()["bubbles"][0]["layer"], text);
    }

    #[test]
    fn legacy_background_group_opens_as_one_locked_layer_without_changing_pixels_or_text() {
        let mut session = session();
        set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
        let background = LayerId(metadata(active(&session).unwrap())["background"].as_u64().unwrap());
        session
            .edit("旧背景", |doc, _| {
                let mut source = photocraft_io::import("source.png", &image_png([30, 60, 90, 255])).unwrap().document.layers.remove(0);
                source.name = "原图".into();
                source.locks.all = true;
                let mut patch = photocraft_io::import("patch.png", &image_png([100, 110, 120, 255])).unwrap().document.layers.remove(0);
                patch.name = "背景修复".into();
                let mut group = Layer::group("背景", vec![source, patch]);
                group.id = background;
                *doc.layer_mut(background).unwrap() = group;
                Ok(())
            })
            .unwrap();
        let before = png(&session, false).unwrap();
        let text = project(&session).unwrap()["bubbles"].clone();
        let mut reopened = Session::new();
        open(&mut reopened, &snapshot(&session).unwrap(), "p").unwrap();
        render_pending_text(&mut reopened);
        assert_eq!(png(&reopened, false).unwrap(), before);
        assert_eq!(project(&reopened).unwrap()["bubbles"], text);
        assert_eq!(active(&reopened).unwrap().layers.len(), 2);
        let base = active(&reopened).unwrap().layer(background).unwrap();
        assert!(matches!(base.content, LayerContent::Raster(_)));
        assert!(base.locks.position && base.locks.transparency && !base.locks.all);
        assert!(reopened.execute("layer.translate", json!({"layer":background.0,"dx":5})).is_err());
    }

    #[test]
    fn ordinary_move_keeps_fine_affine_shape_and_unsaved_character_styles() {
        for point in [false, true] {
            let mut session = session();
            set_bubbles(&mut session, &[bubble()], &fonts()).unwrap();
            let layer = project(&session).unwrap()["bubbles"][0]["layer"].as_u64().unwrap();
            if point {
                session.execute("type.edit", json!({"layer":layer,"point":[10,20]})).unwrap();
            }
            session.execute("type.edit", json!({"layer":layer,"transform":[1.234,0.0,0.3,1.573,10,20]})).unwrap();
            session.execute("type.setStyle", json!({"layer":layer,"range":[0,1],"size":36,"color":"#ff0000"})).unwrap();
            let before = project(&session).unwrap();
            let mut values = before["bubbles"].as_array().unwrap().clone();
            let coords = values[0]["payload"]["coords"].as_array_mut().unwrap();
            for (i, value) in coords.iter_mut().enumerate() {
                *value = json!(value.as_i64().unwrap() + if i % 2 == 0 { 8 } else { 12 });
            }
            set_bubbles(&mut session, &values, &fonts()).unwrap();
            let after = project(&session).unwrap();
            assert_eq!(before["bubbles"][0]["payload"]["richText"], after["bubbles"][0]["payload"]["richText"]);
            let Some(Layer { content: LayerContent::Text(t), .. }) = session.active().unwrap().doc.layer(LayerId(layer)) else { panic!("text missing") };
            assert_eq!(&t.transform.m[..4], &[1.234, 0.0, 0.3, 1.573]);
            assert_eq!(matches!(t.shape, photocraft_doc::text::TextShape::Point), point);
            if !point {
                assert!(matches!(t.shape, photocraft_doc::text::TextShape::Box { width, height, .. } if width == 140.0 && height == 140.0));
            }
        }
    }
}
