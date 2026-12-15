//! Page-local scripting. Discovery and execution share the same subset of the engine registry.
//! No engine file, desktop, application preference or multi-document commands are forwarded.
use super::{Result, active, apply_face, bubble_entries, manga_styles, metadata};
use photocraft_doc::{Document, Layer, LayerContent, LayerId, Rect};
use photocraft_engine::{Session, layer_style, param_schema, presets::PresetsExt};
use serde_json::{Value, json};

fn scope(id: &str) -> Option<&'static str> {
    Some(match id {
        "type.create" | "shape.create" => "create",
        "shape.edit" => "shape",
        "select.rect"
        | "select.lasso"
        | "select.magicWand"
        | "select.colorRange"
        | "select.all"
        | "select.inverse"
        | "select.deselect"
        | "select.modify.expand"
        | "select.modify.contract"
        | "select.modify.feather"
        | "select.modify.smooth"
        | "select.modify.border"
        | "path.set"
        | "path.toSelection"
        | "select.toWorkPath" => "canvas",
        "type.setStyle"
        | "type.warpText"
        | "type.createSelection"
        | "type.createWorkPath"
        | "type.attachToPath"
        | "type.setPathPlacement"
        | "type.detachFromPath" => "text",
        "paint.cloneStamp" | "paint.healingBrush" | "paint.spotHealing" | "paint.gradient" | "paint.bucket" | "paint.blur" | "paint.smudge"
        | "paint.sharpen" => "pixel",
        "layer.layerStyle.stroke"
        | "layer.layerStyle.innerShadow"
        | "layer.layerStyle.dropShadow"
        | "layer.layerStyle.outerGlow"
        | "layer.layerStyle.innerGlow"
        | "layer.layerStyle.colorOverlay"
        | "layer.layerStyle.gradientOverlay"
        | "layer.layerStyle.bevelEmboss"
        | "layer.layerStyle.satin"
        | "layer.layerStyle.replace"
        | "layer.layerStyle.clear"
        | "layer.layerStyle.scaleEffects"
        | "layer.layerStyle.copyLayerStyle"
        | "layer.layerStyle.pasteLayerStyle"
        | "layer.setEffectsVisible"
        | "style.presets.apply"
        | "layer.layerMask.revealAll"
        | "layer.layerMask.hideAll"
        | "layer.layerMask.revealSelection"
        | "layer.layerMask.hideSelection"
        | "layer.layerMask.delete"
        | "layer.layerMask.enabled"
        | "layer.layerMask.linked"
        | "layer.layerMask.edit"
        | "layer.vectorMask.fromPath"
        | "layer.vectorMask.enabled"
        | "layer.vectorMask.delete"
        | "edit.transform.flipHorizontal"
        | "edit.transform.flipVertical" => "layer",
        _ => return None,
    })
}

fn run(session: &mut Session, id: &str, params: Value) -> Result<Value> {
    session.execute(id, params).map_err(|e| format!("{id}: {e}"))
}

fn select(session: &mut Session, layer: u64) -> Result<()> {
    run(session, "layer.select", json!({"layer":layer}))?;
    Ok(())
}

fn check_target(session: &Session, target: &str, id: Option<u64>) -> Result<()> {
    if matches!(target, "create" | "canvas") {
        return if id.is_none() { Ok(()) } else { Err("此命令不接受目标图层".into()) };
    }
    let layer = LayerId(id.ok_or("请指定 layerId")?);
    let state = session.active().ok_or("没有打开的页面")?;
    if state.required_layer.is_some_and(|(bg, _)| bg == layer) {
        return Err("请在独立图层编辑，修复背景受保护".into());
    }
    let content = &state.doc.layer(layer).ok_or("图层不存在")?.content;
    match target {
        "text" if !matches!(content, LayerContent::Text(_)) => Err("需要文字图层".into()),
        "shape" if !matches!(content, LayerContent::Shape(_)) => Err("需要形状图层".into()),
        "pixel" if !matches!(content, LayerContent::Raster(_)) => Err("需要独立的像素图层".into()),
        _ => Ok(()),
    }
}

pub fn commands(session: &mut Session, layer: Option<u64>) -> Result<Value> {
    if let Some(id) = layer {
        select(session, id)?;
    }
    let mut rows = vec![];
    for spec in photocraft_engine::command_specs() {
        let Some(target) = scope(spec.id) else { continue };
        let id = layer.filter(|_| !matches!(target, "canvas" | "create"));
        let reason = check_target(session, target, id).and_then(|()| (spec.enabled)(session)).err();
        rows.push(json!({"command":spec.id,"label":spec.label,"scope":target,"params":spec.params,
                         "enabled":reason.is_none(),"disabledReason":reason}));
    }
    Ok(Value::Array(rows))
}

fn registered(session: &mut Session, id: &str, mut params: Value, fonts: &Value) -> Result<()> {
    let target = scope(id).ok_or_else(|| format!("不支持的页面命令 {id}"))?;
    let schema = photocraft_engine::find(id).and_then(param_schema::of);
    // Flip acts on the selection. Type Mask needs an explicit layer to use its glyphs.
    let layer = params["layer"].as_u64();
    check_target(session, target, layer)?;
    if let Some(layer) = layer {
        select(session, layer)?;
        if schema.is_some_and(|schema| !schema.has_key("layer"))
            && let Some(fields) = params.as_object_mut()
        {
            fields.remove("layer");
        }
    }
    let typography = matches!(id, "type.create" | "type.setStyle");
    let fields = params.as_object_mut().ok_or("命令参数应为对象")?;
    let font = if typography { fields.remove("fontId") } else { None };
    // The desktop dispatcher tolerates undocumented options on some commands. In a
    // page script a misspelt range would silently apply formatting to the entire layer.
    if let Some(schema) = schema.filter(|s| !s.open())
        && let Some(key) = fields.keys().find(|k| !schema.has_key(k) && !param_schema::UNIVERSAL.contains(&k.as_str()))
    {
        return Err(format!("{id}: 未知参数 {key}"));
    }
    if typography {
        if let Some(key) = font.as_ref().and_then(Value::as_str) {
            apply_face(&mut params, fonts.get(key).ok_or("字体 ID 不存在")?);
        } else if id == "type.create"
            && let Some(default) = fonts.get("__default")
        {
            apply_face(&mut params, default);
        }
    }
    if id == "style.presets.apply" && params.get("preset").is_some() {
        session.presets_mut().bundled_styles = manga_styles()?;
        params["bundled"] = json!(true);
    }
    run(session, id, params)?;
    Ok(())
}

// Match the Layer Style dialog: preserve all unedited effect settings and their order.
fn edit_effect(session: &mut Session, params: &Value) -> Result<()> {
    let layer = LayerId(params["layer"].as_u64().ok_or("需要目标图层")?);
    let list = &active(session)?.layer(layer).ok_or("图层不存在")?.effects.items;
    let index = params["index"].as_u64().ok_or("需要特效序号")? as usize;
    let fx = list.get(index).ok_or("特效序号不存在")?;
    if layer_style::kind_of(fx) != params["kind"] {
        return Err("特效类型已变化，请重新读取图层".into());
    }
    let mut effects: Vec<_> = list.iter().map(|e| json!({"kind":layer_style::kind_of(e),"fx":e})).collect();
    effects[index]["params"] = params["params"].clone();
    run(session, "layer.layerStyle.replace", json!({"layer":layer.0,"effects":effects}))?;
    Ok(())
}

// Perspective cannot be applied to a Type layer. Keep the original bound to its bubble;
// only the explicitly requested copy becomes a smart object.
fn perspective_copy(session: &mut Session, params: &mut Value) -> Result<()> {
    let original = params["layer"].as_u64().ok_or("需要文字图层")?;
    check_target(session, "text", Some(original))?;
    let name = format!("{} · 透视副本", active(session)?.layer(LayerId(original)).ok_or("图层不存在")?.name);
    let copy = run(session, "layer.duplicate", json!({"layer":original,"inPlace":true,"name":name}))?;
    select(session, copy["layer"].as_u64().ok_or("未能复制文字层")?)?;
    run(session, "layer.smartObjects.convertToSmartObject", json!({}))?;
    let smart = session.active().and_then(|s| s.active_layer()).ok_or("无法建立智能对象")?;
    run(session, "layer.setProps", json!({"layer":original,"visible":false}))?;
    run(session, "layer.setProps", json!({"layer":smart.0,"visible":true}))?;
    params["layer"] = json!(smart.0);
    if let Some(fields) = params.as_object_mut() {
        fields.remove("asSmartCopy");
    }
    Ok(())
}

/// Validate against the current state, including preceding edits in this batch.
/// The interactive text editor clamps offsets; a stale scripted range must fail.
fn check_layer_edit(session: &Session, id: &str, params: &Value) -> Result<()> {
    let state = session.active().ok_or("没有打开的页面")?;
    if id == "paint.stroke" {
        return check_target(session, "pixel", state.active_layer().map(|id| id.0));
    }
    let Some(target) = params["layer"].as_u64().map(LayerId) else { return Ok(()) };
    let layer = state.doc.layer(target).ok_or_else(|| format!("图层 {} 不存在", target.0))?;
    if state.required_layer.is_some_and(|(bg, _)| bg == target)
        && !matches!(id, "layer.duplicate" | "layer.select")
        && !(id == "layer.setProps" && params.get("visible").is_some() && params.as_object().is_some_and(|p| p.len() == 2))
    {
        return Err("修复背景只允许切换可见性或复制".into());
    }
    if matches!(id, "type.edit" | "type.setStyle") {
        let LayerContent::Text(text) = &layer.content else { return Err("请选择文字图层".into()) };
        let end = params.pointer("/replace/end").or_else(|| params.pointer("/range/1")).and_then(Value::as_u64);
        if end.is_some_and(|end| end > text.text.chars().count() as u64) {
            return Err("选区超出当前文字范围，请重新读取页面".into());
        }
    }
    Ok(())
}

pub fn execute(session: &mut Session, commands: &[Value], fonts: &Value) -> Result<()> {
    let mut last = None;
    for (index, command) in commands.iter().enumerate() {
        let id = command["id"].as_str().ok_or("command id required")?;
        let mut params = command.get("params").cloned().unwrap_or(json!({}));
        for field in ["layer", "target"] {
            if field == "target" && id != "layer.moveTo" {
                continue;
            }
            if params[field] == "last" {
                params[field] = json!(last.ok_or("本次编辑中尚未建立图层")?);
            }
        }
        check_layer_edit(session, id, &params)?;
        let copy = id == "edit.transform" && params["asSmartCopy"] == true;
        let result = if command["registered"] == true {
            registered(session, id, params, fonts)
        } else if id == "saber.effect" {
            edit_effect(session, &params)
        } else {
            if copy {
                perspective_copy(session, &mut params)?;
            }
            run(session, id, params).map(|_| ())
        };
        result.map_err(|e| format!("操作 {}: {e}", index + 1))?;
        if copy || matches!(id, "layer.new.layer" | "layer.new.group" | "layer.duplicate" | "type.create" | "shape.create" | "file.placeEmbedded") {
            last = session.active().and_then(|s| s.active_layer()).map(|id| id.0);
        }
    }
    Ok(())
}

fn isolated(doc: &Document, layer: &Layer, rect: Rect) -> photocraft_compose::Buffer {
    let mut solo = layer.clone();
    solo.visible = true;
    solo.clipped = false;
    photocraft_compose::render_layer_in(doc, &solo, rect)
}

fn describe_layer(doc: &Document, layer: &Layer, row: &mut Value, detail: bool) {
    row["hasMask"] = json!(layer.mask.is_some());
    row["maskEnabled"] = json!(layer.mask.as_ref().map(|m| m.enabled));
    row["hasVectorMask"] = json!(layer.vector_mask.is_some());
    row["effectsEnabled"] = json!(layer.effects.enabled);
    row["effects"] = Value::Array(
        layer
            .effects
            .items
            .iter()
            .enumerate()
            .map(|(i, fx)| {
                let mut item = json!({"index":i,"kind":layer_style::kind_of(fx),"enabled":fx.enabled()});
                if detail {
                    item["settings"] = json!(fx);
                }
                item
            })
            .collect(),
    );
    if let LayerContent::Text(t) = &layer.content {
        row["warp"] = json!(t.warp);
        row["transform"] = json!(t.transform.m);
    }
    if detail {
        let canvas = doc.bounds();
        let rect = photocraft_compose::composite_bounds(layer, canvas).unwrap_or(canvas).intersect(&canvas);
        let mut b = Rect::EMPTY;
        if !rect.is_empty() {
            let buf = isolated(doc, layer, rect);
            for (n, px) in buf.px.iter().enumerate() {
                if px[3] * 255.0 >= 0.5 {
                    let x = rect.x0 + (n % rect.width() as usize) as i32;
                    let y = rect.y0 + (n / rect.width() as usize) as i32;
                    b = b.union(&Rect::from_xywh(x, y, 1, 1));
                }
            }
        }
        row["visualBounds"] = json!((!b.is_empty()).then(|| [b.x0, b.y0, b.width() as i32, b.height() as i32]));
    }
}

/// Use the engine's Layers panel order. Selection belongs to
/// this short-lived session, so only return persistent layer properties.
pub fn layers(session: &mut Session, detail: Option<u64>) -> Result<Value> {
    let mut listing = run(session, "layer.list", json!({"flat":true}))?;
    let rows = listing["layers"].as_array_mut().ok_or("无法读取图层列表")?;
    if let Some(wanted) = detail {
        rows.retain(|row| row["id"] == wanted);
        let row = rows.first_mut().ok_or("图层不存在，请重新读取页面")?;
        if matches!(active(session)?.layer(LayerId(wanted)).map(|l| &l.content), Some(LayerContent::Shape(_))) {
            row["shape"] = run(session, "shape.info", json!({"layer":wanted}))?;
        }
    }
    let doc = active(session)?;
    let meta = metadata(doc);
    let entries = bubble_entries(&meta);
    for row in rows {
        let id = LayerId(row["id"].as_u64().ok_or("图层缺少 ID")?);
        let layer = doc.layer(id).ok_or("图层不存在")?;
        let props = row.as_object_mut().ok_or("图层数据无效")?;
        props.remove("selected");
        props.remove("active");
        // Erasing may leave RGB data under zero alpha. Report the remaining ink.
        if let Some(surface) = layer.surface() {
            let r = surface.covered_bounds();
            row["bounds"] = json!((!r.is_empty()).then(|| [r.x0, r.y0, r.width() as i32, r.height() as i32]));
        }
        row["background"] = json!(meta["background"] == id.0);
        row["bubbleId"] = json!(entries.get(&id).and_then(|entry| entry.get("bubbleId")));
        row["opacity"] = json!(layer.opacity);
        row["fill"] = json!(layer.fill_opacity);
        row["blend"] = json!(layer.blend);
        row["clipped"] = json!(layer.clipped);
        row["locks"] = json!(layer.locks);
        describe_layer(doc, layer, row, detail.is_some());
    }
    Ok(listing["layers"].take())
}

pub fn preview(session: &Session, view: &Value) -> Result<Vec<u8>> {
    if view["selection"] == true {
        return super::selection_png(session);
    }
    let doc = active(session)?;
    let rect = if let Some(region) = view.get("region") {
        let [x, y, w, h] = serde_json::from_value::<[u32; 4]>(region.clone()).map_err(|_| "预览范围应为 x,y,宽,高")?;
        let r = Rect::from_xywh(x as i32, y as i32, w, h);
        if r.is_empty() || !doc.bounds().contains_rect(&r) {
            return Err("预览范围超出页面".into());
        }
        r
    } else {
        doc.bounds()
    };
    let buf = if let Some(layer) = view["layerId"].as_u64() {
        isolated(doc, doc.layer(LayerId(layer)).ok_or("图层不存在")?, rect)
    } else {
        photocraft_compose::render(doc, rect)
    };
    if buf.rect.is_empty() {
        return Err("预览过大，请缩小预览区域".into());
    }
    let image = photocraft_codecs::Image::from_u8(rect.width(), rect.height(), photocraft_codecs::ChannelLayout::Rgba, buf.to_rgba8().pixels)
        .map_err(|e| e.to_string())?;
    photocraft_codecs::encode(&image, photocraft_codecs::Format::Png, &Default::default()).map_err(|e| e.to_string())
}
