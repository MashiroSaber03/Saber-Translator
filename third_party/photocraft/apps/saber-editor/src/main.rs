use serde_json::{Value, json};
use std::io::{Read, Write};

fn process(request: Value) -> Result<Value, String> {
    let mut session = photocraft_engine::Session::new();
    let page = request.get("pageId").and_then(Value::as_str).ok_or("pageId required")?;
    let read = |key: &str| -> Result<Vec<u8>, String> {
        std::fs::read(request.get(key).and_then(Value::as_str).ok_or_else(|| format!("{key} required"))?).map_err(|e| e.to_string())
    };
    if request.get("project").and_then(Value::as_str).is_some() {
        photocraft_saber::open(&mut session, &read("project")?, page)?;
    } else {
        let clean = if request.get("base").and_then(Value::as_str).is_some() { Some(read("base")?) } else { None };
        photocraft_saber::create(&mut session, &read("source")?, clean.as_deref(), page)?;
    }
    let mut fonts = photocraft_saber::register_page_fonts(&session, &request)?;
    if let Some(default) = request.get("defaultFontId").and_then(Value::as_str).and_then(|id| fonts.get(id)).cloned() {
        fonts["__default"] = default;
        fonts["__defaultId"] = request["defaultFontId"].clone();
    }
    photocraft_saber::set_fonts(&mut session, &fonts)?;
    if let Some(bubbles) = request.get("bubbles").and_then(Value::as_array) {
        photocraft_saber::set_bubbles(&mut session, bubbles, &fonts)?;
    } else {
        photocraft_saber::render_pending_text(&mut session);
    }
    if let Some(style) = request.get("layerStyle") {
        photocraft_saber::apply_bubble_style(&mut session, style)?;
    }
    if request.get("userMask").is_some() {
        let mask = if request.get("userMask").is_some_and(Value::is_null) { None } else { Some(read("userMask")?) };
        photocraft_saber::user_mask(&mut session, mask.as_deref())?;
    }
    if request.get("baseUpdate").is_some() {
        photocraft_saber::repair(&mut session, &read("baseUpdate")?)?;
    }
    if request.get("repair").is_some() {
        photocraft_saber::repair(&mut session, &read("repair")?)?;
    }
    if let Some(commands) = request.get("commands").and_then(Value::as_array) {
        photocraft_saber::lettering::execute(&mut session, commands, &fonts)?;
    }
    let layer_id = request["layerId"].as_u64();
    if request["inspectCommands"] == true {
        return Ok(json!({"commands":photocraft_saber::lettering::commands(&mut session, layer_id)?}));
    }
    let upscale = request.get("upscaledBase").is_some();
    let write = |key: &str, bytes: Vec<u8>| -> Result<(), String> {
        let path = request.get(key).and_then(Value::as_str).ok_or("output path required")?;
        std::fs::write(path, bytes).map_err(|e| e.to_string())
    };
    for (key, bytes) in [
        ("output", request.get("output").is_some().then(|| photocraft_saber::snapshot(&session))),
        (
            "png",
            (request.get("png").is_some() && !upscale).then(|| {
                if let Some(view) = request.get("preview") {
                    photocraft_saber::lettering::preview(&session, view)
                } else {
                    photocraft_saber::png(&session, false)
                }
            }),
        ),
        ("clean", request.get("clean").is_some().then(|| photocraft_saber::png(&session, true))),
        ("text", request.get("text").is_some().then(|| photocraft_saber::text_png(&session))),
        ("psd", request.get("psd").is_some().then(|| photocraft_saber::psd(&session))),
    ] {
        if let Some(bytes) = bytes {
            write(key, bytes?)?;
        }
    }
    let mut projection = photocraft_saber::project(&session)?;
    if request["inspectLayers"] == true {
        projection["layers"] = photocraft_saber::lettering::layers(&mut session, layer_id)?;
    }
    if let Some(ids) = request.get("fitText").and_then(Value::as_array) {
        let ids = ids.iter().filter_map(Value::as_str).map(str::to_string).collect::<Vec<_>>();
        let minimum = request.get("minFontSize").and_then(Value::as_u64).unwrap_or(1).clamp(1, 1000) as u32;
        let maximum = request.get("maxFontSize").and_then(Value::as_u64).unwrap_or(80).clamp(1, 1000) as u32;
        projection["fontFits"] = photocraft_saber::fit_text(&session, &ids, minimum, maximum)?;
    }
    if upscale {
        write("png", photocraft_saber::upscaled_png(&mut session, &read("upscaledBase")?)?)?;
    }
    Ok(projection)
}

fn main() {
    let result = (|| {
        let mut input = String::new();
        std::io::stdin().take(32 * 1024 * 1024).read_to_string(&mut input).map_err(|e| e.to_string())?;
        let request = serde_json::from_str(&input).map_err(|e| e.to_string())?;
        process(request)
    })();
    let (code, value) = match result {
        Ok(value) => (0, json!({"ok":true,"document":value})),
        Err(error) => (1, json!({"ok":false,"error":error})),
    };
    if std::io::stdout().write_all(value.to_string().as_bytes()).is_err() {
        std::process::exit(2);
    }
    std::process::exit(code);
}
