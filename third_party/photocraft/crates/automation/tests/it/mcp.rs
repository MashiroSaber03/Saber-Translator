//! Spin the MCP server in-process (tokio duplex), call tools as a client.

use std::collections::BTreeMap;
use std::io::Write;

use base64::Engine as _;
use photocraft_automation::{AuthorizedWorkspace, PhotocraftMcp};
use rmcp::model::{CallToolRequestParams, CallToolResult, ClientConfig};
use rmcp::service::RunningService;
use rmcp::{ClientHandler, RoleClient, ServiceExt};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const CONTROL_TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[derive(Clone, Default)]
struct Client;
impl ClientHandler for Client {
    fn get_info(&self) -> ClientConfig {
        ClientConfig::default()
    }
}

async fn connect(server: PhotocraftMcp) -> RunningService<RoleClient, Client> {
    let (s, c) = tokio::io::duplex(1 << 20);
    tokio::spawn(async move {
        if let Ok(running) = server.serve(s).await {
            let _ = running.waiting().await;
        }
    });
    Client.serve(c).await.expect("client init")
}

async fn call(client: &RunningService<RoleClient, Client>, name: &str, args: Value) -> CallToolResult {
    let mut p = CallToolRequestParams::new(name.to_owned());
    if let Value::Object(m) = args {
        p = p.with_arguments(m);
    }
    client.call_tool(p).await.expect("call_tool transport")
}

fn text(r: &CallToolResult) -> String {
    r.content.iter().filter_map(|c| c.as_text()).map(|t| t.text.clone()).collect::<Vec<_>>().join("\n")
}

fn json_of(r: &CallToolResult) -> Value {
    assert_ne!(r.is_error, Some(true), "tool error: {}", text(r));
    serde_json::from_str(&text(r)).unwrap_or_else(|e| panic!("not JSON ({e}): {}", text(r)))
}

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("pc-mcp-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn cleanup(path: &std::path::Path) {
    for _ in 0..20 {
        match std::fs::remove_dir_all(path) {
            Ok(()) => return,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(10)),
        }
    }
    std::fs::remove_dir_all(path).expect("remove test workspace after server shutdown");
}

fn headless_in(root: &std::path::Path) -> PhotocraftMcp {
    let workspace = AuthorizedWorkspace::new(Some(root), Some(root)).expect("test workspace");
    PhotocraftMcp::headless_with_workspace(workspace)
}

#[tokio::test(flavor = "multi_thread")]
async fn lists_expected_tools() {
    let client = connect(PhotocraftMcp::headless()).await;
    let tools = client.list_all_tools().await.unwrap();
    let names: Vec<String> = tools.iter().map(|t| t.name.to_string()).collect();
    for n in [
        "session_list",
        "doc_open",
        "doc_new",
        "doc_place",
        "doc_replace_smart_object",
        "doc_export_layers",
        "doc_export_data_sets",
        "doc_import_data_sets",
        "doc_save",
        "doc_export",
        "doc_inspect",
        "render_preview",
        "doc_select",
        "doc_close",
        "command_list",
        "command_run",
        "command_batch",
    ] {
        assert!(names.contains(&n.to_string()), "missing tool {n}: {names:?}");
    }
    assert!(!names.iter().any(|name| name.starts_with("ui_") || name == "control_call"));
    assert!(client.call_tool(CallToolRequestParams::new("ui_screenshot")).await.is_err());
    for t in &tools {
        assert!(t.name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'), "tool name `{}`", t.name);
        assert!(t.description.as_ref().is_some_and(|d| !d.is_empty()));
    }
    let info = client.peer_info().expect("server info");
    assert_eq!(info.server_info.as_ref().unwrap().name, "photocraft");
    assert!(info.instructions.as_ref().is_some_and(|i| i.contains("command_list")));
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_edit_render_save_roundtrip() {
    let dir = tmp("edit");
    let client = connect(headless_in(&dir)).await;

    let r = call(&client, "doc_new", json!({"width": 64, "height": 48, "background": "white", "name": "Agent"})).await;
    assert_ne!(r.is_error, Some(true), "{}", text(&r));
    let r = call(&client, "command_run", json!({"id": "layer.new.layer", "params": {"name": "Ink"}})).await;
    assert_ne!(r.is_error, Some(true), "{}", text(&r));
    let r =
        call(&client, "command_run", json!({"id": "paint.stroke", "params": {"points": [[5, 5, 1.0], [50, 40, 1.0]], "size": 6, "color": "#ff0000"}})).await;
    assert_ne!(r.is_error, Some(true), "{}", text(&r));

    let doc = json_of(&call(&client, "doc_inspect", json!({})).await);
    assert_eq!(doc["width"], 64);
    let names: Vec<&str> = doc["layers"].as_array().unwrap().iter().filter_map(|l| l["name"].as_str()).collect();
    assert_eq!(names, ["Ink", "Background"]);

    let r = call(&client, "doc_render_preview", json!({"max_side": 32})).await;
    let img = r.content.iter().find_map(|c| c.as_image()).expect("image content");
    assert_eq!(img.mime_type, "image/png");
    let png = base64::engine::general_purpose::STANDARD.decode(&img.data).unwrap();
    let decoded = photocraft_codecs::decode(&png).unwrap();
    assert_eq!(decoded.dimensions(), (32, 24));

    let r = json_of(&call(&client, "doc_save", json!({"path": "agent.pcraft"})).await);
    assert_eq!(r["path"], "agent.pcraft");
    let png_path = dir.join("agent.png");
    json_of(&call(&client, "doc_export", json!({"path": "agent.png"})).await);
    let jpg_path = dir.join("agent.jpg");
    json_of(&call(&client, "doc_export", json!({"path": "agent.jpg", "quality": 70})).await);
    assert!(photocraft_codecs::decode(&std::fs::read(&png_path).unwrap()).is_ok());
    assert!(std::fs::metadata(&jpg_path).unwrap().len() > 100);

    // Re-open the native file: identical layer tree.
    let o = json_of(&call(&client, "doc_open", json!({"path": "agent.pcraft"})).await);
    assert_eq!(o["index"], 1);
    let doc2 = json_of(&call(&client, "doc_inspect", json!({"index": 1})).await);
    assert_eq!(doc2["layers"].as_array().unwrap().len(), 2);
    let sess = json_of(&call(&client, "session_list", json!({})).await);
    assert_eq!(sess["documents"].as_array().unwrap().len(), 2);
    json_of(&call(&client, "doc_close", json!({"index": 1})).await);
    json_of(&call(&client, "doc_select", json!({"index": 0})).await);
    client.cancel().await.unwrap();
    cleanup(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn command_list_filters() {
    let client = connect(PhotocraftMcp::headless()).await;
    let all = json_of(&call(&client, "command_list", json!({})).await);
    let n_all = all.as_array().unwrap().len();
    assert!(n_all > 20);
    for id in ["file.openAs", "file.placeEmbedded", "file.export.quickExport", "file.automate.photomerge"] {
        assert!(!all.as_array().unwrap().iter().any(|row| row["id"] == id), "{id}");
    }
    for filter in ["rotate", "rotation"] {
        let rows = json_of(&call(&client, "command_list", json!({"filter": filter})).await);
        for id in ["image.imageRotation.90cw", "edit.transform.rotate90Cw"] {
            assert!(rows.as_array().unwrap().iter().any(|row| row["id"] == id), "{filter}: {id}");
        }
    }
    let blur = json_of(&call(&client, "command_list", json!({"filter": "blur"})).await);
    assert!(!blur.as_array().unwrap().is_empty() && blur.as_array().unwrap().len() < n_all);
    assert!(blur.as_array().unwrap().iter().all(|c| c["params"].is_string()));
    // The Elliptical Marquee is a `select.rect` option, found by its keywords (#5060).
    let marquee = json_of(&call(&client, "command_list", json!({"filter": "ellipse"})).await);
    assert!(marquee.as_array().unwrap().iter().any(|c| c["id"] == "select.rect"), "{marquee}");
    let enabled = json_of(&call(&client, "command_list", json!({"enabled_only": true})).await);
    assert!(enabled.as_array().unwrap().iter().any(|c| c["id"] == "file.new"));
    assert!(!enabled.as_array().unwrap().iter().any(|c| c["id"] == "layer.new.layer"), "needs a document");
    // The full list says why a document command is off with no document open (#3664).
    let layer = all.as_array().unwrap().iter().find(|c| c["id"] == "layer.new.layer").unwrap();
    assert_eq!((layer["enabled"].clone(), layer["needsDocument"].clone()), (json!(false), json!(true)), "{layer}");
    assert!(layer["disabledReason"].as_str().is_some_and(|r| r.starts_with("no document")), "{layer}");
    let new = all.as_array().unwrap().iter().find(|c| c["id"] == "file.new").unwrap();
    assert_eq!((new["needsDocument"].clone(), new["disabledReason"].clone()), (json!(false), Value::Null), "{new}");
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn command_list_supports_compact_discovery_and_exact_lookup() {
    let client = connect(PhotocraftMcp::headless()).await;
    let all = json_of(&call(&client, "command_list", json!({})).await);
    let compact = json_of(&call(&client, "command_list", json!({"compact": true})).await);
    assert!(compact.to_string().len() < all.to_string().len());
    let full_rows = all.as_array().unwrap();
    let compact_rows = compact.as_array().unwrap();
    assert_eq!(compact_rows.len(), full_rows.len());
    for (short, full) in compact_rows.iter().zip(full_rows) {
        assert_eq!(*short, json!({"id": full["id"], "label": full["label"], "enabled": full["enabled"]}));
    }

    let id = "layer.new.layer";
    let row = full_rows.iter().find(|row| row["id"] == id).unwrap();
    assert!(row["params"].is_string() && row["disabledReason"].is_string());
    let exact = json_of(&call(&client, "command_list", json!({"id": id})).await);
    assert_eq!(exact, json!([row]));
    let enabled = json_of(&call(&client, "command_list", json!({"id": id, "enabled_only": true})).await);
    assert_eq!(enabled, json!([]));
    let denied = json_of(&call(&client, "command_list", json!({"id": "file.openAs"})).await);
    assert_eq!(denied, json!([]));
    let partial = json_of(&call(&client, "command_list", json!({"id": "layer.new"})).await);
    assert_eq!(partial, json!([]));
    let filtered = json_of(&call(&client, "command_list", json!({"filter": "ellipse", "compact": true})).await);
    assert!(filtered.as_array().unwrap().iter().any(|row| row["id"] == "select.rect"));
    client.cancel().await.unwrap();
}

/// Constructs strict tool-schema validators reject: a `$ref` / `$defs`, or a boolean in a schema
/// position (`items: true`), anywhere in `schema`.
fn strict_schema_problems(path: &str, schema: &Value, out: &mut Vec<String>) {
    let Value::Object(m) = schema else {
        if schema.is_boolean() {
            out.push(format!("{path}: boolean schema {schema}"));
        }
        return;
    };
    for key in ["$ref", "$defs", "definitions"] {
        if m.contains_key(key) {
            out.push(format!("{path}: {key}"));
        }
    }
    if let Some(Value::Object(props)) = m.get("properties") {
        for (k, v) in props {
            strict_schema_problems(&format!("{path}.properties.{k}"), v, out);
        }
    }
    for key in ["items", "not"] {
        if let Some(v) = m.get(key) {
            strict_schema_problems(&format!("{path}.{key}"), v, out);
        }
    }
    for key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
        for (i, v) in m.get(key).and_then(Value::as_array).into_iter().flatten().enumerate() {
            strict_schema_problems(&format!("{path}.{key}[{i}]"), v, out);
        }
    }
    if let Some(v) = m.get("additionalProperties").filter(|v| v.is_object()) {
        strict_schema_problems(&format!("{path}.additionalProperties"), v, out);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_schemas_pass_strict_validators() {
    // #1782: `ui_pointer`'s `items: true` and `command_batch`'s `$ref`/`$defs` made strict
    // providers (e.g. Moonshot via Volcano Ark) reject the whole request.
    let client = connect(PhotocraftMcp::bridge("127.0.0.1:1", CONTROL_TOKEN).unwrap()).await;
    let tools = client.list_all_tools().await.unwrap();
    let mut problems = Vec::new();
    for t in &tools {
        strict_schema_problems(&t.name, &Value::Object((*t.input_schema).clone()), &mut problems);
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    let schema = |name: &str| Value::Object((*tools.iter().find(|t| t.name == name).unwrap().input_schema).clone());
    // The inlined shapes still describe the arguments.
    let event = &schema("ui_pointer")["properties"]["events"]["items"];
    assert_eq!(event["type"], "object", "{event}");
    for k in ["kind", "x", "y", "pressure"] {
        assert!(event["properties"][k].is_object(), "ui_pointer event field {k}: {event}");
    }
    // #19482: `wait` and `kind: "wait"` are how an agent holds a timed tool (Zoom press-and-hold).
    assert!(event["properties"]["wait"].is_object(), "ui_pointer event field wait: {event}");
    assert!(event["properties"]["kind"].to_string().contains("\"wait\""), "ui_pointer kind lists wait: {event}");
    let step = &schema("command_batch")["properties"]["steps"]["items"];
    assert!(step["properties"]["id"]["description"].as_str().is_some_and(|d| d.contains("layer.new.layer")), "{step}");
    client.cancel().await.unwrap();
}

/// The backticked examples in every `id` property description of a schema.
fn id_examples(schema: &Value, out: &mut Vec<String>) {
    match schema {
        Value::Object(m) => {
            if let Some(d) = m.get("properties").and_then(|p| p["id"]["description"].as_str()) {
                out.extend(d.split('`').skip(1).step_by(2).map(str::to_owned));
            }
            m.values().for_each(|v| id_examples(v, out));
        }
        Value::Array(a) => a.iter().for_each(|v| id_examples(v, out)),
        _ => {}
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn command_ids_in_tool_schemas_exist() {
    // Agents copy these examples verbatim (#378).
    let client = connect(PhotocraftMcp::headless()).await;
    let all = json_of(&call(&client, "command_list", json!({})).await);
    let ids: Vec<&str> = all.as_array().unwrap().iter().filter_map(|c| c["id"].as_str()).collect();
    let tools = client.list_all_tools().await.unwrap();
    for name in ["command_run", "command_batch"] {
        let tool = tools.iter().find(|t| t.name == name).unwrap();
        let mut examples = Vec::new();
        id_examples(&Value::Object((*tool.input_schema).clone()), &mut examples);
        assert!(!examples.is_empty(), "{name}: no example ids");
        for id in examples {
            assert!(ids.contains(&id.as_str()), "{name}: `{id}` is not a registered command");
        }
    }
    client.cancel().await.unwrap();
}

/// `UI_SET_FIELDS` in `crates/ui-egui/src/control/params.rs`, read from source. The desktop shell owns the
/// list; this crate describes it over MCP without depending on the UI crate (both are L6).
/// Anchored on the declaration, not on the doc comment that mentions it first, and checked against
/// the declared array length so a mis-parse fails loudly instead of testing the wrong names.
fn ui_set_fields() -> Vec<String> {
    let src =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../ui-egui/src/control/params.rs")).expect("ui-egui control/params.rs");
    let (_, rest) = src.split_once("UI_SET_FIELDS: [&str; ").expect("UI_SET_FIELDS is declared");
    let declared: usize = rest.split_once(']').expect("declared length").0.parse().expect("declared length");
    let body = rest.split_once('[').expect("field array").1.split_once("];").expect("terminated array").0;
    let fields: Vec<String> = body.split('"').skip(1).step_by(2).map(str::to_string).collect();
    assert_eq!(fields.len(), declared, "parsed {fields:?} from UI_SET_FIELDS; its source shape changed");
    fields
}

/// #1548: `ui_set` must name every field `ui.set` accepts. An agent copies this list out of
/// `tools/list`, and it ends "Other fields are an error", so an omission reads as a rejection of
/// a field that in fact works. This guards the whole list against future drift, not only the
/// three fields missing when the issue was filed.
#[tokio::test(flavor = "multi_thread")]
async fn ui_set_description_names_every_accepted_field() {
    let client = connect(PhotocraftMcp::bridge("127.0.0.1:1", CONTROL_TOKEN).unwrap()).await;
    let tools = client.list_all_tools().await.unwrap();
    let tool = tools.iter().find(|t| t.name == "ui_set").expect("ui_set tool");
    let schema = Value::Object((*tool.input_schema).clone());
    let description = schema["properties"]["fields"]["description"].as_str().expect("ui_set fields description").to_string();
    for field in ui_set_fields() {
        assert!(description.contains(&field), "ui_set's description omits `{field}`, which ui.set accepts:\n{description}");
    }
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn errors_are_tool_errors_not_crashes() {
    let client = connect(PhotocraftMcp::headless()).await;
    let r = call(&client, "command_run", json!({"id": "no.such.command"})).await;
    assert_eq!(r.is_error, Some(true));
    assert!(text(&r).contains("unknown command"));
    // #3674: the error names the nearest registered id.
    let r = call(&client, "command_run", json!({"id": "engine.commands"})).await;
    assert_eq!(r.is_error, Some(true));
    assert!(text(&r).contains("did you mean `command.list`"), "{}", text(&r));
    let r = call(&client, "doc_inspect", json!({"index": 0})).await;
    assert_eq!(r.is_error, Some(true));
    let r = call(&client, "doc_open", json!({"path": "/definitely/missing.png"})).await;
    assert_eq!(r.is_error, Some(true));
    let r = call(&client, "doc_export", json!({})).await;
    assert_eq!(r.is_error, Some(true));
    // Quality 0 is refused, not clamped to 1 (serde already refuses 500, -1 and "85").
    let r = call(&client, "doc_save", json!({"path": "q.jpg", "quality": 0})).await;
    assert_eq!(r.is_error, Some(true));
    assert!(text(&r).contains("from 1 to 100"), "{}", text(&r));
    // Server still alive.
    json_of(&call(&client, "session_list", json!({})).await);
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn preview_budget_failure_preserves_the_mcp_session() {
    let client = connect(PhotocraftMcp::headless()).await;
    json_of(&call(&client, "doc_new", json!({"width": 2049, "height": 1})).await);
    for side in [0, 2049] {
        let reply = call(&client, "doc_render_preview", json!({"max_side": side})).await;
        assert_eq!(reply.is_error, Some(true));
        assert!(text(&reply).contains("preview side exceeds"));
    }
    let preview = call(&client, "doc_render_preview", json!({"max_side": 32})).await;
    assert!(preview.content.iter().any(|content| content.as_image().is_some()));
    let inspected = json_of(&call(&client, "doc_inspect", json!({})).await);
    assert_eq!(inspected["width"], 2049);
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_doc_save_rejects_headless_only_options_instead_of_saving_with_defaults() {
    // Bridge mode forwards only the path to the running app: quality/format/tiffLayers/index
    // must be refused up front (no bridge connection needed for that) rather than silently
    // saving with the app's current settings.
    let server = PhotocraftMcp::bridge("127.0.0.1:1", &"a".repeat(64)).unwrap();
    let client = connect(server).await;
    for params in [
        json!({"path": "out.jpg", "quality": 50}),
        json!({"path": "out.png", "format": "png"}),
        json!({"path": "out.tif", "tiffLayers": true}),
        json!({"path": "out.pcraft", "pcraftFullComposite": true}),
        json!({"path": "out.pcraft", "pcraftFullComposite": false}),
        json!({"path": "out.pcraft", "index": 0}),
    ] {
        let r = call(&client, "doc_save", params.clone()).await;
        assert_eq!(r.is_error, Some(true), "{params}: {:?}", text(&r));
        assert!(text(&r).contains("headless"), "{params}: {}", text(&r));
    }
}

/// #946: like headless mode, a bridged `doc_save` without `path` reaches the app's `app.save`,
/// which writes back to the document's own PSD, PSB or .pcraft file or refuses with its own error.
#[tokio::test(flavor = "multi_thread")]
async fn bridge_doc_save_without_path_forwards_app_save_for_write_back() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;
    let saved = json_of(&call(&client, "doc_save", json!({})).await);
    assert_eq!(saved, json!({"saved": {}}), "no `path` is sent, not even null");
    let saved = json_of(&call(&client, "doc_save", json!({"path": "out.psd"})).await);
    assert_eq!(saved, json!({"saved": {"path": "out.psd"}}));
    client.cancel().await.unwrap();
    app.abort();
}

/// `tgaBits` reaches the app's `app.save` through the bridge; a value other than 24 or 32 is
/// refused before anything is sent.
#[tokio::test(flavor = "multi_thread")]
async fn bridge_doc_save_forwards_targa_bits() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;
    let saved = json_of(&call(&client, "doc_save", json!({"path": "out.tga", "tgaBits": 24})).await);
    assert_eq!(saved, json!({"saved": {"path": "out.tga", "tgaBits": 24}}));
    let r = call(&client, "doc_save", json!({"path": "out.tga", "tgaBits": 16})).await;
    assert_eq!(r.is_error, Some(true), "{}", text(&r));
    assert!(text(&r).contains("24 or 32"), "{}", text(&r));
    client.cancel().await.unwrap();
    app.abort();
}

/// Headless `doc_save`/`doc_export` write the TGA bits per pixel asked for (byte 16 of the
/// header); unset, a document with an alpha channel is written as 32-bit.
#[tokio::test(flavor = "multi_thread")]
async fn headless_doc_save_writes_targa_bits() {
    let dir = tmp("tga-bits");
    let client = connect(headless_in(&dir)).await;
    call(&client, "doc_new", json!({"width": 16, "height": 8, "background": "white"})).await;
    for id in ["select.all", "select.saveSelection"] {
        let r = call(&client, "command_run", json!({"id": id, "params": {}})).await;
        assert_ne!(r.is_error, Some(true), "{}", text(&r));
    }
    for (tool, params, bpp) in [
        ("doc_export", json!({"path": "auto.tga"}), 32),
        ("doc_export", json!({"path": "flat.tga", "tgaBits": 24}), 24),
        ("doc_save", json!({"path": "alpha.tga", "tgaBits": 32}), 32),
    ] {
        let r = call(&client, tool, params.clone()).await;
        assert_ne!(r.is_error, Some(true), "{params}: {}", text(&r));
        let bytes = std::fs::read(dir.join(params["path"].as_str().unwrap())).unwrap();
        assert_eq!(bytes[16], bpp, "{params}");
    }
    let r = call(&client, "doc_export", json!({"path": "bad.tga", "tgaBits": 8})).await;
    assert_eq!(r.is_error, Some(true), "{}", text(&r));
    assert!(!dir.join("bad.tga").exists());
    client.cancel().await.unwrap();
    cleanup(&dir);
}

/// `ddsCompression` and `ddsMipmaps` reach the app's `app.save` through the bridge; an unknown
/// compression is refused before anything is sent.
#[tokio::test(flavor = "multi_thread")]
async fn bridge_doc_save_forwards_dds_options() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;
    let saved = json_of(&call(&client, "doc_save", json!({"path": "out.dds", "ddsCompression": "DXT5", "ddsMipmaps": true})).await);
    assert_eq!(saved, json!({"saved": {"path": "out.dds", "ddsCompression": "bc3", "ddsMipmaps": true}}));
    for bad in ["bc7", "bc4", "ATI2"] {
        let r = call(&client, "doc_save", json!({"path": "out.dds", "ddsCompression": bad})).await;
        assert_eq!(r.is_error, Some(true), "{bad}: {}", text(&r));
        assert!(text(&r).contains("ddsCompression"), "{bad}: {}", text(&r));
    }
    client.cancel().await.unwrap();
    app.abort();
}

/// Headless `doc_save`/`doc_export` write the DDS compression (the FourCC, bytes 84–87) and mip
/// count (bytes 28–31) asked for; unset, an uncompressed texture without mipmaps.
#[tokio::test(flavor = "multi_thread")]
async fn headless_doc_save_writes_dds_options() {
    let dir = tmp("dds-options");
    let client = connect(headless_in(&dir)).await;
    call(&client, "doc_new", json!({"width": 16, "height": 8, "background": "white"})).await;
    for (tool, params, fourcc, mips) in [
        ("doc_export", json!({"path": "plain.dds"}), [0; 4], 1),
        ("doc_export", json!({"path": "bc1.dds", "ddsCompression": "bc1"}), *b"DXT1", 1),
        ("doc_save", json!({"path": "bc3.dds", "ddsCompression": "bc3", "ddsMipmaps": true}), *b"DXT5", 5),
    ] {
        let r = call(&client, tool, params.clone()).await;
        assert_ne!(r.is_error, Some(true), "{params}: {}", text(&r));
        let bytes = std::fs::read(dir.join(params["path"].as_str().unwrap())).unwrap();
        assert_eq!((&bytes[84..88], u32::from_le_bytes(bytes[28..32].try_into().unwrap())), (&fourcc[..], mips), "{params}");
    }
    for bad in ["bc7", "bc5", "ati1"] {
        let r = call(&client, "doc_export", json!({"path": "bad.dds", "ddsCompression": bad})).await;
        assert_eq!(r.is_error, Some(true), "{bad}: {}", text(&r));
        assert!(!dir.join("bad.dds").exists(), "{bad}");
    }
    client.cancel().await.unwrap();
    cleanup(&dir);
}

/// TIFF Options (#8827) reach the app's `app.save` through the bridge; a bad compression is
/// refused before anything is sent.
#[tokio::test(flavor = "multi_thread")]
async fn bridge_doc_save_forwards_tiff_options() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;
    let saved = json_of(&call(&client, "doc_save", json!({"path": "out.tif", "tiffCompression": "lzw", "tiffTransparency": false, "tiffPyramid": true})).await);
    assert_eq!(saved, json!({"saved": {"path": "out.tif", "tiffCompression": "lzw", "tiffTransparency": false, "tiffPyramid": true}}));
    for bad in [json!({"path": "out.tif", "tiffCompression": "jpeg"}), json!({"path": "out.tif", "tiffPyramid": "yes"})] {
        let r = call(&client, "doc_save", bad.clone()).await;
        assert_eq!(r.is_error, Some(true), "{bad}: {}", text(&r));
    }
    client.cancel().await.unwrap();
    app.abort();
}

/// Headless `doc_save`/`doc_export` write the TIFF Options asked for (#8827): compression,
/// Save Transparency and Save Image Pyramid.
#[tokio::test(flavor = "multi_thread")]
async fn headless_doc_save_writes_tiff_options() {
    let dir = tmp("tiff-options");
    let client = connect(headless_in(&dir)).await;
    call(&client, "doc_new", json!({"width": 200, "height": 100, "background": "transparent"})).await;
    // (params, compression tag, alpha, directories)
    for (tool, params, compression, alpha, dirs) in [
        ("doc_export", json!({"path": "plain.tif"}), 1, true, 1),
        ("doc_export", json!({"path": "lzw.tif", "tiffCompression": "lzw"}), 5, true, 1),
        ("doc_save", json!({"path": "zip.tif", "tiffCompression": "zip", "tiffTransparency": false}), 8, false, 1),
        ("doc_save", json!({"path": "pyr.tif", "tiffPyramid": true, "tiffTransparency": true}), 1, true, 3),
    ] {
        let r = call(&client, tool, params.clone()).await;
        assert_ne!(r.is_error, Some(true), "{params}: {}", text(&r));
        let bytes = std::fs::read(dir.join(params["path"].as_str().unwrap())).unwrap();
        let info = photocraft_codecs::tiff_info(&bytes).unwrap();
        assert!(info.pages.iter().all(|p| p.compression == compression), "{params}: {:?}", info.pages);
        assert_eq!(info.pages.len(), dirs, "{params}");
        assert_eq!(photocraft_codecs::decode(&bytes).unwrap().layout().has_alpha(), alpha, "{params}");
    }
    for bad in [json!({"path": "bad.tif", "tiffCompression": "jpeg"}), json!({"path": "bad.tif", "tiffTransparency": "off"})] {
        let r = call(&client, "doc_export", bad.clone()).await;
        assert_eq!(r.is_error, Some(true), "{bad}: {}", text(&r));
    }
    assert!(!dir.join("bad.tif").exists());
    client.cancel().await.unwrap();
    cleanup(&dir);
}

/// #8064: headless `doc_save`/`doc_export` take `maximizeCompatibility` for a layered PSD/PSB's
/// merged image: false writes Photoshop's placeholder and says so in resource 1057; unset, the
/// real image. A value that isn't a boolean is refused before anything is written.
#[tokio::test(flavor = "multi_thread")]
async fn headless_doc_save_takes_maximize_compatibility() {
    let dir = tmp("maximize-compat");
    let client = connect(headless_in(&dir)).await;
    call(&client, "doc_new", json!({"width": 64, "height": 32, "background": "white"})).await;
    let r = call(&client, "command_run", json!({"id": "layer.new.layer", "params": {}})).await;
    assert_ne!(r.is_error, Some(true), "{}", text(&r));
    for (tool, params, real) in [
        ("doc_export", json!({"path": "default.psd"}), true),
        ("doc_export", json!({"path": "off.psd", "maximizeCompatibility": false}), false),
        ("doc_save", json!({"path": "off.psb", "maximizeCompatibility": false}), false),
        ("doc_save", json!({"path": "on.psd", "maximizeCompatibility": true}), true),
    ] {
        let r = call(&client, tool, params.clone()).await;
        assert_ne!(r.is_error, Some(true), "{params}: {}", text(&r));
        let bytes = std::fs::read(dir.join(params["path"].as_str().unwrap())).unwrap();
        assert_eq!(craft_psd::PsdFile::from_bytes(&bytes).unwrap().has_real_merged_data(), Some(real), "{params}");
    }
    let r = call(&client, "doc_export", json!({"path": "bad.psd", "maximizeCompatibility": "no"})).await;
    assert_eq!(r.is_error, Some(true), "{}", text(&r));
    assert!(!dir.join("bad.psd").exists());
    client.cancel().await.unwrap();
    cleanup(&dir);
}

/// #8064: `doc_export_layers` takes `maximizeCompatibility` too, for PSD/PSB layer files.
#[tokio::test(flavor = "multi_thread")]
async fn headless_doc_export_layers_takes_maximize_compatibility() {
    let dir = tmp("export-layers-maximize-compat");
    let client = connect(headless_in(&dir)).await;
    json_of(&call(&client, "doc_new", json!({"width": 16, "height": 16, "background": "white", "name": "card"})).await);
    json_of(&call(&client, "command_run", json!({"id": "layer.new.layer", "params": {"name": "Ink"}})).await);
    for (sub, params, real) in
        [("on", json!({"dir": "on", "format": "psd"}), true), ("off", json!({"dir": "off", "format": "psd", "maximizeCompatibility": false}), false)]
    {
        let result = json_of(&call(&client, "doc_export_layers", params.clone()).await);
        assert_eq!(result["count"], 2, "{params}: {result}");
        let files = result["files"].as_array().unwrap();
        assert_eq!(files.len(), 2, "{params}: {result}");
        for file in files {
            let file = file.as_str().unwrap();
            assert!(file.starts_with(sub), "{file}");
            let bytes = std::fs::read(dir.join(file)).unwrap();
            assert_eq!(craft_psd::PsdFile::from_bytes(&bytes).unwrap().has_real_merged_data(), Some(real), "{params}: {file}");
        }
    }
    let r = call(&client, "doc_export_layers", json!({"dir": "bad", "format": "psd", "maximizeCompatibility": "no"})).await;
    assert_eq!(r.is_error, Some(true), "{}", text(&r));
    client.cancel().await.unwrap();
    cleanup(&dir);
}

/// #8064: `maximizeCompatibility` reaches the app's `app.save` through the bridge; unset, nothing
/// is sent and the app's preference decides.
#[tokio::test(flavor = "multi_thread")]
async fn bridge_doc_save_forwards_maximize_compatibility() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;
    let saved = json_of(&call(&client, "doc_save", json!({"path": "out.psd", "maximizeCompatibility": false})).await);
    assert_eq!(saved, json!({"saved": {"path": "out.psd", "maximizeCompatibility": false}}));
    let saved = json_of(&call(&client, "doc_save", json!({"path": "out.psd"})).await);
    assert_eq!(saved, json!({"saved": {"path": "out.psd"}}));
    client.cancel().await.unwrap();
    app.abort();
}

/// An oversized app reply drops the connection with a budget error and never retries the
/// operation on a fresh, authenticated connection.
#[tokio::test(flavor = "multi_thread")]
async fn bridge_response_budget_drops_connection_without_retrying_the_operation() {
    use photocraft_automation::{BridgeClient, budgets::MAX_RESPONSE_BYTES};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let app = tokio::spawn(async move {
        let (sock, _) = listener.accept().await.unwrap();
        let (read, mut write) = sock.into_split();
        let mut reader = BufReader::new(read);
        crate::bridge::serve_handshake(&mut reader, &mut write).await;
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        let request: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(request["method"], "engine.execute");
        let mut oversized = vec![b'x'; MAX_RESPONSE_BYTES];
        // The read limit cuts this multi-byte character in half. Classification must
        // still be a non-retryable budget error, not a UTF-8 transport failure.
        oversized.extend_from_slice("é".as_bytes());
        write.write_all(&oversized).await.unwrap();
        // A retry would connect to this still-live listener. The budget error must return
        // directly instead, without waiting for another authentication exchange.
        let next = tokio::time::timeout(std::time::Duration::from_millis(250), listener.accept()).await;
        assert!(next.is_err(), "oversized reply must not retry the operation");
    });
    let bridge = BridgeClient::new(&addr, CONTROL_TOKEN).unwrap();
    let result = tokio::time::timeout(std::time::Duration::from_secs(5), bridge.call("engine.execute", json!({"command": "command.list"}))).await.unwrap();
    assert!(result.unwrap_err().to_string().contains("bridge response exceeds"));
    app.await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn open_png_and_inspect() {
    let dir = tmp("open");
    let img = photocraft_codecs::Image::from_u8(8, 4, photocraft_codecs::ChannelLayout::Rgb, vec![200; 96]).unwrap();
    let path = dir.join("in.png");
    std::fs::File::create(&path).unwrap().write_all(&photocraft_codecs::encode(&img, photocraft_codecs::Format::Png, &Default::default()).unwrap()).unwrap();
    let client = connect(headless_in(&dir)).await;
    let o = json_of(&call(&client, "doc_open", json!({"path": "in.png"})).await);
    assert_eq!((o["width"].as_u64(), o["height"].as_u64()), (Some(8), Some(4)));
    let px = json_of(&call(&client, "command_run", json!({"id": "document.pixel", "params": {"x": 1, "y": 1}})).await);
    assert!(px.to_string().contains("0.78"), "{px}");
    client.cancel().await.unwrap();
    cleanup(&dir);
}

/// #518, #523: `doc_open` returns why an opened image is incomplete.
#[tokio::test(flavor = "multi_thread")]
async fn open_reports_decode_warnings() {
    let dir = tmp("open-warnings");
    let jpeg = write_image(&dir, "whole.jpg", photocraft_codecs::Format::Jpeg);
    std::fs::write(dir.join("cut.jpg"), &jpeg[..jpeg.len() - 4]).unwrap();
    // Two 1x1 frames.
    let mut gif = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xFF\xFF\xFF".to_vec();
    for _ in 0..2 {
        gif.extend_from_slice(b"\x2C\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0");
    }
    gif.push(0x3B);
    std::fs::write(dir.join("anim.gif"), gif).unwrap();
    let client = connect(headless_in(&dir)).await;
    let warnings = async |path: &str| json_of(&call(&client, "doc_open", json!({"path": path})).await)["warnings"].clone();
    assert_eq!(warnings("whole.jpg").await, json!([]));
    assert_eq!(warnings("cut.jpg").await, json!(["JPEG data ends early (the file is truncated or damaged); part of the image is missing"]));
    assert_eq!(warnings("anim.gif").await, json!(["only the first of 2 frames was imported"]));
    client.cancel().await.unwrap();
    cleanup(&dir);
}

fn write_image(dir: &std::path::Path, name: &str, format: photocraft_codecs::Format) -> Vec<u8> {
    let img = photocraft_codecs::Image::from_u8(16, 8, photocraft_codecs::ChannelLayout::Rgb, (0..384).map(|i| (i * 7 % 251) as u8).collect()).unwrap();
    let bytes = photocraft_codecs::encode(&img, format, &Default::default()).unwrap();
    std::fs::write(dir.join(name), &bytes).unwrap();
    bytes
}

#[tokio::test(flavor = "multi_thread")]
async fn affinity_preview_warns_and_requires_a_new_save_path() {
    let dir = tmp("affinity-preview");
    let png = write_image(&dir, "preview.png", photocraft_codecs::Format::Png);
    // Synthetic v12 envelope; the native document graph is intentionally absent.
    let mut bytes = vec![0; 72];
    bytes[..4].copy_from_slice(b"\x00\xffKA");
    bytes[4..6].copy_from_slice(&12u16.to_le_bytes());
    bytes[8..12].copy_from_slice(b"nsrP");
    bytes[12..16].copy_from_slice(b"#Inf");
    bytes[24..32].copy_from_slice(&72u64.to_le_bytes());
    bytes[64..68].copy_from_slice(b"Prot");
    bytes.extend(b"\xff\xff\xff\xffThmb");
    bytes.extend(1u32.to_le_bytes());
    bytes.extend((png.len() as u32 + 13).to_le_bytes());
    bytes.extend(29u32.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend((png.len() as u32).to_le_bytes());
    bytes.push(1);
    bytes.extend(png);
    std::fs::write(dir.join("source.af"), &bytes).unwrap();
    // A renamed layered extension must not bypass source protection.
    std::fs::write(dir.join("renamed.psd"), &bytes).unwrap();
    let client = connect(headless_in(&dir)).await;
    for name in ["source.af", "renamed.psd"] {
        let opened = json_of(&call(&client, "doc_open", json!({"path": name})).await);
        assert!(opened["warnings"].to_string().contains("only its embedded 16×8 PNG preview"));
        assert_eq!(opened["width"], 16);
        let refused = call(&client, "doc_save", json!({})).await;
        assert_eq!(refused.is_error, Some(true), "{}", text(&refused));
        assert!(text(&refused).contains("pass `path`"), "{}", text(&refused));
        let native = call(&client, "doc_save", json!({"path": "source.af"})).await;
        assert_eq!(native.is_error, Some(true));
        assert!(text(&native).contains("Affinity export"));
        assert_eq!(std::fs::read(dir.join(name)).unwrap(), bytes);
    }
    json_of(&call(&client, "doc_save", json!({"path": "copy.pcraft"})).await);
    assert_eq!(json_of(&call(&client, "doc_save", json!({})).await)["path"], "copy.pcraft");
    assert_eq!(std::fs::read(dir.join("source.af")).unwrap(), bytes);
    client.cancel().await.unwrap();
    cleanup(&dir);
}

/// A save without `path` writes back only to a layered file in its own format (#416).
#[tokio::test(flavor = "multi_thread")]
async fn save_without_path_never_flattens_over_the_opened_file() {
    let dir = tmp("save-in-place");
    let png = write_image(&dir, "seed.png", photocraft_codecs::Format::Png);
    let jpg = write_image(&dir, "seed.jpg", photocraft_codecs::Format::Jpeg);
    let client = connect(headless_in(&dir)).await;
    let refused = |r: &CallToolResult| r.is_error == Some(true) && text(r).contains("pass `path`");

    // A flat file, edited or not, is left unchanged.
    json_of(&call(&client, "doc_open", json!({"path": "seed.png"})).await);
    json_of(&call(&client, "command_run", json!({"id": "layer.newAdjustmentLayer.curves", "params": {"points": [[0, 0], [128, 170], [255, 255]]}})).await);
    let r = call(&client, "doc_save", json!({})).await;
    assert!(refused(&r), "{}", text(&r));
    assert_eq!(std::fs::read(dir.join("seed.png")).unwrap(), png);
    json_of(&call(&client, "doc_open", json!({"path": "seed.jpg"})).await);
    let r = call(&client, "doc_save", json!({})).await;
    assert!(refused(&r), "{}", text(&r));
    assert_eq!(std::fs::read(dir.join("seed.jpg")).unwrap(), jpg);

    // An explicit path, even the opened file's own, still writes and reports what was lost.
    let r = json_of(&call(&client, "doc_save", json!({"path": "seed.jpg"})).await);
    assert!(r["warnings"].to_string().contains("lossy"), "{r}");

    // A layered file saves in place in its own format, but not converted over itself.
    json_of(&call(&client, "doc_select", json!({"index": 0})).await);
    json_of(&call(&client, "doc_save", json!({"path": "layered.psd"})).await);
    json_of(&call(&client, "doc_open", json!({"path": "layered.psd"})).await);
    let psd = std::fs::read(dir.join("layered.psd")).unwrap();
    let r = call(&client, "doc_save", json!({"format": "png"})).await;
    assert!(refused(&r), "{}", text(&r));
    assert_eq!(std::fs::read(dir.join("layered.psd")).unwrap(), psd);
    assert_eq!(json_of(&call(&client, "doc_save", json!({})).await)["path"], "layered.psd");
    assert!(photocraft_io::is_psd(&std::fs::read(dir.join("layered.psd")).unwrap()));

    // Once saved as .pcraft, a flat-born document saves in place there.
    json_of(&call(&client, "doc_select", json!({"index": 0})).await);
    json_of(&call(&client, "doc_save", json!({"path": "work.pcraft"})).await);
    assert_eq!(json_of(&call(&client, "doc_save", json!({})).await)["path"], "work.pcraft");
    assert_eq!(std::fs::read(dir.join("seed.png")).unwrap(), png);

    // A template opens untitled, without its path.
    std::fs::write(dir.join("card.psdt"), &psd).unwrap();
    assert_eq!(json_of(&call(&client, "doc_open", json!({"path": "card.psdt"})).await)["name"], "Untitled-1");
    let r = call(&client, "doc_save", json!({})).await;
    assert!(refused(&r), "{}", text(&r));
    assert_eq!(std::fs::read(dir.join("card.psdt")).unwrap(), psd);
    client.cancel().await.unwrap();
    cleanup(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn ordered_read_roots_preserve_save_identity_over_mcp() {
    let base = tmp("ordered-read-roots");
    let library = base.join("library");
    let work = base.join("work");
    for (root, width, background) in [(&library, 11, "white"), (&work, 7, "black")] {
        std::fs::create_dir_all(root).unwrap();
        let mut fixture = photocraft_automation::Headless::new();
        fixture.command_run("file.new", json!({"width": width, "height": 5, "background": background})).unwrap();
        fixture.command_run("layer.new.layer", json!({"name": "Source marker"})).unwrap();
        let bytes = photocraft_automation::files::save_bytes(&fixture.session.active().unwrap().doc, "same.pcraft", None, &Default::default()).unwrap().0;
        std::fs::write(root.join("same.pcraft"), bytes).unwrap();
    }
    let original_library = std::fs::read(library.join("same.pcraft")).unwrap();
    let original_work = std::fs::read(work.join("same.pcraft")).unwrap();
    let workspace = AuthorizedWorkspace::with_read_roots([library.as_path(), work.as_path()], Some(work.as_path())).unwrap();
    let client = connect(PhotocraftMcp::headless_with_workspace(workspace)).await;

    assert_eq!(json_of(&call(&client, "doc_open", json!({"path": "same.pcraft"})).await)["width"], 11);
    json_of(&call(&client, "command_run", json!({"id": "layer.new.layer", "params": {"name": "Library edit"}})).await);
    let before = json_of(&call(&client, "session_list", json!({})).await);
    assert!(before["documents"][0]["path"].is_null());
    assert_eq!(before["documents"][0]["dirty"], true);
    let denied = call(&client, "doc_save", json!({})).await;
    assert_eq!(denied.is_error, Some(true));
    assert!(text(&denied).contains("pass `path`"), "{}", text(&denied));
    assert_eq!(json_of(&call(&client, "session_list", json!({})).await), before);
    assert_eq!(std::fs::read(library.join("same.pcraft")).unwrap(), original_library);
    assert_eq!(std::fs::read(work.join("same.pcraft")).unwrap(), original_work);

    json_of(&call(&client, "doc_save", json!({"path": "same.pcraft"})).await);
    json_of(&call(&client, "command_run", json!({"id": "layer.new.layer", "params": {"name": "Work edit"}})).await);
    assert_eq!(json_of(&call(&client, "doc_save", json!({})).await)["path"], "same.pcraft");
    let reopened = json_of(&call(&client, "doc_open", json!({"path": work.join("same.pcraft").to_string_lossy()})).await);
    assert_eq!(reopened["width"], 11);
    assert_eq!(json_of(&call(&client, "doc_inspect", json!({})).await)["layers"][0]["name"], "Work edit");
    assert_eq!(json_of(&call(&client, "session_list", json!({})).await)["documents"][0]["dirty"], false);
    assert_eq!(std::fs::read(library.join("same.pcraft")).unwrap(), original_library);
    assert_ne!(std::fs::read(work.join("same.pcraft")).unwrap(), original_work);
    client.cancel().await.unwrap();
    cleanup(&base);
}

#[tokio::test(flavor = "multi_thread")]
async fn filesystem_policy_rejects_absolute_and_escaping_paths_before_effects() {
    let base = tmp("filesystem-policy");
    let root = base.join("workspace");
    let outside = base.join("outside");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    let img = photocraft_codecs::Image::from_u8(4, 3, photocraft_codecs::ChannelLayout::Rgb, vec![42; 36]).unwrap();
    let bytes = photocraft_codecs::encode(&img, photocraft_codecs::Format::Png, &Default::default()).unwrap();
    std::fs::write(root.join("inside.png"), bytes).unwrap();
    let client = connect(headless_in(&root)).await;

    assert_ne!(call(&client, "doc_open", json!({"path": "inside.png"})).await.is_error, Some(true));
    // An absolute path beneath the root is the same file (#2176).
    let inside = call(&client, "doc_open", json!({"path": root.join("inside.png").to_string_lossy()})).await;
    assert_ne!(inside.is_error, Some(true), "{}", text(&inside));
    let absolute = outside.join("absolute.png");
    let response = call(&client, "doc_save", json!({"path": absolute.to_string_lossy()})).await;
    assert_eq!(response.is_error, Some(true));
    assert!(text(&response).contains("automation path rejected"), "{}", text(&response));
    assert!(!absolute.exists());

    for path in ["../outside/traversal.png", "..\\outside\\mixed.png", "C:/outside/prefix.png", ""] {
        let response = call(&client, "doc_save", json!({"path": path})).await;
        assert_eq!(response.is_error, Some(true), "path {path:?}: {}", text(&response));
    }
    assert!(!outside.join("traversal.png").exists());
    assert!(!outside.join("mixed.png").exists());

    let response = call(&client, "command_run", json!({"id": "layer.smartObjects.exportContents", "params": {"path": "outside.bin"}})).await;
    assert_eq!(response.is_error, Some(true));
    assert!(text(&response).contains("ambient filesystem paths"), "{}", text(&response));
    client.cancel().await.unwrap();
    cleanup(&base);
}

/// #2810: a file from the read root places as a Smart Object layer; `file.placeEmbedded` itself
/// stays refused, so `doc_place` is the only way in and the root is still the scope.
#[tokio::test(flavor = "multi_thread")]
async fn doc_place_is_capability_scoped() {
    let base = tmp("place");
    let root = base.join("workspace");
    let outside = base.join("outside");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    let img = photocraft_codecs::Image::from_u8(8, 6, photocraft_codecs::ChannelLayout::Rgb, vec![42; 144]).unwrap();
    let bytes = photocraft_codecs::encode(&img, photocraft_codecs::Format::Png, &Default::default()).unwrap();
    std::fs::write(root.join("inside.png"), &bytes).unwrap();
    std::fs::write(outside.join("outside.png"), bytes).unwrap();
    let client = connect(headless_in(&root)).await;

    json_of(&call(&client, "doc_new", json!({"width": 40, "height": 30})).await);
    let placed = call(&client, "doc_place", json!({"path": "inside.png", "center": [10, 10]})).await;
    assert_ne!(placed.is_error, Some(true), "{}", text(&placed));
    let layers = json_of(&call(&client, "doc_inspect", json!({})).await)["layers"].as_array().unwrap().len();
    assert_eq!(layers, 2, "the placed layer is in the document");
    // An absolute path beneath the root is the same file (#2176), so it places too; outside it,
    // nothing.
    let inside = call(&client, "doc_place", json!({"path": root.join("inside.png").to_string_lossy()})).await;
    assert_ne!(inside.is_error, Some(true), "{}", text(&inside));
    let placed = json_of(&call(&client, "doc_inspect", json!({})).await)["layers"].as_array().unwrap().len();
    assert_eq!(placed, 3, "the absolute path beneath the root places as well");
    let refused = call(&client, "doc_place", json!({"path": outside.join("outside.png").to_string_lossy()})).await;
    assert_eq!(refused.is_error, Some(true));
    assert!(text(&refused).contains("must be inside an automation read root"), "{}", text(&refused));
    let after = json_of(&call(&client, "doc_inspect", json!({})).await)["layers"].as_array().unwrap().len();
    assert_eq!(after, placed, "nothing outside the root was placed");
    // The ambient command keeps its refusal: the capability-scoped method is the only way in.
    let ambient = call(&client, "command_run", json!({"id": "file.placeEmbedded", "params": {"path": "inside.png"}})).await;
    assert_eq!(ambient.is_error, Some(true));
    assert!(text(&ambient).contains("ambient filesystem paths"), "{}", text(&ambient));
    client.cancel().await.unwrap();
    cleanup(&base);
}

/// #8061: Replace Contents reads from the read root through `doc_replace_smart_object`; the
/// ambient `layer.smartObjects.replaceContents` stays refused.
#[tokio::test(flavor = "multi_thread")]
async fn doc_replace_smart_object_is_capability_scoped() {
    let base = tmp("replace-so");
    let root = base.join("workspace");
    let outside = base.join("outside");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    let img = photocraft_codecs::Image::from_u8(8, 6, photocraft_codecs::ChannelLayout::Rgb, vec![42; 144]).unwrap();
    let bytes = photocraft_codecs::encode(&img, photocraft_codecs::Format::Png, &Default::default()).unwrap();
    std::fs::write(root.join("inside.png"), &bytes).unwrap();
    std::fs::write(outside.join("outside.png"), bytes).unwrap();
    let client = connect(headless_in(&root)).await;

    json_of(&call(&client, "doc_new", json!({"width": 40, "height": 30})).await);
    let placed = json_of(&call(&client, "doc_place", json!({"path": "inside.png"})).await);
    let layer = placed["layer"].clone();
    let replaced = call(&client, "doc_replace_smart_object", json!({"path": "inside.png", "layer": layer})).await;
    assert_ne!(replaced.is_error, Some(true), "{}", text(&replaced));
    let refused = call(&client, "doc_replace_smart_object", json!({"path": outside.join("outside.png").to_string_lossy(), "layer": layer})).await;
    assert_eq!(refused.is_error, Some(true));
    assert!(text(&refused).contains("must be inside an automation read root"), "{}", text(&refused));
    let ambient = call(&client, "command_run", json!({"id": "layer.smartObjects.replaceContents", "params": {"path": "inside.png", "layer": layer}})).await;
    assert_eq!(ambient.is_error, Some(true));
    assert!(text(&ambient).contains("ambient filesystem paths"), "{}", text(&ambient));
    client.cancel().await.unwrap();
    cleanup(&base);
}

/// #3216: the export half of #2810. The write root scopes both exports, the read root the CSV,
/// and the three ambient commands keep their refusal.
#[tokio::test(flavor = "multi_thread")]
async fn doc_exports_and_data_set_import_are_capability_scoped() {
    let base = tmp("export");
    let root = base.join("workspace");
    std::fs::create_dir_all(&root).unwrap();
    let client = connect(headless_in(&root)).await;

    json_of(&call(&client, "doc_new", json!({"width": 10, "height": 6, "background": "white", "name": "card"})).await);
    let inspected = json_of(&call(&client, "doc_inspect", json!({})).await);
    let layer = inspected["layers"][0]["id"].clone();
    json_of(
        &call(&client, "command_run", json!({"id": "image.variables.define", "params": {"defs": [{"name": "show", "layer": layer, "type": "visibility"}]}}))
            .await,
    );
    json_of(
        &call(
            &client,
            "command_run",
            json!({"id": "image.variables.dataSets", "params": {"dataSets": [
                {"name": "one", "values": [{"variable": "show", "kind": "visibility", "value": true}]},
                {"name": "two", "values": [{"variable": "show", "kind": "visibility", "value": false}]},
            ]}}),
        )
        .await,
    );

    let params = json!({"dir": "layers", "prefix": "card"});
    let refused = call(&client, "doc_export_layers", params.clone()).await;
    assert_eq!(refused.is_error, Some(true), "{}", text(&refused));
    assert!(text(&refused).contains("Layers to Files needs a document with multiple layers."), "{}", text(&refused));
    let layers_dir = root.join("layers");
    assert!(!layers_dir.exists() || std::fs::read_dir(&layers_dir).unwrap().next().is_none());

    json_of(&call(&client, "command_run", json!({"id": "layer.new.layer", "params": {"name": "Ink"}})).await);
    let layers = call(&client, "doc_export_layers", params).await;
    assert_ne!(layers.is_error, Some(true), "{}", text(&layers));
    assert_eq!(json_of(&layers)["count"], 2, "{}", text(&layers));
    assert_eq!(std::fs::read_dir(layers_dir).unwrap().count(), 2);
    let sets = call(&client, "doc_export_data_sets", json!({"dir": "sets"})).await;
    assert_ne!(sets.is_error, Some(true), "{}", text(&sets));
    assert_eq!(json_of(&sets)["count"], 2, "{}", text(&sets));
    assert_eq!(std::fs::read_dir(root.join("sets")).unwrap().count(), 2);
    // The MCP tool takes `extension` (deny_unknown_fields) and writes `.PSD` files.
    let upper = call(&client, "doc_export_data_sets", json!({"dir": "upper", "extension": ".PSD"})).await;
    assert_ne!(upper.is_error, Some(true), "{}", text(&upper));
    assert!(json_of(&upper)["files"].as_array().unwrap().iter().all(|f| f.as_str().unwrap().ends_with(".PSD")), "{}", text(&upper));
    // A colliding template is refused before any file of the batch is written.
    let clash = call(&client, "doc_export_data_sets", json!({"dir": "clash", "naming": "{document}"})).await;
    assert_eq!(clash.is_error, Some(true), "{}", text(&clash));
    assert_eq!(std::fs::read_dir(root.join("clash")).unwrap().count(), 0);
    // A CSV from the read root.
    std::fs::write(root.join("sets.csv"), "Data Set,show\none,true\n").unwrap();
    let imported = call(&client, "doc_import_data_sets", json!({"path": "sets.csv"})).await;
    assert_ne!(imported.is_error, Some(true), "{}", text(&imported));
    assert_eq!(json_of(&imported)["imported"], 1, "{}", text(&imported));

    // Outside the roots nothing happens at all.
    let escaped = call(&client, "doc_export_layers", json!({"dir": base.join("escaped").to_string_lossy()})).await;
    assert_eq!(escaped.is_error, Some(true), "{}", text(&escaped));
    assert!(!base.join("escaped").exists());
    std::fs::write(base.join("outside.csv"), "Data Set,show\none,true\n").unwrap();
    let outside = call(&client, "doc_import_data_sets", json!({"path": base.join("outside.csv").to_string_lossy()})).await;
    assert_eq!(outside.is_error, Some(true), "{}", text(&outside));
    for command in ["file.export.layersToFiles", "file.export.dataSetsAsFiles", "file.import.variableDataSets"] {
        let refused = call(&client, "command_run", json!({"id": command, "params": {}})).await;
        assert_eq!(refused.is_error, Some(true), "{command}");
        assert!(text(&refused).contains("ambient filesystem paths"), "{}", text(&refused));
    }
    client.cancel().await.unwrap();
    cleanup(&base);
}

/// Skipped-layer details survive the MCP tool result, including the all-skipped case.
#[tokio::test(flavor = "multi_thread")]
async fn doc_export_layers_reports_skipped_layers() {
    let base = tmp("skipped-layers");
    let client = connect(headless_in(&base)).await;
    json_of(&call(&client, "doc_new", json!({"width": 4, "height": 4, "background": "white", "name": "card"})).await);
    let background = json_of(&call(&client, "doc_inspect", json!({})).await)["layers"][0]["id"].clone();
    let adjustment = json_of(&call(&client, "command_run", json!({"id": "layer.newAdjustmentLayer.levels"})).await)["layer"].clone();
    json_of(&call(&client, "command_run", json!({"id": "layer.setProps", "params": {"name": "Levels/α"}})).await);
    let hidden = json_of(&call(&client, "command_run", json!({"id": "layer.new.layer", "params": {"name": "Hidden"}})).await)["layer"].clone();
    json_of(&call(&client, "command_run", json!({"id": "layer.setProps", "params": {"visible": false}})).await);
    let result = json_of(&call(&client, "doc_export_layers", json!({"dir": "layers"})).await);
    assert_eq!(result["count"], 2);
    assert_eq!(result["files"], json!(["layers/card_0001_Levels_α.png", "layers/card_0002_Background.png"]));
    assert_eq!(
        result["skipped"],
        json!([
            {"layer": hidden, "name": "Hidden", "reason": "hidden by visibleOnly"}
        ])
    );
    let all = json_of(&call(&client, "doc_export_layers", json!({"dir": "all", "visible_only": false})).await);
    assert_eq!(all["count"], 3);
    assert_eq!(all["skipped"].as_array().unwrap().len(), 0);
    assert_eq!(std::fs::read_dir(base.join("layers")).unwrap().count(), 2);
    assert_eq!(std::fs::read_dir(base.join("all")).unwrap().count(), 3);
    // Every top-level layer is still accounted for when none can be exported.
    json_of(&call(&client, "command_run", json!({"id": "layer.setProps", "params": {"layer": background, "visible": false}})).await);
    json_of(&call(&client, "command_run", json!({"id": "layer.setProps", "params": {"layer": adjustment, "visible": false}})).await);
    let none = json_of(&call(&client, "doc_export_layers", json!({"dir": "none"})).await);
    assert_eq!(none["files"], json!([]));
    assert_eq!(none["count"], 0);
    assert_eq!(none["skipped"].as_array().unwrap().len(), 3);
    assert_eq!(std::fs::read_dir(base.join("none")).unwrap().count(), 0);
    client.cancel().await.unwrap();
    cleanup(&base);
}

/// The template workflow stays in memory, including saving nested contents back to the parent.
#[tokio::test(flavor = "multi_thread")]
async fn embedded_smart_objects_can_be_edited_saved_and_unpacked_without_file_authority() {
    let client = connect(PhotocraftMcp::headless()).await;
    let run = async |id: &str, params: Value| json_of(&call(&client, "command_run", json!({"id": id, "params": params})).await);
    json_of(&call(&client, "doc_new", json!({"width": 16, "height": 12, "background": "white"})).await);
    let outer = run("layer.smartObjects.convertToSmartObject", json!({})).await["layer"].clone();
    // An explicit target works even with a regular pixel layer selected.
    run("layer.new.layer", json!({"name": "Other layer"})).await;
    assert_eq!(run("layer.smartObjects.editContents", json!({"layer": outer})).await["document"], 1);
    // Nest one smart object inside the contents.
    run("layer.smartObjects.convertToSmartObject", json!({})).await;
    assert_eq!(run("layer.smartObjects.editContents", json!({})).await["document"], 2);
    run("layer.setProps", json!({"name": "Edited photo", "opacity": 0.5})).await;
    assert_eq!(run("layer.smartObjects.saveContents", json!({})).await["updated"], true);
    json_of(&call(&client, "doc_close", json!({})).await);
    run("layer.smartObjects.saveContents", json!({})).await;
    json_of(&call(&client, "doc_close", json!({})).await);
    assert_eq!(json_of(&call(&client, "session_list", json!({})).await)["documents"].as_array().unwrap().len(), 1);

    // Reopening the saved nested source proves both in-memory parent updates survived closing.
    run("layer.smartObjects.editContents", json!({"layer": outer})).await;
    run("layer.smartObjects.editContents", json!({})).await;
    let doc = json_of(&call(&client, "doc_inspect", json!({})).await);
    assert_eq!(doc["layers"][0]["name"], "Edited photo");
    assert_eq!(doc["layers"][0]["opacity"], 0.5);
    json_of(&call(&client, "doc_close", json!({})).await);
    json_of(&call(&client, "doc_close", json!({})).await);
    let unpacked = run("layer.smartObjects.convertToLayers", json!({"layer": outer})).await["layer"].clone();
    run("layer.smartObjects.convertToLayers", json!({"layer": unpacked})).await;
    let doc = json_of(&call(&client, "doc_inspect", json!({})).await);
    assert!(doc["layers"].as_array().unwrap().iter().all(|l| l["kind"] == "Pixel"));
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn smart_object_commands_refuse_real_linked_files_without_changing_the_session() {
    use photocraft_engine::doc::{LayerContent, SmartSource};

    let dir = tmp("linked-smart-object");
    let original = write_image(&dir, "external.png", photocraft_codecs::Format::Png);
    let mut session = photocraft_engine::Session::new();
    session.execute("file.new", json!({"width": 16, "height": 8, "background": "white"})).unwrap();
    let layer = session.execute("layer.smartObjects.convertToSmartObject", json!({})).unwrap()["layer"].clone();
    let state = session.active_mut().unwrap();
    let LayerContent::Smart(smart) = &mut std::sync::Arc::make_mut(state.doc_mut()).layers[0].content else { panic!("smart object") };
    smart.source = SmartSource::Linked { path: dir.join("external.png").to_string_lossy().into_owned() };
    std::fs::write(dir.join("parent.pcraft"), photocraft_engine::smart_cmds::encode_source(&state.doc).unwrap()).unwrap();
    let client = connect(headless_in(&dir)).await;
    json_of(&call(&client, "doc_open", json!({"path": "parent.pcraft"})).await);
    let before = json_of(&call(&client, "doc_inspect", json!({})).await);
    for id in ["layer.smartObjects.editContents", "layer.smartObjects.convertToLayers"] {
        let response = call(&client, "command_run", json!({"id": id, "params": {"layer": layer}})).await;
        assert_eq!(response.is_error, Some(true));
        assert!(text(&response).contains("ambient filesystem paths"), "{}", text(&response));
        assert_eq!(json_of(&call(&client, "doc_inspect", json!({})).await), before);
        assert_eq!(json_of(&call(&client, "session_list", json!({})).await)["documents"].as_array().unwrap().len(), 1);
    }
    assert_eq!(std::fs::read(dir.join("external.png")).unwrap(), original);
    client.cancel().await.unwrap();
    cleanup(&dir);
}

// ---------------------------------------------------------------------------
// Bridge mode against a fake control server
// ---------------------------------------------------------------------------

async fn fake_app() -> (String, tokio::task::JoinHandle<Vec<Value>>) {
    fake_app_with_screenshot(None).await
}

/// A fake app on one connection: it authenticates with the real [`ServerHandshake`], then
/// answers the control methods the bridge tests use, returning the requests it saw.
///
/// [`ServerHandshake`]: photocraft_automation::security::ServerHandshake
async fn fake_app_with_screenshot(screenshot_png: Option<Vec<u8>>) -> (String, tokio::task::JoinHandle<Vec<Value>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let h = tokio::spawn(async move {
        let mut seen = Vec::new();
        let mut handshake = photocraft_automation::security::ServerHandshake::new();
        let mut authenticated = false;
        let (sock, _) = listener.accept().await.unwrap();
        let (r, mut w) = sock.into_split();
        let mut lines = BufReader::new(r).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let req: Value = serde_json::from_str(&line).unwrap();
            let id = req["id"].clone();
            let method = req["method"].as_str().unwrap_or("").to_owned();
            let reply = match method.as_str() {
                _ if !authenticated => {
                    let (reply, step) = handshake.reply(&line, CONTROL_TOKEN);
                    authenticated = step == photocraft_automation::security::AuthStep::Authenticated;
                    reply
                }
                "ui.inspect" => {
                    json!({"id": id, "ok": true, "result": {"tool": "brush", "panels": ["layers"]}})
                }
                "engine.execute" => {
                    json!({"id": id, "ok": true, "result": {"ran": req["params"]["command"], "params": req["params"]["params"], "wait": req["params"]["wait"]}})
                }
                "app.save" => json!({"id": id, "ok": true, "result": {"saved": req["params"]}}),
                "engine.commands" => {
                    json!({"id": id, "ok": true, "result": [{"id": "file.new", "label": "New…", "enabled": true}]})
                }
                "ui.pointer" => json!({"id": id, "ok": true, "result": req["params"]}),
                "ui.screenshot" => {
                    let bytes = screenshot_png.clone().unwrap_or_else(|| {
                        let img = photocraft_codecs::Image::from_u8(40, 20, photocraft_codecs::ChannelLayout::Rgba, vec![9; 3200]).unwrap();
                        photocraft_codecs::encode(&img, photocraft_codecs::Format::Png, &Default::default()).unwrap()
                    });
                    let png = base64::engine::general_purpose::STANDARD.encode(bytes);
                    json!({"id": id, "ok": true, "result": {"mimeType": "image/png", "base64": png}})
                }
                _ => json!({"id": id, "ok": false, "error": format!("unknown tool `{method}`")}),
            };
            // A stale line first, to check id matching.
            w.write_all(b"{\"id\":999999,\"ok\":true,\"result\":null}\n").await.unwrap();
            w.write_all(format!("{reply}\n").as_bytes()).await.unwrap();
            seen.push(req);
        }
        seen
    });
    (addr, h)
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_forwards_to_control_protocol() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;

    let ui = json_of(&call(&client, "ui_inspect", json!({})).await);
    assert_eq!(ui["tool"], "brush");
    let r = json_of(&call(&client, "command_run", json!({"id": "layer.new.layer", "params": {"name": "X"}})).await);
    assert_eq!(r["ran"], "layer.new.layer");
    let inspected = json_of(&call(&client, "doc_inspect", json!({"index": 1})).await);
    assert_eq!(inspected["ran"], "document.inspect");
    assert_eq!(inspected["params"], json!({"document": 1}));
    let l = json_of(&call(&client, "command_list", json!({})).await);
    assert_eq!(l[0]["id"], "file.new");
    let shot = call(&client, "ui_screenshot", json!({"max_side": 20})).await;
    let img = shot.content.iter().find_map(|c| c.as_image()).expect("image");
    let png = base64::engine::general_purpose::STANDARD.decode(&img.data).unwrap();
    assert_eq!(photocraft_codecs::decode(&png).unwrap().dimensions(), (20, 10));
    let e = call(&client, "control_call", json!({"method": "bogus.method"})).await;
    assert_eq!(e.is_error, Some(true));
    assert!(text(&e).contains("unknown tool"));
    let r = call(&client, "doc_select", json!({"index": 0})).await;
    assert_eq!(r.is_error, Some(true));

    client.cancel().await.unwrap();
    app.abort();
}

/// #1007: an edit whose reply is lost is not resent, and the next call reconnects and
/// authenticates again.
#[tokio::test(flavor = "multi_thread")]
async fn bridge_lost_reply_does_not_replay_an_edit_and_next_call_reconnects() {
    use photocraft_automation::{BridgeClient, Headless};
    use std::time::Duration;

    tokio::time::timeout(Duration::from_secs(5), async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let app = tokio::spawn(async move {
            let mut backend = Headless::new();
            backend.handle("doc.new", json!({"width": 8, "height": 8})).unwrap();
            let initial_layers = backend.session.active().unwrap().doc.layer_count();
            let initial_history = backend.session.active().unwrap().history.past_len();
            let mut seen = Vec::new();
            for connection in 0..2 {
                let (socket, _) = listener.accept().await.unwrap();
                let (read, mut write) = socket.into_split();
                let mut reader = BufReader::new(read);
                crate::bridge::serve_handshake(&mut reader, &mut write).await;
                let mut line = String::new();
                reader.read_line(&mut line).await.unwrap();
                let request: Value = serde_json::from_str(&line).unwrap();
                seen.push(request["params"]["command"].as_str().unwrap().to_owned());
                let result = backend.handle(request["method"].as_str().unwrap(), request["params"].clone()).unwrap();
                if connection == 0 {
                    // The edit has completed, but both socket halves close before its reply.
                    continue;
                }
                let reply = json!({"id": request["id"], "ok": true, "result": result});
                write.write_all(format!("{reply}\n").as_bytes()).await.unwrap();
            }
            let document = backend.session.active().unwrap();
            assert_eq!(document.doc.layer_count(), initial_layers + 1, "the edit was applied once");
            assert_eq!(document.history.past_len(), initial_history + 1, "one undo step");
            seen
        });
        let bridge = BridgeClient::new(&addr, CONTROL_TOKEN).unwrap();
        let result = bridge.call("engine.execute", json!({"command": "layer.new.layer", "params": {"name": "Once"}})).await;
        let error = result.unwrap_err().to_string();
        assert!(error.contains("operation may have completed"), "{error}");
        assert!(error.contains("inspect"), "{error}");
        let document = bridge.call("engine.execute", json!({"command": "document.inspect"})).await.unwrap();
        assert_eq!(document["layers"].as_array().unwrap().len(), 2);
        assert_eq!(app.await.unwrap(), ["layer.new.layer", "document.inspect"]);
    })
    .await
    .expect("bridge lost-reply regression must finish");
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_previews_downscale_before_enforcing_the_png_budget() {
    use photocraft_automation::budgets::MAX_PNG_BYTES;

    let (width, height) = (1400, 1000);
    let mut pixels = vec![0; width * height * 4];
    let mut state = 0x6d2b_79f5_u32;
    for pixel in &mut pixels {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        *pixel = state as u8;
    }
    let image = photocraft_codecs::Image::from_u8(width as u32, height as u32, photocraft_codecs::ChannelLayout::Rgba, pixels).unwrap();
    let source_png = photocraft_codecs::encode(&image, photocraft_codecs::Format::Png, &Default::default()).unwrap();
    assert!(source_png.len() > MAX_PNG_BYTES, "fixture must exceed the PNG budget");

    let (addr, app) = fake_app_with_screenshot(Some(source_png)).await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;

    for (tool, args) in [("ui_screenshot", json!({"max_side": 32})), ("doc_render_preview", json!({"max_side": 32}))] {
        let reply = call(&client, tool, args).await;
        assert_ne!(reply.is_error, Some(true), "{tool}: {}", text(&reply));
        let img = reply.content.iter().find_map(|content| content.as_image()).expect("preview image");
        let png = base64::engine::general_purpose::STANDARD.decode(&img.data).unwrap();
        assert!(png.len() <= MAX_PNG_BYTES, "{tool} returned {} bytes", png.len());
        let decoded = photocraft_codecs::decode(&png).unwrap();
        assert_eq!(decoded.dimensions(), (32, 22), "{tool}");
    }

    let full_size = call(&client, "ui_screenshot", json!({})).await;
    assert_eq!(full_size.is_error, Some(true));
    assert!(text(&full_size).contains("automation PNG exceeds"), "{}", text(&full_size));

    client.cancel().await.unwrap();
    app.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_previews_reject_document_indices() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;
    let mut errors = Vec::new();
    for tool in ["ui_screenshot", "doc_render_preview"] {
        let args = json!({"index": 0, "max_side": 20}).as_object().unwrap().clone();
        let result = client.call_tool(CallToolRequestParams::new(tool).with_arguments(args)).await;
        let error = match result {
            Err(error) => Some(error.to_string()),
            Ok(reply) if reply.is_error == Some(true) => Some(text(&reply)),
            Ok(_) => None,
        };
        errors.push((tool, error));

        let reply = call(&client, tool, json!({"max_side": 20})).await;
        assert_ne!(reply.is_error, Some(true), "{tool}: {}", text(&reply));
        let image = reply.content.iter().find_map(|content| content.as_image()).expect("screenshot");
        let png = base64::engine::general_purpose::STANDARD.decode(&image.data).unwrap();
        assert_eq!(photocraft_codecs::decode(&png).unwrap().dimensions(), (20, 10), "{tool}");
    }
    let tools = client.list_all_tools().await.unwrap();
    let schema = &tools.iter().find(|tool| tool.name == "ui_screenshot").unwrap().input_schema;
    client.cancel().await.unwrap();
    let seen = tokio::time::timeout(std::time::Duration::from_secs(5), app).await.unwrap().unwrap();

    assert!(errors.iter().all(|(_, error)| error.as_ref().is_some_and(|error| error.contains("index"))), "{errors:?}");
    assert_eq!(seen.iter().filter(|request| request["method"] == "ui.screenshot").count(), 2, "rejected indices must not reach the app");
    assert!(schema["properties"].get("index").is_none(), "{schema:?}");
    assert!(schema["properties"].get("max_side").is_some(), "{schema:?}");
    assert_eq!(schema.get("additionalProperties"), Some(&json!(false)));
}

pub(super) const HEADLESS_FILE_TOOLS: [(&str, &str); 5] = [
    ("doc_place", "path"),
    ("doc_replace_smart_object", "path"),
    ("doc_import_data_sets", "path"),
    ("doc_export_layers", "dir"),
    ("doc_export_data_sets", "dir"),
];

#[tokio::test(flavor = "multi_thread")]
async fn bridge_hides_and_refuses_headless_file_tools() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;
    // Open the mock app's single connection so it can report everything it saw.
    assert_eq!(call(&client, "ui_inspect", json!({})).await.is_error, Some(false));
    let tools = client.list_all_tools().await.unwrap();
    for (name, argument) in HEADLESS_FILE_TOOLS {
        assert!(!tools.iter().any(|tool| tool.name == name), "{name}");
        for params in [json!({(argument): "example"}), json!({(argument): "example", "index": 1})] {
            let result = call(&client, name, params).await;
            assert_eq!(result.is_error, Some(true), "{name}: {}", text(&result));
            assert!(text(&result).contains("headless"), "{name}: {}", text(&result));
        }
    }
    client.cancel().await.unwrap();
    let seen = tokio::time::timeout(std::time::Duration::from_secs(5), app).await.unwrap().unwrap();
    let commands: Vec<_> =
        seen.iter().filter_map(|request| request["method"].as_str()).filter(|method| !matches!(*method, "auth" | "auth.challenge")).collect();
    assert_eq!(commands, ["ui.inspect"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_previews_preserve_document_indices() {
    let client = connect(PhotocraftMcp::headless()).await;
    json_of(&call(&client, "doc_new", json!({"width": 12, "height": 6, "background": "white"})).await);
    json_of(&call(&client, "doc_new", json!({"width": 6, "height": 12, "background": "black"})).await);
    for (args, dimensions, pixel) in [(json!({"index": 0, "max_side": 6}), (6, 3), [255, 255, 255, 255]), (json!({"max_side": 6}), (3, 6), [0, 0, 0, 255])] {
        let reply = call(&client, "render_preview", args.clone()).await;
        assert_ne!(reply.is_error, Some(true), "{}", text(&reply));
        let image = reply.content.iter().find_map(|content| content.as_image()).expect("preview");
        let alias = call(&client, "doc_render_preview", args).await;
        assert_eq!(alias.is_error, reply.is_error);
        assert_eq!(alias.content.iter().find_map(|item| item.as_image()).expect("legacy preview").data, image.data);
        let png = base64::engine::general_purpose::STANDARD.decode(&image.data).unwrap();
        let image = photocraft_codecs::decode(&png).unwrap();
        assert_eq!(image.dimensions(), dimensions);
        assert!(image.to_rgba8().as_chunks::<4>().0.iter().all(|actual| actual[..] == pixel[..]));
    }
    assert_eq!(json_of(&call(&client, "session_list", json!({})).await)["active"], 1);
    let tools = client.list_all_tools().await.unwrap();
    let schema = &tools.iter().find(|tool| tool.name == "render_preview").unwrap().input_schema;
    assert!(schema["properties"].get("index").is_some(), "{schema:?}");
    client.cancel().await.unwrap();
}

#[test]
fn bridge_rejects_non_loopback() {
    assert!(PhotocraftMcp::bridge("10.0.0.5:7878", CONTROL_TOKEN).is_err());
    assert!(PhotocraftMcp::bridge("127.0.0.1:7878", CONTROL_TOKEN).is_ok());
    assert!(PhotocraftMcp::bridge("localhost:1", CONTROL_TOKEN).is_ok());
    assert!(PhotocraftMcp::bridge("localhost:1", "short").is_err());
}

/// A bridge with the wrong token stops at the app's challenge proof, before any control method.
#[tokio::test(flavor = "multi_thread")]
async fn bridge_rejects_wrong_token_before_control_methods() {
    let (addr, app) = fake_app().await;
    let wrong = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let client = connect(PhotocraftMcp::bridge(&addr, wrong).unwrap()).await;
    let r = call(&client, "ui_inspect", json!({})).await;
    assert_eq!(r.is_error, Some(true));
    // The app's challenge proof does not match the client's token, so nothing more is sent.
    assert!(text(&r).contains("did not prove it holds this control token"), "{}", text(&r));
    client.cancel().await.unwrap();
    app.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_reports_unreachable_app() {
    let client = connect(PhotocraftMcp::bridge("127.0.0.1:1", CONTROL_TOKEN).unwrap()).await;
    let r = call(&client, "ui_inspect", json!({})).await;
    assert_eq!(r.is_error, Some(true));
    assert!(text(&r).contains("--control"), "{}", text(&r));
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn command_batch_description_exposes_non_atomic_semantics_when_tools_are_listed() {
    let client = connect(PhotocraftMcp::headless()).await;
    let tools = client.list_all_tools().await.unwrap();
    let tool = tools.iter().find(|tool| tool.name == "command_batch").expect("command_batch tool");
    let description = tool.description.as_deref().expect("command_batch description");
    for contract in ["in order", "Not an atomic transaction", "first error", "stop_on_error is false", "no rollback"] {
        assert!(description.contains(contract), "command_batch description omits `{contract}`: {description}");
    }
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_edit_parameters_do_not_modify_the_document() {
    let client = connect(PhotocraftMcp::headless()).await;
    json_of(&call(&client, "doc_new", json!({"width": 8, "height": 8})).await);
    let before = json_of(&call(&client, "doc_inspect", json!({})).await);
    for (id, params, expected) in [
        ("image.adjustments.desaturate", json!({"amount": 50}), "unknown parameter"),
        ("image.adjustments.desaturate", json!([]), "object"),
        ("document.pixel", json!({"x": 0}), "y must be a number"),
        ("image.crop", json!({"deleteCroppedPixels": "false"}), "must be true or false"),
    ] {
        let step = json!({"id": id, "params": params});
        let reply = call(&client, "command_run", step.clone()).await;
        assert_eq!(reply.is_error, Some(true), "{id}: {}", text(&reply));
        assert!(text(&reply).contains(expected), "{id}: {}", text(&reply));
        let batch = json_of(&call(&client, "command_batch", json!({"steps": [step]})).await);
        assert_eq!(batch["failed"], 1, "{batch}");
        assert!(batch["results"][0]["error"].as_str().unwrap().contains(expected), "{batch}");
    }
    let after = json_of(&call(&client, "doc_inspect", json!({})).await);
    assert_eq!(after["history"], before["history"]);
    assert_eq!(after["width"], 8);
    assert_eq!(after["height"], 8);
    client.cancel().await.unwrap();
}

/// The headless session's gate is no reason to refuse a crop frame past the canvas: the Crop tool
/// extends the canvas that way, and Reveal All always crops to a frame larger than the canvas.
#[tokio::test(flavor = "multi_thread")]
async fn gated_sessions_still_crop_past_the_canvas() {
    let client = connect(PhotocraftMcp::headless()).await;
    json_of(&call(&client, "doc_new", json!({"width": 8, "height": 8})).await);
    let size = |doc: &Value| (doc["width"].as_u64().unwrap(), doc["height"].as_u64().unwrap());
    let run = |id: &'static str, params: Value| {
        let client = &client;
        async move {
            let reply = call(client, "command_run", json!({"id": id, "params": params})).await;
            assert_ne!(reply.is_error, Some(true), "{id}: {}", text(&reply));
        }
    };
    run("image.crop", json!({"x": -2, "y": 0, "width": 10, "height": 8})).await;
    let extended = size(&json_of(&call(&client, "doc_inspect", json!({})).await));
    assert!(extended.0 > 8, "an extending crop widens the canvas: {extended:?}");
    run("image.crop", json!({"x": 2, "y": 0, "width": 4, "height": 8, "deleteCroppedPixels": false})).await;
    let cropped = size(&json_of(&call(&client, "doc_inspect", json!({})).await));
    assert!(cropped.0 < extended.0, "{cropped:?}");
    run("image.revealAll", json!({})).await;
    let revealed = size(&json_of(&call(&client, "doc_inspect", json!({})).await));
    assert!(revealed.0 > cropped.0, "Reveal All brings the hidden pixels back: {revealed:?}");
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn command_batch_runs_steps_in_order() {
    let client = connect(PhotocraftMcp::headless()).await;
    json_of(&call(&client, "doc_new", json!({"width": 32, "height": 32})).await);
    let r = json_of(
        &call(
            &client,
            "command_batch",
            json!({"steps": [
                {"id": "layer.new.layer", "params": {"name": "One"}},
                {"id": "layer.new.layer", "params": {"name": "Two"}},
                {"id": "no.such.command"},
                {"id": "layer.new.layer", "params": {"name": "Three"}}
            ]}),
        )
        .await,
    );
    assert_eq!(r["completed"], 2);
    assert_eq!(r["failed"], 1);
    let doc = json_of(&call(&client, "doc_inspect", json!({})).await).to_string();
    assert!(doc.contains("\"Two\"") && !doc.contains("\"Three\""));
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn command_batch_step_without_waiting_starts_a_background_job() {
    let client = connect(PhotocraftMcp::headless()).await;
    json_of(&call(&client, "doc_new", json!({"width": 600, "height": 400})).await);
    let blur = json!({"id": "filter.blur.gaussianBlur", "params": {"radius": 40}, "wait": false});
    let r = json_of(
        &call(&client, "command_batch", json!({"steps": [{"id": "layer.new.layer"}, {"id": "edit.fill", "params": {"color": "#808080"}}, blur]})).await,
    );
    assert_eq!(r["completed"], 3, "{r}");
    let started = &r["results"][2]["result"];
    assert_eq!(started["pending"], true, "the step returned without waiting: {r}");
    let job = started["job"].as_u64().expect("a job id");
    // The job is listed and finishes like one started by command_run.
    let t = std::time::Instant::now();
    loop {
        let l = json_of(&call(&client, "jobs_list", json!({})).await);
        let state = l["jobs"].as_array().unwrap().iter().find(|j| j["id"] == job).map(|j| j["state"].clone());
        assert!(state.is_some(), "job {job} not listed: {l}");
        if state == Some(json!("done")) {
            break;
        }
        assert!(t.elapsed().as_secs() < 60, "{l}");
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    // Without `wait` a step still returns the command's own result.
    let r = json_of(&call(&client, "command_batch", json!({"steps": [{"id": "filter.blur.gaussianBlur", "params": {"radius": 2}}]})).await);
    assert!(r["results"][0]["result"]["filter"].is_object(), "{r}");
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_command_batch_forwards_each_steps_wait() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;
    let steps = json!([{"id": "filter.blur.gaussianBlur", "wait": false}, {"id": "layer.new.layer"}, {"id": "view.zoomIn"}]);
    let r = json_of(&call(&client, "command_batch", json!({"steps": steps})).await);
    assert_eq!(r["completed"], 3, "{r}");
    assert_eq!(r["results"][0]["result"]["wait"], false, "{r}");
    // A waited engine command starts without waiting too: the bridge polls a job it starts (#8130).
    assert_eq!(r["results"][1]["result"]["wait"], false, "{r}");
    // A UI command can't be polled, so the app waits on it.
    assert_eq!(r["results"][2]["result"]["wait"], true, "{r}");
    client.cancel().await.unwrap();
    app.abort();
}

/// #514: `ui_pointer` forwards `button` (a right-click opens the layer menu or the Brush Preset
/// picker) and rejects arguments it doesn't forward instead of dropping them.
#[tokio::test(flavor = "multi_thread")]
async fn bridge_ui_pointer_forwards_the_button_and_rejects_unknown_arguments() {
    let (addr, app) = fake_app().await;
    let client = connect(PhotocraftMcp::bridge(&addr, CONTROL_TOKEN).unwrap()).await;
    let events = json!([{"kind": "down", "x": 5, "y": 6}, {"kind": "up", "x": 5, "y": 6}]);
    let sent = json_of(&call(&client, "ui_pointer", json!({"events": events, "button": "right", "modifiers": {"command": true}})).await);
    assert_eq!(sent, json!({"events": events, "button": "right", "modifiers": {"command": true}}));
    let sent = json_of(&call(&client, "ui_pointer", json!({"events": events})).await);
    assert_eq!(sent, json!({"events": events}), "unset fields are not sent");
    for bad in [json!({"events": events, "buton": "right"}), json!({"events": events, "space": true})] {
        let Value::Object(args) = bad.clone() else { unreachable!() };
        let r = client.call_tool(CallToolRequestParams::new("ui_pointer").with_arguments(args)).await;
        assert!(!r.as_ref().is_ok_and(|r| r.is_error != Some(true)), "{bad} accepted: {r:?}");
    }
    let tools = client.list_all_tools().await.unwrap();
    let schema = &tools.iter().find(|t| t.name == "ui_pointer").unwrap().input_schema;
    assert_eq!(schema.get("additionalProperties"), Some(&json!(false)), "{schema:?}");
    assert!(schema.get("properties").and_then(|p| p.get("button")).is_some(), "{schema:?}");
    client.cancel().await.unwrap();
    app.abort();
}

/// #368: agents can open the clipboard as a document of its own.
#[tokio::test(flavor = "multi_thread")]
async fn new_from_clipboard_opens_the_copy_as_a_document() {
    let client = connect(PhotocraftMcp::headless()).await;
    json_of(&call(&client, "doc_new", json!({"width": 40, "height": 30})).await);
    let r = json_of(
        &call(
            &client,
            "command_batch",
            json!({"steps": [
                {"id": "select.rect", "params": {"x": 5, "y": 5, "width": 12, "height": 7}},
                {"id": "edit.copy"},
                {"id": "file.newFromClipboard"}
            ]}),
        )
        .await,
    );
    assert_eq!(r["completed"], 3, "{r}");
    let doc = json_of(&call(&client, "doc_inspect", json!({})).await);
    assert_eq!((doc["width"].as_u64(), doc["height"].as_u64()), (Some(12), Some(7)), "{doc}");
    let sess = json_of(&call(&client, "session_list", json!({})).await);
    assert_eq!(sess["documents"].as_array().unwrap().len(), 2);
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn command_batch_rejects_too_many_steps() {
    let client = connect(PhotocraftMcp::headless()).await;
    let steps: Vec<Value> = (0..=photocraft_automation::security::MAX_BATCH_STEPS).map(|_| json!({"id": "command.list"})).collect();
    let r = call(&client, "command_batch", json!({"steps": steps})).await;
    assert_eq!(r.is_error, Some(true));
    assert!(text(&r).contains("maximum is 256"), "{}", text(&r));
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn convention_tools_have_titles_hints_and_strict_schemas() {
    let client = connect(PhotocraftMcp::headless()).await;
    let tools = client.list_all_tools().await.unwrap();
    assert!(tools.iter().any(|t| t.name == "render_preview"));
    assert!(tools.iter().all(|t| t.name != "doc_render_preview"));
    for tool in tools {
        let value = serde_json::to_value(&tool).unwrap();
        assert!(value["title"].as_str().is_some_and(|s| !s.is_empty()), "{value}");
        for hint in ["readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"] {
            assert!(value["annotations"][hint].is_boolean(), "{value}");
        }
        assert_eq!(value["inputSchema"]["additionalProperties"], false, "{value}");
    }
    client.cancel().await.unwrap();
}

/// The hints say what each tool does, not just that hints exist (#8129): `jobs_list` was
/// advertised as destructive. A new tool fails here until it is classified.
#[tokio::test(flavor = "multi_thread")]
async fn convention_tool_hints_match_what_each_tool_does() {
    // (read-only, destructive, idempotent)
    const READ: (bool, bool, bool) = (true, false, true);
    const ADDS: (bool, bool, bool) = (false, false, false);
    const EDITS: (bool, bool, bool) = (false, true, false);
    let shared = [
        ("agent_folders", READ),
        ("command_list", READ),
        ("doc_inspect", READ),
        ("session_list", READ),
        ("render_preview", READ),
        ("jobs_list", READ),
        ("doc_new", ADDS),
        ("doc_open", ADDS),
        ("doc_select", (false, false, true)),
        ("doc_save", EDITS),
        ("doc_export", EDITS),
        ("doc_close", EDITS),
        ("command_run", EDITS),
        ("command_batch", EDITS),
        ("jobs_cancel", EDITS),
    ];
    let headless_only = [
        ("doc_place", ADDS),
        ("doc_export_layers", ADDS),
        ("doc_export_data_sets", ADDS),
        ("doc_replace_smart_object", EDITS),
        ("doc_import_data_sets", EDITS),
    ];
    let bridge_only =
        [("ui_inspect", READ), ("ui_screenshot", READ), ("ui_pointer", EDITS), ("ui_menu_invoke", EDITS), ("ui_set", EDITS), ("control_call", EDITS)];
    for (mode, server, extra) in [
        ("headless", PhotocraftMcp::headless(), headless_only.as_slice()),
        ("bridge", PhotocraftMcp::bridge("127.0.0.1:1", CONTROL_TOKEN).unwrap(), bridge_only.as_slice()),
    ] {
        let mut expected: BTreeMap<_, _> = shared.iter().chain(extra).copied().collect();
        let client = connect(server).await;
        for tool in client.list_all_tools().await.unwrap() {
            let name = tool.name.as_ref();
            let (read_only, destructive, idempotent) = expected.remove(name).unwrap_or_else(|| panic!("unexpected or duplicate {mode} tool: {name}"));
            let value = serde_json::to_value(&tool).unwrap();
            let hints = &value["annotations"];
            assert_eq!(hints["readOnlyHint"], read_only, "{mode} {name}: {hints}");
            assert_eq!(hints["destructiveHint"], destructive, "{mode} {name}: {hints}");
            assert_eq!(hints["idempotentHint"], idempotent, "{mode} {name}: {hints}");
            assert_eq!(hints["openWorldHint"], false, "{mode} {name}");
            let description = tool.description.as_deref().unwrap_or_default();
            assert!(!description.contains("  "), "{mode} {name}: a run of spaces in {description:?}");
        }
        assert!(expected.is_empty(), "missing {mode} tools: {:?}", expected.keys());
        client.cancel().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn convention_unknown_arguments_name_the_key_without_side_effects() {
    let client = connect(PhotocraftMcp::headless()).await;
    for (name, args) in [
        ("doc_new", json!({"widht": 8})),
        ("session_list", json!({"surprise": true})),
        ("command_run", json!({"id":"file.new", "surprise":true})),
        ("command_batch", json!({"steps":[{"id":"file.new", "surprise":true}]})),
    ] {
        let key = if name == "doc_new" { "widht" } else { "surprise" };
        let result = client.call_tool(CallToolRequestParams::new(name).with_arguments(args.as_object().unwrap().clone())).await;
        let error = result.expect_err("unknown key must fail before execution").to_string();
        assert!(error.contains("-32602") && error.contains(key), "{error}");
    }
    assert_eq!(json_of(&call(&client, "session_list", json!({})).await)["documents"], json!([]));
    client.cancel().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn convention_resources_are_live_json() {
    let client = connect(PhotocraftMcp::headless()).await;
    let resources = client.list_all_resources().await.unwrap();
    for uri in ["photocraft://document", "photocraft://commands"] {
        assert!(resources.iter().any(|r| r.uri == uri));
    }
    let read = async |uri: &str| {
        let r = client.read_resource(rmcp::model::ReadResourceRequestParams::new(uri)).await.unwrap();
        let v = serde_json::to_value(r).unwrap();
        serde_json::from_str::<Value>(v["contents"][0]["text"].as_str().unwrap()).unwrap()
    };
    assert!(read("photocraft://document").await["document"].is_null());
    json_of(&call(&client, "doc_new", json!({"width":8,"height":6})).await);
    assert_eq!(read("photocraft://document").await["width"], 8);
    // Edit › Purge › All is enabled while the process-wide effect, mask and stack caches hold
    // anything, and the other tests in this binary fill and purge those caches concurrently, so
    // its `enabled` flag and paired `disabledReason` can flip between the two reads. Validate
    // each availability pair; every stable field and every other command must match exactly.
    let stable = |mut v: Value| {
        for c in v.as_array_mut().into_iter().flatten() {
            if c["id"] == "edit.purge.all" {
                let reason = if c["enabled"].as_bool().unwrap() { Value::Null } else { json!("nothing to purge") };
                assert_eq!(c["disabledReason"], reason, "purge availability stays internally consistent");
                let command = c.as_object_mut().unwrap();
                command.remove("enabled");
                command.remove("disabledReason");
            }
        }
        v
    };
    let commands = stable(read("photocraft://commands").await);
    assert!(commands.as_array().is_some_and(|a| a.len() > 100), "{commands}");
    assert_eq!(commands, stable(json_of(&call(&client, "command_list", json!({})).await)));
    assert!(client.read_resource(rmcp::model::ReadResourceRequestParams::new("photocraft://missing")).await.is_err());
    let preview = call(&client, "render_preview", json!({"max_side":4})).await;
    assert!(preview.content.iter().any(|c| c.as_image().is_some()));
    client.cancel().await.unwrap();
}
