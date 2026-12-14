//! Styled Copy/Cut while editing type keeps character runs for a later paste (#18251).
use craft::text::ui::editor::{EditKind, TextEditorHost, TextSelection};
use photocraft_doc::{LayerContent, LayerId};
use serde_json::json;

use crate::{PhotocraftApp, Services};

use super::super::host::LayerHost;

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Services::default());
    app.run("file.new", json!({"width": 400, "height": 200})).unwrap();
    app
}

fn text_of(app: &PhotocraftApp, id: LayerId) -> &photocraft_doc::TextLayer {
    match &app.session.active().unwrap().doc.layer(id).unwrap().content {
        LayerContent::Text(t) => t,
        _ => panic!("expected a type layer"),
    }
}

fn begin_edit(app: &mut PhotocraftApp, id: LayerId) {
    app.ui.tool = crate::state::Tool::Type;
    app.ui.text_edit =
        Some(crate::state::TextEdit { layer: id.0, document: None, caret: 0, anchor: 0, session: "styled-clip-test".into(), created: false, mask: false });
}

fn undo_label(app: &PhotocraftApp) -> Option<String> {
    app.session.active().unwrap().history.undo_label().map(str::to_owned)
}

/// Copy "Hello" (bold, large, red, tracked, underlined) and paste after "World" (blue, smaller).
#[test]
fn paste_keeps_copied_character_runs_when_clipboard_text_matches() {
    let mut app = app();
    let hello = app
        .run(
            "type.create",
            json!({
                "text": "Hello",
                "font": "Inter",
                "fontStyle": "Bold",
                "size": 48,
                "color": "#ff0000",
                "tracking": 200,
                "emphasis": true,
                "verticalOrientation": "upright",
                "features": {"ss01": 1},
                "underline": true,
                "x": 20,
                "y": 80,
            }),
        )
        .unwrap()["layer"]
        .as_u64()
        .unwrap();
    let world = app
        .run(
            "type.create",
            json!({
                "text": "World",
                "font": "Inter",
                "fontStyle": "Regular",
                "size": 24,
                "color": "#0000ff",
                "tracking": 0,
                "x": 20,
                "y": 140,
            }),
        )
        .unwrap()["layer"]
        .as_u64()
        .unwrap();

    begin_edit(&mut app, LayerId(hello));
    super::remember_selection(&mut app, TextSelection::new(0, 5));
    let clip = app.ui.styled_text_clipboard.clone().expect("styled copy stored");
    assert_eq!(clip.text, "Hello");
    assert_eq!(clip.runs.len(), 1);
    assert_eq!(clip.runs[0].0, 5);
    assert_eq!(clip.runs[0].1.size_pt, 48.0);
    assert!(clip.runs[0].1.underline);
    assert!((clip.runs[0].1.tracking - 200.0).abs() < f32::EPSILON);

    begin_edit(&mut app, LayerId(world));
    if let Some(ed) = app.ui.text_edit.as_mut() {
        (ed.anchor, ed.caret) = (5, 5);
    }
    assert!(LayerHost::new(&mut app, LayerId(world)).replace(5..5, "Hello", EditKind::Pasted).is_some());

    let t = text_of(&app, LayerId(world));
    assert_eq!(t.text, "WorldHello");
    let runs: Vec<_> = t.char_runs().into_iter().map(|r| r.style).collect();
    assert!(runs.len() >= 2, "pasted text keeps its own run: {runs:?}");
    let world_style = &runs[0];
    let hello_style = runs.iter().find(|s| s.size_pt == 48.0).expect("Hello's size");
    assert_eq!(world_style.size_pt, 24.0);
    assert_eq!(world_style.color.to_rgba8()[..3], [0, 0, 255]);
    assert!(!world_style.underline);
    assert_eq!(hello_style.color.to_rgba8()[..3], [255, 0, 0]);
    assert!(hello_style.underline && hello_style.emphasis);
    assert_eq!(hello_style.vertical_orientation, Some(photocraft_doc::text::VerticalTextMode::Upright));
    assert!(hello_style.features.iter().any(|f| f.tag == "ss01" && f.value == 1));
    assert!((hello_style.tracking - 200.0).abs() < f32::EPSILON);
    assert_eq!(hello_style.weight, 700);
}

/// Copy changes nothing in the document, so it no longer renames the open type-edit step (it once named it "Copy Text"):
/// the step keeps its own History name.
#[test]
fn copy_renames_the_open_type_edit_history_step() {
    let mut app = app();
    let id = app.run("type.create", json!({"text": "Ab", "font": "Inter", "size": 18, "x": 10, "y": 40})).unwrap()["layer"].as_u64().unwrap();
    begin_edit(&mut app, LayerId(id));
    assert!(LayerHost::new(&mut app, LayerId(id)).replace(2..2, "c", EditKind::Typed).is_some());
    assert_eq!(undo_label(&app).as_deref(), Some("Edit Type"));
    super::remember_selection(&mut app, TextSelection::new(0, 2));
    assert_eq!(undo_label(&app).as_deref(), Some("Edit Type"));
    assert_eq!(app.ui.styled_text_clipboard.clone().expect("stored").text, "Ab");
}

/// Plain text that does not match the stored copy takes the caret's style, not the copy's. The copy (blue, 24 pt) and
/// the layer pasted into (red, 48 pt) differ, and the texts have the same length, so only the mismatch check can tell
/// the two styles apart.
#[test]
fn paste_of_other_text_uses_caret_style() {
    let mut app = app();
    let source =
        app.run("type.create", json!({"text": "World", "font": "Inter", "size": 24, "color": "#0000ff", "x": 20, "y": 80})).unwrap()["layer"].as_u64().unwrap();
    let target =
        app.run("type.create", json!({"text": "Base", "font": "Inter", "size": 48, "color": "#ff0000", "x": 20, "y": 140})).unwrap()["layer"].as_u64().unwrap();
    begin_edit(&mut app, LayerId(source));
    super::remember_selection(&mut app, TextSelection::new(0, 5));
    assert!(app.ui.styled_text_clipboard.is_some(), "the copy is stored");

    begin_edit(&mut app, LayerId(target));
    if let Some(ed) = app.ui.text_edit.as_mut() {
        (ed.anchor, ed.caret) = (4, 4);
    }
    assert!(LayerHost::new(&mut app, LayerId(target)).replace(4..4, "Other", EditKind::Pasted).is_some());
    let t = text_of(&app, LayerId(target));
    assert_eq!(t.text, "BaseOther");
    let styles: Vec<_> = t.char_runs().into_iter().map(|r| (r.len, r.style.size_pt, r.style.color.to_rgba8())).collect();
    assert!(styles.iter().all(|(_, size, color)| *size == 48.0 && color[..3] == [255, 0, 0]), "one caret style, none of the copy's: {styles:?}");
}

/// Cut goes through the editor's own path (the host's copy, then deleting the selection) and the pasted text still
/// takes the cut text's runs: the deletion must not drop or overwrite what the copy stored.
#[test]
fn cut_removes_the_text_and_keeps_its_character_runs_for_paste() {
    let mut app = app();
    let source = app
        .run("type.create", json!({"text": "Hi there", "font": "Inter", "size": 36, "color": "#00ff00", "underline": true, "x": 20, "y": 80}))
        .unwrap()["layer"]
        .as_u64()
        .unwrap();
    let target =
        app.run("type.create", json!({"text": "Base", "font": "Inter", "size": 24, "color": "#0000ff", "x": 20, "y": 140})).unwrap()["layer"].as_u64().unwrap();

    begin_edit(&mut app, LayerId(source));
    {
        let mut host = LayerHost::new(&mut app, LayerId(source));
        assert!(host.copy_html(TextSelection::new(0, 2)).is_none(), "no HTML flavour, only the side channel");
        assert!(host.replace(0..2, "", EditKind::Deleted).is_some());
    }
    assert_eq!(text_of(&app, LayerId(source)).text, " there", "the cut text is gone from its layer");
    let clip = app.ui.styled_text_clipboard.clone().expect("the cut keeps the styled copy");
    assert_eq!(clip.text, "Hi");

    begin_edit(&mut app, LayerId(target));
    if let Some(ed) = app.ui.text_edit.as_mut() {
        (ed.anchor, ed.caret) = (4, 4);
    }
    assert!(LayerHost::new(&mut app, LayerId(target)).replace(4..4, "Hi", EditKind::Pasted).is_some());
    let t = text_of(&app, LayerId(target));
    assert_eq!(t.text, "BaseHi");
    let pasted = t.char_runs().into_iter().map(|r| r.style).find(|s| s.size_pt == 36.0).expect("the pasted text keeps the cut text's size");
    assert_eq!(pasted.color.to_rgba8()[..3], [0, 255, 0]);
    assert!(pasted.underline);
}

/// Copy stores the underline, size and colour of a whole-layer selection (what the first cut test checked; the cut
/// itself is in the test above).
#[test]
fn copy_stores_character_runs_of_a_whole_layer() {
    let mut app = app();
    let id = app
        .run(
            "type.create",
            json!({
                "text": "Hi",
                "font": "Inter",
                "size": 36,
                "color": "#00ff00",
                "underline": true,
                "x": 20,
                "y": 80,
            }),
        )
        .unwrap()["layer"]
        .as_u64()
        .unwrap();
    begin_edit(&mut app, LayerId(id));
    super::remember_selection(&mut app, TextSelection::new(0, 2));
    let clip = app.ui.styled_text_clipboard.clone().expect("styled copy stored");
    assert_eq!(clip.text, "Hi");
    assert_eq!(clip.runs[0].1.size_pt, 36.0);
    assert!(clip.runs[0].1.underline);
    assert_eq!(clip.runs[0].1.color.to_rgba8()[..3], [0, 255, 0]);
}

/// A copied run keeps its colour's alpha and has no language unless the source had one, so a paste
/// neither goes opaque nor keeps the caret's language (#18251).
#[test]
fn copied_run_props_keep_alpha_and_clear_the_language() {
    let style = photocraft_doc::text::CharStyle { color: photocraft_color::Color::rgba(1.0, 0.0, 0.0, 0.5), language: None, ..Default::default() };
    let run = super::run_props(0, 1, &style);
    let color = run["color"].as_array().expect("colour as float channels");
    assert!((color[3].as_f64().unwrap() - 0.5).abs() < 1e-6, "alpha kept: {color:?}");
    assert!(run["language"].is_null(), "an absent language is sent as null");
}

/// A copied run whose size lies outside `type.edit`'s limits (an imported or resolution-scaled value) still pastes: the
/// out-of-limit metric is left to the caret's style rather than the whole paste being refused.
#[test]
fn paste_of_a_run_with_an_out_of_limit_size_still_inserts() {
    let mut app = app();
    let target =
        app.run("type.create", json!({"text": "Base", "font": "Inter", "size": 24, "color": "#0000ff", "x": 20, "y": 140})).unwrap()["layer"].as_u64().unwrap();
    app.ui.styled_text_clipboard = Some(crate::state::StyledTextClipboard {
        text: "Hello".into(),
        runs: vec![(5, photocraft_doc::text::CharStyle { size_pt: 5000.0, tracking: 20_000.0, underline: true, ..Default::default() })],
    });
    begin_edit(&mut app, LayerId(target));
    assert!(LayerHost::new(&mut app, LayerId(target)).replace(4..4, "Hello", EditKind::Pasted).is_some(), "the paste goes through");
    let t = text_of(&app, LayerId(target));
    assert_eq!(t.text, "BaseHello");
    let styles: Vec<_> = t.char_runs().into_iter().map(|r| r.style).collect();
    assert!(styles.iter().all(|s| s.size_pt == 24.0), "the size comes from the caret's style: {styles:?}");
    assert!(styles.iter().any(|s| s.underline), "the in-limit parts of the copied style apply");
}

/// A Paste with parameters (`as`) while editing type reaches the engine, not the editor's plain Paste.
#[test]
fn parameterised_paste_while_editing_type_is_not_swallowed_by_the_editor() {
    let mut app = app();
    let id = LayerId(app.run("type.create", json!({"text": "Hello", "x": 20, "y": 80})).unwrap()["layer"].as_u64().unwrap());
    begin_edit(&mut app, id);
    let ctx = egui::Context::default();
    let result = crate::menus::invoke(&mut app, &ctx, "edit.paste", json!({"as": "shape"}));
    assert_ne!(result, Ok(serde_json::Value::Null), "the editor's Paste returns Null without running the command");
}
