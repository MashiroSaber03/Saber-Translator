use egui::Event;
use photocraft_doc::{LayerContent, LayerId};
use serde_json::json;

use crate::type_tool::commit_tests::{edit_active, frames, type_keys};
use crate::{PhotocraftApp, Tool};

const STRAIGHT: &str = "\"q\" 'r' it's";
const ENGLISH: &str = "“q” ‘r’ it’s";
const GERMAN: &str = "„q“ ‚r‘ it‘s";

fn point_text(initial: &str, language: Option<&str>, smart_quotes: bool) -> Result<(Box<PhotocraftApp>, LayerId), String> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 400, "height": 200}))?;
    app.session.edit_prefs(|p| p.type_.smart_quotes = smart_quotes);
    let result = app.run("type.create", json!({"text": initial, "x": 50, "y": 100, "size": 24, "language": language}))?;
    let id = LayerId(result["layer"].as_u64().ok_or("Type Create returned no layer id")?);
    app.sync_views();
    app.ui.tool = Tool::Type;
    Ok((app, id))
}

fn text(app: &PhotocraftApp, id: LayerId) -> Option<&str> {
    match &app.session.active()?.doc.layer(id)?.content {
        LayerContent::Text(text) => Some(&text.text),
        _ => None,
    }
}

fn start_editing(app: &mut PhotocraftApp, initial: &str) -> Result<(), String> {
    edit_active(app);
    let ed = app.ui.text_edit.as_mut().ok_or("the point text is not being edited")?;
    ed.caret = initial.chars().count();
    ed.anchor = ed.caret;
    Ok(())
}

#[test]
fn typed_smart_quotes_follow_the_german_run_language() -> Result<(), String> {
    let initial = "Start ";
    for (tag, enabled, expected) in [
        (Some("de"), true, GERMAN),
        (Some("de-DE"), true, GERMAN),
        (Some("en-US"), true, ENGLISH),
        (None, true, ENGLISH),
        (Some("fr-FR"), true, ENGLISH),
        (Some("de"), false, STRAIGHT),
    ] {
        let (mut app, id) = point_text(initial, tag, enabled)?;
        start_editing(&mut app, initial)?;
        type_keys(&mut app, STRAIGHT);
        let expected = format!("{initial}{expected}");
        assert_eq!(text(&app, id), Some(expected.as_str()), "language={tag:?}, preference={enabled}");
    }
    Ok(())
}

#[test]
fn german_smart_quotes_do_not_change_command_or_pasted_text() -> Result<(), String> {
    let initial = format!("{STRAIGHT} ");
    let (mut app, id) = point_text(&initial, Some("de-DE"), true)?;
    assert_eq!(text(&app, id), Some(initial.as_str()), "the engine command leaves its supplied characters verbatim");
    start_editing(&mut app, &initial)?;
    let app = frames(app, vec![Event::Paste(STRAIGHT.into())]);
    let expected = format!("{initial}{STRAIGHT}");
    assert_eq!(text(&app, id), Some(expected.as_str()), "pasted quotes remain straight");
    Ok(())
}
