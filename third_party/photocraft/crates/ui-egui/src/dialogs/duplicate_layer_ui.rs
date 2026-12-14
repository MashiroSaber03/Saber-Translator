//! Layer › Duplicate Layer… dialog (#3348): the copy's name and its destination document, as in
//! Photoshop. Only the menu, palette and Layers panel menu open it; ⌘J, Alt-drag and dragging onto
//! the New Layer button still duplicate at once.
use craft::ui::contract::Bind;
use craft::ui::dialog::DialogId;
use craft::ui::patterns::form_dialogs::{DialogFields, FieldValue, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::runtime::env::Label;
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::dialogs::params;

/// The command the dialog runs; also the dialog's key.
pub const KEY: &str = "layer.duplicate";

/// Whether the hosted dialog with `key` is this one.
pub(crate) fn owns(key: &str) -> bool {
    key == KEY
}

/// Where the copy goes.
enum Destination {
    /// A new document holding just the copy.
    New,
    /// The open document at this index.
    Document(usize),
}

/// The destination the `document` field names; one rule for the held OK's check and for the run.
/// The field holds the document's id, looked up again here, so closing or reordering tabs while
/// the dialog is open never sends the copy to whichever document took the chosen one's place.
fn destination(app: &PhotocraftApp, fields: &DialogFields) -> Result<Destination, String> {
    if app.hosted() {
        return app.session.active_index().map(Destination::Document).ok_or_else(|| tl!("no document").into());
    }
    match fields.text("document") {
        Some("new") => Ok(Destination::New),
        Some(id) => {
            let id = id.parse::<u64>().map_err(|_| tl!("no destination document").to_string())?;
            app.session
                .documents()
                .iter()
                .position(|d| d.doc.id.0 == id)
                .map(Destination::Document)
                .ok_or_else(|| tl!("The destination document is no longer open. Choose another one.").to_string())
        }
        None => Err(tl!("no destination document").to_string()),
    }
}

/// Opens the dialog on the selected layers. The document and the selection are captured for [`check`].
pub fn open(app: &mut PhotocraftApp) -> Result<DialogId, String> {
    let st = app.session.active().ok_or("no document")?;
    let source = st.doc.id.0;
    let selected = st.selected_layers();
    let layer = st.active_layer.and_then(|id| st.doc.layer(id)).ok_or("no active layer")?;
    let captured = json!({"document": st.doc.id.0, "selected": selected.iter().map(|id| id.0).collect::<Vec<_>>()});
    // Several selected layers keep their names, as in Photoshop's Duplicate Layers. The window
    // title is the menu item's name without its ellipsis (#16349).
    let (title, name) = if selected.len() > 1 {
        (tl!("Duplicate Layers"), None)
    } else if layer.is_group() {
        (tl!("Duplicate Group"), Some(st.doc.copy_name(&layer.name)))
    } else {
        (tl!("Duplicate Layer"), Some(st.doc.copy_name(&layer.name)))
    };
    let hosted = app.hosted();
    let mut options: Vec<(String, Label)> = destinations(app).into_iter().map(|(key, name)| (key, Label::from(name))).collect();
    options.push(("new".to_string(), Label::from(tl!("New"))));
    // Another document or New proposes the layer's own name; the source document, "<name> copy" again (#14604).
    // A group's naming is not measured and stays as it was (CodeRabbit on #16090).
    let names = name.clone().filter(|_| !layer.is_group()).map(|copy| (copy, layer.name.clone()));
    // The "Duplicate:" row names the active layer; it is empty with several layers selected (#14602).
    let duplicating = if selected.len() > 1 { String::new() } else { layer.name.clone() };
    let shown_for = std::sync::Mutex::new(source.to_string());
    // The proposal the As: field currently holds: only an untouched one is replaced when the destination changes.
    let proposal = std::sync::Mutex::new(name.clone().unwrap_or_default());
    Ok(params::open_param(app, KEY, DialogFields::new(), captured, move |fields: &mut DialogFields| {
        if let Some((copy, plain)) = &names {
            let chosen = fields.text("document").map(str::to_owned);
            let mut shown = shown_for.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(chosen) = chosen.filter(|chosen| *chosen != *shown) {
                let proposed = if chosen == source.to_string() { copy } else { plain };
                let mut last = proposal.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                // A name the user typed is theirs: keep it across destination changes (CodeRabbit on #16090).
                if fields.text("name").is_none_or(|now| now.is_empty() || now == *last) {
                    fields.set("name", FieldValue::Text(proposed.clone()));
                    *last = proposed.clone();
                }
                *shown = chosen;
            }
        }
        let mut rows = vec![Param::read_only_text("duplicating", tl!("Duplicate:"), duplicating.clone())];
        match &name {
            Some(name) => rows.push(Param::new("name", tl!("As:"), ParamKind::text(name.clone()))),
            // Several layers keep their names: As: is shown greyed and empty, under a key OK does not read (#14602).
            None => rows.push(Param::new("asSeveral", tl!("As:"), ParamKind::text("")).disabled().not_remembered()),
        }
        if !hosted {
            // Destination heads the rows of the copy's destination (the framed group of the reference needs craft-libs'
            // `Param::framed`, after the pinned rev).
            rows.push(Param::section(tl!("Destination")));
            rows.push(Param::new("document", tl!("Document"), ParamKind::choice(options.clone(), Some(source.to_string()))));
            // Photoshop's document `Name` starts empty; the engine defaults it when empty. It is always shown, taking input
            // only for a new document (#14602).
            rows.push(Param::new("documentName", tl!("Name:"), ParamKind::text("")).enabled_when("document", "new"));
        }
        ParamDialog::command(KEY, title, rows).values(Bind::bound(fields))
    }))
}

/// The Destination › Document entries before New: the open documents in tab order, keyed by
/// their document id, without those `layer.copyToDocument` refuses (Indexed Color and the other modes
/// outside `layered`), as Photoshop leaves them out (#14612). The source stays: copying within it
/// is a plain duplicate.
pub(crate) fn destinations(app: &PhotocraftApp) -> Vec<(String, String)> {
    let source = app.session.active_index();
    app.session
        .documents()
        .iter()
        .enumerate()
        .filter(|(i, d)| Some(*i) == source || photocraft_engine::layer_copy_cmds::layered(d.doc.mode))
        .map(|(_, d)| (d.doc.id.0.to_string(), d.doc.name.clone()))
        .collect()
}

/// Refuses an OK after the document, the selection or the destination changed, so the dialog stays open with the reason.
pub(crate) fn check(app: &mut PhotocraftApp, result: &ParamResult) -> Result<(), Label> {
    let captured = params::captured(app, KEY);
    let st = app.session.active().ok_or_else(|| Label::from(tl!("The document is closed")))?;
    let selected: Vec<u64> = st.selected_layers().iter().map(|id| id.0).collect();
    if captured["document"].as_u64() != Some(st.doc.id.0) || captured["selected"] != json!(selected) {
        return Err(Label::from(tl!("The document or selected layers changed. Choose Duplicate Layer again.")));
    }
    destination(app, &result.fields).map(|_| ()).map_err(Label::from)
}

/// OK: duplicates into the chosen document.
pub(crate) fn run(app: &mut PhotocraftApp, _ctx: &egui::Context, result: ParamResult) {
    let outcome = duplicate(app, &result.fields);
    super::alerts::report(app, outcome);
}

fn duplicate(app: &mut PhotocraftApp, fields: &DialogFields) -> Result<Value, String> {
    let index = app.session.active_index().ok_or("The document is closed")?;
    let mut params = serde_json::Map::new();
    let destination = destination(app, fields)?;
    match fields.text("name") {
        Some(name) if !name.is_empty() => {
            params.insert("name".into(), json!(name));
        }
        // An empty As: another document or New takes the layer's own name, as the dialog proposes for them (#14604).
        // A group keeps its previous behaviour (CodeRabbit on #16090).
        Some(_) if !matches!(destination, Destination::Document(d) if d == index) => {
            if let Some(layer) = app.session.active().and_then(|st| st.active_layer.and_then(|id| st.doc.layer(id))).filter(|l| !l.is_group()) {
                params.insert("name".into(), json!(layer.name));
            }
        }
        _ => {}
    }
    match destination {
        Destination::New => {
            if let Some(doc_name) = fields.text("documentName").filter(|n| !n.is_empty()) {
                params.insert("documentName".into(), json!(doc_name));
            }
            params.insert("document".into(), json!("new"));
            app.run_command("layer.duplicate", Value::Object(params))
        }
        Destination::Document(destination) if destination == index => app.run_command("layer.duplicate", Value::Object(params)),
        Destination::Document(destination) => {
            params.insert("document".into(), json!(destination));
            // A copy that would land off the other document's canvas is centred on it (#14606).
            params.insert("centerOutside".into(), json!(true));
            app.run_command("layer.copyToDocument", Value::Object(params))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::new_layer_ui::testing::{set, top};

    fn make_app() -> Box<PhotocraftApp> {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width":8,"height":8,"name":"Poster"})).unwrap();
        s.execute("layer.new.layer", json!({"name":"Ink"})).unwrap();
        PhotocraftApp::new(s, crate::Services::default())
    }
    fn invoke(app: &mut PhotocraftApp) -> DialogId {
        let ctx = app.ctx().clone();
        crate::menus::invoke(app, &ctx, "layer.duplicate", json!({})).unwrap();
        top(app)
    }
    /// OK on `dialog`; the passes after it deliver the held answer to the family that runs it.
    fn confirm(app: &mut PhotocraftApp, ctx: &egui::Context, dialog: DialogId) -> Result<(), String> {
        let answered = crate::dialogs::confirm(app, ctx, dialog);
        for _ in 0..2 {
            crate::dialogs::testing::show(app);
        }
        answered
    }
    fn names(app: &PhotocraftApp, i: usize) -> Vec<String> {
        app.session.documents()[i].doc.walk().into_iter().map(|(_, _, l)| l.name.clone()).collect()
    }
    /// The Document choice's value for the document at tab `i`: its id.
    fn key(app: &PhotocraftApp, i: usize) -> serde_json::Value {
        json!(app.session.documents()[i].doc.id.0.to_string())
    }
    /// Poster (active, with Ink), Card and Spare.
    fn three_docs() -> Box<PhotocraftApp> {
        let mut app = make_app();
        for name in ["Card", "Spare"] {
            app.session.execute("file.new", json!({"width":8,"height":8,"name":name})).unwrap();
        }
        app.session.set_active(0);
        app
    }

    #[test]
    fn the_menu_opens_the_dialog_and_ok_duplicates_under_the_typed_name() {
        let mut app = make_app();
        let ctx = app.ctx().clone();
        let dialog = invoke(&mut app);
        assert_eq!(app.session.active().unwrap().doc.layer_count(), 2, "nothing is copied until OK");
        set(&mut app, dialog, "name", json!("Shadow")).unwrap();
        confirm(&mut app, &ctx, dialog).unwrap();
        assert!(names(&app, 0).contains(&"Shadow".to_string()));
        assert_eq!(app.session.active().unwrap().doc.layer_count(), 3);
    }

    #[test]
    fn another_destination_document_receives_the_copy() {
        let mut app = make_app();
        let ctx = app.ctx().clone();
        app.session.execute("file.new", json!({"width":8,"height":8,"name":"Card"})).unwrap();
        app.session.set_active(0);
        let dialog = invoke(&mut app);
        let pick = key(&app, 1);
        set(&mut app, dialog, "document", pick).unwrap();
        confirm(&mut app, &ctx, dialog).unwrap();
        assert_eq!(app.session.documents()[0].doc.layer_count(), 2);
        assert!(names(&app, 1).contains(&"Ink".to_string()));
    }

    #[test]
    fn a_new_destination_makes_a_named_document_holding_just_the_copy() {
        let mut app = make_app();
        let ctx = app.ctx().clone();
        let dialog = invoke(&mut app);
        set(&mut app, dialog, "document", json!("new")).unwrap();
        set(&mut app, dialog, "documentName", json!("Card")).unwrap();
        confirm(&mut app, &ctx, dialog).unwrap();
        assert_eq!(app.session.documents().len(), 2);
        assert_eq!(app.session.active_index(), Some(1));
        assert_eq!(app.session.documents()[1].doc.name, "Card");
        assert_eq!(app.session.documents()[0].doc.layer_count(), 2, "the source is untouched");
        assert!(names(&app, 1).contains(&"Ink".to_string()));
    }

    #[test]
    fn a_new_destination_without_a_name_defaults_it_and_refuses_an_unknown_document() {
        let mut app = make_app();
        let ctx = app.ctx().clone();
        let dialog = invoke(&mut app);
        set(&mut app, dialog, "document", json!("new")).unwrap();
        confirm(&mut app, &ctx, dialog).unwrap();
        assert_eq!(app.session.documents()[1].doc.name, "Untitled-1");
        let dialog = invoke(&mut app);
        // Either the select refuses the id or the held OK does.
        if set(&mut app, dialog, "document", json!(u64::MAX.to_string())).is_ok() {
            assert!(confirm(&mut app, &ctx, dialog).is_err());
        }
        assert_eq!(app.session.documents().len(), 2);
    }

    #[test]
    fn a_changed_document_refuses_and_keeps_the_dialog() {
        let mut app = make_app();
        let ctx = app.ctx().clone();
        let dialog = invoke(&mut app);
        app.session.execute("file.new", json!({"width":8,"height":8})).unwrap();
        assert!(confirm(&mut app, &ctx, dialog).is_err());
        assert!(app.framework.dialogs.stack().contains(dialog), "the dialog stays open");
        assert_eq!(app.session.documents()[0].doc.layer_count(), 2, "nothing was copied");
    }

    /// The choice names a document, not a tab position: reordering tabs or closing another
    /// document while the dialog is open still copies into the one picked.
    #[test]
    fn the_picked_document_receives_the_copy_after_tabs_move_or_close() {
        for change in ["move", "close"] {
            let mut app = three_docs();
            let ctx = app.ctx().clone();
            let dialog = invoke(&mut app);
            let pick = key(&app, 2);
            set(&mut app, dialog, "document", pick).unwrap();
            if change == "move" {
                // Spare to the front: Card now sits where Spare was.
                app.session.move_document(2, 0).unwrap();
            } else {
                // Card closes: Spare moves up into its place.
                app.session.close(1).unwrap();
            }
            confirm(&mut app, &ctx, dialog).unwrap();
            let docs = app.session.documents();
            let spare = docs.iter().position(|d| d.doc.name == "Spare").unwrap();
            let spare_names: Vec<_> = docs[spare].doc.walk().into_iter().map(|(_, _, l)| l.name.clone()).collect();
            assert!(spare_names.contains(&"Ink".to_string()), "{change}: Spare receives the copy: {spare_names:?}");
            if let Some(card) = docs.iter().position(|d| d.doc.name == "Card") {
                assert_eq!(docs[card].doc.layer_count(), 1, "{change}: Card is untouched");
            }
            let poster = docs.iter().position(|d| d.doc.name == "Poster").unwrap();
            assert_eq!(docs[poster].doc.layer_count(), 2, "{change}: the source is untouched");
        }
    }

    /// Closing the picked document refuses OK with the reason and keeps the dialog open.
    #[test]
    fn a_closed_destination_refuses_and_keeps_the_dialog() {
        let mut app = three_docs();
        let ctx = app.ctx().clone();
        let dialog = invoke(&mut app);
        let pick = key(&app, 2);
        set(&mut app, dialog, "document", pick).unwrap();
        app.session.close(2).unwrap();
        let err = confirm(&mut app, &ctx, dialog).unwrap_err();
        assert!(err.contains("no longer open"), "{err}");
        assert!(app.framework.dialogs.stack().contains(dialog), "the dialog stays open");
        assert_eq!(app.session.documents()[1].doc.layer_count(), 1, "Card, now in Spare's place, is untouched");
        assert_eq!(app.session.documents()[0].doc.layer_count(), 2, "nothing was copied");
    }
}

#[cfg(test)]
#[path = "duplicate_layer_indexed_tests.rs"]
mod duplicate_layer_indexed_tests;
