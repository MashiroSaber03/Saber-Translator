//! #14142: Print's Labels line is the title of the document being printed, as its tab shows it at its view's zoom.

use craft::print::ui::HostedPrint;
use photocraft_engine::print_cmds::PrintExt;
use serde_json::json;

use super::custom_paper_tests::{app_with_document, assert_no_system_listing, set_fields};
use super::print::label_title;

#[test]
fn the_label_is_the_printed_documents_tab_title_at_its_view_zoom() {
    let (mut app, id) = app_with_document(json!({"width": 120, "height": 80, "name": "first"}), None);
    app.run("file.new", json!({"width": 60, "height": 40, "name": "second"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Blue"})).unwrap();
    app.sync_views();
    let active = app.session.active_index().unwrap();
    app.ui.views[active].zoom = 0.5;
    app.ui.views[0].zoom = 2.0;
    set_fields(&mut app, id, json!({"labels": true}));
    let fields = app.framework.dialogs.get_mut_by_id::<HostedPrint>(id).expect("the Print dialog is open").fields_mut().clone();
    let title = label_title(&app, fields.bool("labels") == Some(true)).expect("a title with Labels on");
    assert_eq!(title, "second @ 50% (Blue, RGB/8)", "the active document's title, not the other open document's");
    set_fields(&mut app, id, json!({"labels": false}));
    let fields = app.framework.dialogs.get_mut_by_id::<HostedPrint>(id).expect("the Print dialog is open").fields_mut().clone();
    assert_eq!(label_title(&app, fields.bool("labels") == Some(true)), None, "Labels off passes no title");
}

#[test]
fn print_one_copy_from_the_menu_uses_the_current_tab_title_without_recording_it() {
    let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    *app.session.printer_source_mut() = Some(std::sync::Arc::new(Vec::new));
    app.run("file.new", json!({"width": 48, "height": 32, "name": "first"})).unwrap();
    app.run("file.new", json!({"width": 48, "height": 32, "name": "second"})).unwrap();
    app.run("layer.new.layer", json!({"name": "Blue"})).unwrap();
    app.sync_views();
    let i = app.session.active_index().unwrap();
    app.ui.views[i].zoom = 0.5;
    app.ui.views[0].zoom = 2.0;

    let tmp = tempfile::tempdir().unwrap();
    let ctx = app.ctx().clone();
    for labels in [true, false] {
        let menu_output = tmp.path().join(format!("one-copy-{labels}.pdf"));
        let expected_output = tmp.path().join(format!("expected-{labels}.pdf"));
        // Seed the repeat settings with an explicit dry-run destination. Nothing reaches a printer.
        app.session.file_menu.last_print = Some(json!({
            "labels": labels, "copies": 3, "paper": "a4", "dryRun": true, "send": false, "output": menu_output
        }));
        let reply = crate::menus::invoke(&mut app, &ctx, "file.printOneCopy", json!({})).unwrap();
        assert_eq!(reply["copies"], json!(1));
        assert_eq!(reply["sent"], json!(false));
        let (id, params) = app.session.journal.last().unwrap();
        assert_eq!(id, "file.printOneCopy");
        assert!(params.get("labelText").is_none(), "a replay should use the next document's title");
        assert!(photocraft_engine::print_cmds::last_print(&app.session).unwrap().get("labelText").is_none());

        // A normal Print with the active tab's title produces the same page as Print One Copy.
        app.run(
            "file.print",
            json!({
                "labels": labels, "labelText": "second @ 50% (Blue, RGB/8)", "paper": "a4",
                "dryRun": true, "send": false, "output": expected_output
            }),
        )
        .unwrap();
        assert!(std::fs::read(&menu_output).unwrap() == std::fs::read(&expected_output).unwrap(), "different PDF with Labels {labels}");
    }
    assert_no_system_listing();
}
