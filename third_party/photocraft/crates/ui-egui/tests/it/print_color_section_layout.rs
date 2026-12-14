//! #14129: the real Print dialog's Color Management section in each handling mode.
use std::sync::Arc;

use craft::print::ui::{Feedback, HostedPrint};
use craft::ui::dialog::DialogId;
use egui::accesskit::{Role, Toggled};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::print_cmds::PrintExt;
use serde_json::{Value, json};

use super::super::custom_paper_tests::{app_with_document, assert_no_system_listing, fields, harness, set_fields};
use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

const ENABLE: &str = "Remember to enable the printer's color management in the print settings dialog box.";
const DISABLE: &str = "Remember to disable the printer's color management in the print settings dialog box.";
const PROFILE: &str = "Document Profile";
const HANDLING: &str = "Color Handling";
const PRINTER_PROFILE: &str = "Printer Profile";
const INTENT: &str = "Rendering Intent";
const BPC: &str = "Black Point Compensation";

fn text_y(h: &H, text: &str) -> Option<f32> {
    h.query_all_by_value(text).next().or_else(|| h.query_by_label(text)).map(|node| node.rect().center().y)
}

fn choose_handling(h: &mut H, label: &str) {
    h.get_by_role_and_label(Role::ComboBox, HANDLING).click();
    h.run_steps(3);
    h.get_by_label(label).click();
    h.run_steps(3);
}

fn assert_controls(h: &H, disabled: bool, bpc: Toggled) {
    for label in [PRINTER_PROFILE, INTENT] {
        assert_eq!(h.get_by_role_and_label(Role::ComboBox, label).accesskit_node().is_disabled(), disabled, "{label}");
    }
    let bpc_node = h.get_by_role_and_label(Role::CheckBox, BPC);
    assert_eq!(bpc_node.accesskit_node().is_disabled(), disabled);
    assert_eq!(bpc_node.accesskit_node().toggled(), Some(bpc));
}

fn assert_layout(h: &H, warning: &str) -> Result<(), &'static str> {
    assert!(h.query_all_by_label(PROFILE).next().is_some(), "the Document Profile label");
    let y = [
        text_y(h, warning).ok_or("missing the driver instruction")?,
        text_y(h, "sRGB IEC61966-2.1").ok_or("missing the document's ICC profile name")?,
        h.get_by_role_and_label(Role::ComboBox, HANDLING).rect().center().y,
        h.get_by_role_and_label(Role::ComboBox, PRINTER_PROFILE).rect().center().y,
        h.get_by_role_and_label(Role::ComboBox, INTENT).rect().center().y,
        h.get_by_role_and_label(Role::CheckBox, BPC).rect().center().y,
    ];
    assert!(y.windows(2).all(|pair| pair[0] < pair[1]), "color management rows must be in order: {y:?}");
    Ok(())
}

fn print_params(h: &mut H, id: DialogId) -> Result<Value, &'static str> {
    let print = h.state_mut().framework.dialogs.get_mut_by_id::<HostedPrint>(id).ok_or("the Print dialog is closed")?;
    Ok(super::print_params(print.fields_mut()))
}

#[test]
fn managed_colors_show_the_profile_and_driver_warning_without_an_installed_printer() -> Result<(), &'static str> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    *app.session.printer_source_mut() = Some(Arc::new(Vec::new));
    app.run("file.new", json!({"width": 120, "height": 80, "profile": "srgb"})).map_err(|_| "could not create the sRGB fixture")?;
    let id = photocraft_engine::print_cmds::with_spooler(|| super::open_print(&mut app));
    set_fields(&mut app, id, json!({"dryRun": true, "bpc": true, "intent": "perceptual"}));
    let mut h = harness(app);
    let print = h.state_mut().framework.dialogs.get_mut_by_id::<HostedPrint>(id).ok_or("the Print dialog is closed")?;
    assert!(print.state().printers.is_empty());
    assert_eq!(print.state().message, Some(Feedback::NoPrinters));
    assert_no_system_listing();
    assert_eq!(fields(&h, id)["printer"], "");
    assert_eq!(fields(&h, id)["colorHandling"], "printerManages");
    assert_layout(&h, ENABLE)?;
    assert!(text_y(&h, DISABLE).is_none());
    assert_controls(&h, true, Toggled::False);
    let ctx = h.state().ctx().clone();
    assert!(h.state_mut().framework.dialogs.set_json_field(&ctx, id, "printerManagedBpc", json!(true)).is_err());
    let params = print_params(&mut h, id)?;
    assert_eq!(params["bpc"], true);
    assert_eq!(params["intent"], "perceptual");
    for key in ["enablePrinterColorManagement", "disablePrinterColorManagement", "documentProfile", "printerManagedBpc"] {
        assert!(params.get(key).is_none(), "{key} is presentation only");
    }

    choose_handling(&mut h, "PhotoCraft Manages Colors");
    assert_eq!(fields(&h, id)["colorHandling"], "photocraftManages");
    assert_layout(&h, DISABLE)?;
    assert!(text_y(&h, ENABLE).is_none());
    assert_controls(&h, false, Toggled::True);
    h.get_by_role_and_label(Role::CheckBox, BPC).click();
    h.run_steps(3);
    assert_eq!(print_params(&mut h, id)?["bpc"], false);

    choose_handling(&mut h, "No Color Management");
    assert_eq!(fields(&h, id)["colorHandling"], "noColorManagement");
    for label in [ENABLE, DISABLE, PROFILE, PRINTER_PROFILE, INTENT, BPC] {
        assert!(text_y(&h, label).is_none(), "{label} is absent with No Color Management");
    }
    assert_eq!(print_params(&mut h, id)?["bpc"], false);

    choose_handling(&mut h, "PhotoCraft Manages Colors");
    assert_controls(&h, false, Toggled::False);
    Ok(())
}

#[test]
fn document_profile_falls_back_to_lab_color_for_an_untagged_lab_document() {
    let (app, _) = app_with_document(json!({"width": 120, "height": 80, "mode": "lab", "profile": "none"}), None);
    assert!(app.session.active().is_some_and(|state| state.doc.icc_profile.is_none()));
    let h = harness(app);
    assert!(h.query_all_by_label(PROFILE).next().is_some());
    assert!(text_y(&h, "Lab Color").is_some());
}
