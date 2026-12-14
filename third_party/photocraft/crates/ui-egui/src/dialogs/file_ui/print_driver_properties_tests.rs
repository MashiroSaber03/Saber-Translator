//! #21486: Print's Properties… opens the printer driver's own settings for the job (paper type, quality, borderless),
//! and the settings chosen there go with the print. A stand-in takes the driver dialog's place.

use std::sync::Arc;

use craft::print::ui::HostedPrint;
use craft::ui::dialog::DialogId;
use photocraft_engine::print_cmds::PrintExt as _;
use serde_json::{Value, json};

use super::print::{driver_properties, print_params};
use super::tests::{app, pass};
use super::{open_print, take};
use crate::PhotocraftApp;

/// Synthetic driver settings: a DEVMODEW of 220 bytes plus 16 private driver bytes, each a `seed` pattern so two sets
/// differ, with `dmFields` saying only the paper size is set.
fn driver_settings(seed: u8) -> craft_print::rgb::DevMode {
    let mut b: Vec<u8> = (0..236usize).map(|i| (i as u8).wrapping_add(seed)).collect();
    b[68..70].copy_from_slice(&220u16.to_le_bytes());
    b[70..72].copy_from_slice(&16u16.to_le_bytes());
    b[72..76].copy_from_slice(&0x2u32.to_le_bytes());
    craft_print::rgb::DevMode::from_bytes(b).expect("valid driver settings")
}

/// Print opened over two listed printers, "Studio" the default and chosen.
fn opened() -> (Box<PhotocraftApp>, DialogId) {
    let mut app = app();
    let listed = |name: &str, default| craft::print::Printer { name: name.into(), default, two_sided: None, description: String::new() };
    *app.session.printer_source_mut() = Some(Arc::new(move || vec![listed("Studio", true), listed("Office", false)]));
    let id = open_print(&mut app);
    turn(&mut app);
    (app, id)
}

/// One pass of the dialogs and of the app's taker. The spooler is held around the taker only, where the printer list
/// is asked for, so another print test holding it cannot leave the dialog without its list, and the passes between
/// leave it free for the other print tests of this binary.
fn turn(app: &mut PhotocraftApp) {
    let ctx = app.ctx().clone();
    pass(app);
    photocraft_engine::print_cmds::with_spooler(|| take(app, &ctx));
    pass(app);
}

/// Properties… with `driver` standing in for the driver's dialog. The spooler is held around the call only (the call
/// takes it again on the same thread), so another print test of this binary holding it cannot skip the stand-in.
fn properties(app: &mut PhotocraftApp, driver: impl FnOnce(&mut craft_print::Job) -> Result<bool, craft_print::Error>) {
    photocraft_engine::print_cmds::with_spooler(|| driver_properties(app, driver));
}

/// The driver settings the print would hand the driver.
fn printed_settings(app: &mut PhotocraftApp, id: DialogId) -> Value {
    let dialog = app.framework.dialogs.get_mut_by_id::<HostedPrint>(id).expect("Print is open");
    print_params(dialog.fields())["printerSettings"].clone()
}

#[test]
fn settings_chosen_in_properties_go_with_the_print_and_reopen_there() {
    let (mut app, id) = opened();
    let chosen = driver_settings(7);
    let mut asked = None;
    properties(&mut app, |job| {
        asked = Some((job.printer.clone(), job.driver_settings.is_some()));
        job.driver_settings = Some(craft_print::DriverSettings::new("Studio", chosen.clone()));
        Ok(true)
    });
    assert_eq!(asked, Some((Some("Studio".to_string()), false)), "the chosen printer's dialog, on the driver's own settings");
    assert_eq!(printed_settings(&mut app, id), json!(chosen.to_hex()), "the print takes the chosen settings");

    let mut reopened = None;
    properties(&mut app, |job| {
        reopened = job.driver_settings.as_ref().map(|s| (s.printer().to_string(), s.dev_mode().to_hex()));
        Ok(false)
    });
    assert_eq!(reopened, Some(("Studio".to_string(), chosen.to_hex())), "Properties… opens on the settings chosen before");
    assert_eq!(printed_settings(&mut app, id), json!(chosen.to_hex()), "Cancel keeps them");
}

#[test]
fn a_driver_dialog_that_fails_keeps_the_earlier_settings() {
    let (mut app, id) = opened();
    let chosen = driver_settings(3);
    properties(&mut app, |job| {
        job.driver_settings = Some(craft_print::DriverSettings::new("Studio", chosen.clone()));
        Ok(true)
    });
    properties(&mut app, |job| {
        job.driver_settings = Some(craft_print::DriverSettings::new("Studio", driver_settings(9)));
        Err(craft_print::Error::Spool("the printer driver's settings dialog could not be shown".into()))
    });
    assert_eq!(printed_settings(&mut app, id), json!(chosen.to_hex()), "a failed dialog changes nothing");
}

#[test]
fn driver_settings_stay_with_the_printer_they_were_chosen_for() {
    let (mut app, id) = opened();
    properties(&mut app, |job| {
        job.driver_settings = Some(craft_print::DriverSettings::new("Studio", driver_settings(5)));
        Ok(true)
    });
    let kept = printed_settings(&mut app, id);
    assert_ne!(kept, Value::Null, "the settings are kept for Studio");
    let ctx = app.ctx().clone();
    app.framework.dialogs.set_json_field(&ctx, id, "printer", json!("Studio")).unwrap();
    turn(&mut app);
    assert_eq!(printed_settings(&mut app, id), kept, "choosing Studio again keeps its settings");
    app.framework.dialogs.set_json_field(&ctx, id, "printer", json!("Office")).unwrap();
    turn(&mut app);
    assert_eq!(printed_settings(&mut app, id), Value::Null, "Office starts from its own driver settings");
}
