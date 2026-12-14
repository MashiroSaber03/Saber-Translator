//! The operating system's colour dialog in place of the Color Picker (#19868).
//!
//! With Preferences > General > Color Picker set to the system picker, every picker opener still opens its
//! `ColorPickerDialog` on the host through [`open`], so the picker's target, its OK and Cancel paths and its history
//! names stay the ones the app's own picker has. The picker is `external`: it draws only a modal layer that blocks
//! the window, and the system dialog runs on a thread of its own with the picker's colour. [`pump`] (the first
//! `dialogs::TAKERS` row) files its answer: OK sets the picked colour as RGB and confirms the picker, Cancel cancels
//! it. The system dialog never previews and never samples the canvas. Where there is no system dialog (macOS, Linux,
//! the web build) the setting has no effect; a system dialog that cannot open shows the app's own picker instead.

use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::Duration;

use craft::color_ui::ui::{ColorPickerDialog, PickedColor};
use craft::theme::Srgba;
use craft::ui::dialog::DialogId;
use photocraft_engine::prefs::ColorPicker;

use crate::PhotocraftApp;

/// What the system dialog answered: the picked colour (OK), `None` (Cancel or Escape), or why it could not open.
pub(crate) type Answer = Result<Option<[u8; 3]>, String>;

/// The system dialogs that are open, each with the picker it answers for.
#[derive(Default)]
pub(crate) struct SystemPicks {
    pending: Vec<(DialogId, Receiver<Answer>)>,
    /// Tests: stands in for the operating system. Each opened dialog leaves its starting colour and the sender its
    /// answer goes through.
    #[cfg(test)]
    pub(crate) fake: Option<Vec<([u8; 3], Sender<Answer>)>>,
}

/// Whether this platform has a system colour dialog.
fn available(app: &PhotocraftApp) -> bool {
    #[cfg(test)]
    if app.system_picks.fake.is_some() {
        return true;
    }
    let _ = app;
    os::AVAILABLE
}

/// Whether the pickers open the system colour dialog: the preference asks for it and the platform has one.
pub(crate) fn chosen(app: &PhotocraftApp) -> bool {
    app.session.prefs().general.color_picker == ColorPicker::System && available(app)
}

/// Opens `dialog` on the host, under `parent` when it has one. With the system picker chosen the picker stands
/// aside for the system dialog, which opens on its colour; returns the picker's id either way.
pub(crate) fn open(app: &mut PhotocraftApp, dialog: ColorPickerDialog, parent: Option<DialogId>) -> DialogId {
    let system = chosen(app);
    let start = dialog.current().or(dialog.opening()).map_or([0; 3], |picked| rgb8(picked.color));
    // An external picker files no canvas eyedropper request, so nothing samples while the system dialog is up; its
    // own sampling settings stay for the built-in picker shown when the system dialog cannot open.
    let dialog = if system { dialog.external(true) } else { dialog };
    let id = match parent {
        Some(parent) => app.framework.dialogs.open_child(dialog, parent),
        None => app.framework.dialogs.open(dialog),
    };
    if system {
        // A picker opened again under the same id (the host replaced it) answers to the new system dialog only.
        app.system_picks.pending.retain(|(pending, _)| *pending != id);
        let (answer, answers) = channel();
        ask(app, start, answer);
        app.system_picks.pending.push((id, answers));
    }
    id
}

/// Starts the system dialog on `start`; its answer goes to `answer`.
fn ask(app: &mut PhotocraftApp, start: [u8; 3], answer: Sender<Answer>) {
    #[cfg(test)]
    if let Some(fake) = app.system_picks.fake.as_mut() {
        fake.push((start, answer));
        return;
    }
    let _ = app;
    let spawned = std::thread::Builder::new().name("system-color-dialog".into()).spawn({
        let answer = answer.clone();
        move || {
            // The picker may be gone by now; then nobody waits for the answer.
            let _ = answer.send(os::ask(start));
        }
    });
    if let Err(error) = spawned {
        let _ = answer.send(Err(error.to_string()));
    }
}

/// Once per pass, before the pickers' results are taken: files each answered system dialog on its picker. A picker
/// closed meanwhile (its parent closed, automation answered it) drops the answer.
pub(crate) fn pump(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if app.system_picks.pending.is_empty() {
        return;
    }
    for (id, answers) in std::mem::take(&mut app.system_picks.pending) {
        let answer = match answers.try_recv() {
            Ok(answer) => answer,
            Err(TryRecvError::Empty) => {
                // A picker closed meanwhile waits for nothing: no repaints until its system dialog answers.
                if app.framework.dialogs.get_by_id::<ColorPickerDialog>(id).is_some_and(ColorPickerDialog::is_external) {
                    app.system_picks.pending.push((id, answers));
                }
                continue;
            }
            Err(TryRecvError::Disconnected) => Ok(None),
        };
        let Some(picker) = app.framework.dialogs.get_mut_by_id::<ColorPickerDialog>(id).filter(|picker| picker.is_external()) else { continue };
        match answer {
            Ok(Some(rgb)) => {
                // The system dialog knows RGB only: the colour is stored as RGB, and a picker with opacity keeps its own.
                let alpha = picker.current().map_or(1.0, |c| c.color.a);
                let [r, g, b] = rgb.map(|v| f32::from(v) / 255.0);
                picker.set_color(PickedColor::rgb(Srgba { r, g, b, a: alpha }));
                app.framework.dialogs.confirm_by_id(ctx, id);
            }
            Ok(None) => {
                app.framework.dialogs.cancel_by_id(ctx, id);
            }
            Err(error) => {
                picker.set_external(false);
                log::warn!("system colour dialog: {error}");
                app.ui.status = tl!("The system color picker could not open, so the built-in Color Picker is shown.").into();
                app.ui.status_error = true;
            }
        }
    }
    // The system dialog's thread cannot wake the window; look again shortly while one is open.
    if !app.system_picks.pending.is_empty() {
        ctx.request_repaint_after(Duration::from_millis(100));
    }
}

/// A colour as 8-bit RGB.
fn rgb8(c: Srgba) -> [u8; 3] {
    c.to_rgb_array().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
}

/// Windows: the common colour dialog, owned by the app's window so it is modal over it.
#[cfg(target_os = "windows")]
mod os {
    use std::sync::Mutex;

    use winsafe::{self as w, co, prelude::*};

    pub(super) const AVAILABLE: bool = true;

    /// The dialog's custom colours, kept for the session as the dialog leaves them.
    static CUSTOM: Mutex<[[u8; 3]; 16]> = Mutex::new([[255; 3]; 16]);

    /// The app's window when it is the foreground window: the owner the dialog disables while it is open. Another
    /// program's window is never made the owner; the dialog then has none.
    fn owner() -> w::HWND {
        w::HWND::GetForegroundWindow().filter(|hwnd| hwnd.GetWindowThreadProcessId().1 == std::process::id()).unwrap_or(w::HWND::NULL)
    }

    /// Shows the dialog in its compact form on `start` and waits for it.
    pub(super) fn ask(start: [u8; 3]) -> super::Answer {
        let mut custom = CUSTOM.lock().map(|c| *c).unwrap_or([[255; 3]; 16]).map(|[r, g, b]| w::COLORREF::from_rgb(r, g, b));
        // The dialog borrows the custom colours only while it is open.
        let (picked, result) = {
            let mut cc = w::CHOOSECOLOR::default();
            cc.hwndOwner = owner();
            cc.Flags = co::CC::ANYCOLOR | co::CC::RGBINIT;
            cc.rgbResult = w::COLORREF::from_rgb(start[0], start[1], start[2]);
            cc.set_lpCustColors(Some(&mut custom));
            (w::ChooseColor(&mut cc).map_err(|e| e.to_string())?, cc.rgbResult)
        };
        if let Ok(mut kept) = CUSTOM.lock() {
            *kept = custom.map(|c| [c.GetRValue(), c.GetGValue(), c.GetBValue()]);
        }
        Ok(picked.then(|| [result.GetRValue(), result.GetGValue(), result.GetBValue()]))
    }
}

/// Everywhere else (macOS until craft-appkit offers its colour panel, Linux, the web build): no system colour dialog,
/// so the setting has no effect.
#[cfg(not(target_os = "windows"))]
mod os {
    pub(super) const AVAILABLE: bool = false;

    pub(super) fn ask(_: [u8; 3]) -> super::Answer {
        Err("this platform has no system color dialog".into())
    }
}

#[cfg(test)]
#[path = "system_color_picker_entry_points_tests.rs"]
mod entry_points_tests;
