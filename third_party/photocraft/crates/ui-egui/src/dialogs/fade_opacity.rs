//! Edit › Fade's Opacity (#13811): whole percents 0 to 100, a field with `%` over a slider. Typed text is read without
//! its dot, as the reference application reads it (`12.3` is 123, `0.4` is 4); a typed value past the range becomes
//! the closest end and, once the field is left, raises the range alert. Text that isn't a number keeps the value. A
//! slider drag, an arrow key, the wheel or an accessibility set-value is not typed text: it moves by whole percents
//! and never alerts. A double click on the slider or the field resets it to 100.

use craft::behavior::NumberCodec;
use craft::ui::contract::{Bind, Show as _};
use craft::ui::dialog::Alert;
use craft::ui::form::SliderField;
use craft::ui::patterns::form_dialogs::Param;
use craft::ui::runtime::env::{Env, Label};
use craft::ui::text::RangeAlert;

use crate::PhotocraftApp;

const KEY: &str = "opacity";
const DEFAULT: f64 = 100.0;

/// Typed Opacity text as the reference application reads it: the decimal mark is dropped, so `12.3` is 123, `0.40` is
/// 40 and `0.4` is 4. `None` for text that is not a number.
pub(crate) fn read_typed(text: &str) -> Option<f64> {
    let digits: String = text.trim().chars().filter(|c| !matches!(c, '.' | ',')).collect();
    digits.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// The Opacity row of the Fade dialog, labelled `label`, in place of the schema's range row.
pub(crate) fn param(label: Label) -> Param {
    Param::custom(KEY, label.clone(), move |ui, fields, cx| {
        let value = fields.number(KEY).filter(|v| v.is_finite()).unwrap_or(DEFAULT).round().clamp(0.0, 100.0);
        let codec = NumberCodec::new(Env::of(ui).units().reader(None), 0).parse_with(read_typed);
        let shown = SliderField::new(label.clone(), Bind::given(value).reset(DEFAULT), 0.0..=100.0).number_codec(codec).step(1.0).unit("%").show(ui);
        if let Some(alert) = shown.out_of_range.clone() {
            ui.ctx().data_mut(|d| d.insert_temp(alert_id(), Some((alert, Env::of(ui)))));
            // The Enter that left the field raises the alert and does not also confirm Fade: the dialog stays open
            // with the closest value for the user to check (#13815).
            cx.unparsed(true);
        }
        if let Some(v) = shown.edit.value().copied().filter(|v| v.is_finite()) {
            fields.set(KEY, v.round().clamp(0.0, 100.0));
        }
        shown.edit.response
    })
    .opens_with(DEFAULT)
}

/// Where the Opacity field leaves its range alert for [`show_alert`].
fn alert_id() -> egui::Id {
    egui::Id::unique("pc-fade-opacity-alert")
}

/// Opens the Opacity field's range alert, titled as the dialog: "An integer between 0 and 100 is required. Closest
/// value inserted.", the ends written as plain whole numbers.
pub(crate) fn show_alert(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some((mut alert, env)) = ctx.data_mut(|d| d.remove_temp::<Option<(RangeAlert, Env)>>(alert_id())).flatten() else { return };
    alert.whole = true;
    alert.unit = None;
    alert.unit_kind = None;
    alert.decimals = 0..=0;
    let _ = crate::dialogs::alerts::show(app, Alert::range(tl!("Fade"), &alert, &env));
}

#[cfg(test)]
#[path = "fade_opacity_field_tests.rs"]
mod tests;
