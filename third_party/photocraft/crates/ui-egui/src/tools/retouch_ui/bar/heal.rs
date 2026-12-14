//! The Retouch options bar's healing family: Remove, Patch, Content-Aware Move, Spot Healing, Clone Stamp and
//! Healing Brush. Also holds the cells the toning and selection families share.

use craft::behavior::{IconId, NumberCodec, Value};
use craft::ui::buttons::{Button, ToggleButton};
use craft::ui::choice::{Checkbox, Radio, RadioGroup, Segmented};
use craft::ui::contract::{Bind, Entry, FieldLayout, Props as _, Show as _, ShowContainer as _, SideLabel, Sizing, bind_tracked};
use craft::ui::display::{Divider, Shade, Text};
use craft::ui::form::Field;
use craft::ui::layout_components::Row;
use craft::ui::pickers::Select;
use craft::ui::popover::Popover;
use craft::ui::primitives::IconSpec;
use craft::ui::runtime::access::PopupKind;
use craft::ui::runtime::env::Env;
use craft::ui::style::TypeRole;
use craft::ui::text::{NumberField, NumberValue, RangeAlert};
use photocraft_engine::presets::PresetsExt;
use serde_json::Value as Json;

use crate::PhotocraftApp;
use crate::option_cells::{hint, number};
use crate::state::Tool;

/// The tooltip of the Structure field of Content-Aware Move.
const STRUCTURE_TIP: &str = "Adjust how strictly the source structure is preserved";
/// The tooltip of the Color field of Content-Aware Move.
const COLOR_TIP: &str = "Adjust how much the source color can be modified";

/// A check box over `value`, with an optional tooltip.
pub(super) fn check(ui: &mut egui::Ui, label: &str, value: Bind<'_, bool>, enabled: bool, tip: Option<&str>) {
    let mut cell = Checkbox::new(value).label(label.to_owned()).enabled(enabled);
    if let Some(tip) = tip {
        cell = cell.tooltip(tip.to_owned());
    }
    cell.show(ui);
}

/// A select over `entries` captioned by a field label, with an optional tooltip.
pub(super) fn choose<T: Value + Clone + 'static>(
    ui: &mut egui::Ui,
    caption: &str,
    mut value: Bind<'_, T>,
    entries: &[Entry<T>],
    enabled: bool,
    tip: Option<&str>,
) {
    Field::new(caption.to_owned()).show(ui, |ui, _| {
        let mut cell = Select::new(caption.to_owned(), value.reborrowed(), entries).enabled(enabled);
        if let Some(tip) = tip {
            cell = cell.tooltip(tip.to_owned());
        }
        cell.show(ui);
    });
}

/// The entries of a string option from `(engine value, label)` pairs.
pub(super) fn string_entries(items: &[(&str, &str)]) -> Vec<Entry<String>> {
    items.iter().map(|(value, label)| Entry::new((*value).to_owned(), (*label).to_owned())).collect()
}

/// A radio group over a string option, laid out on one line so the options bar does not clip the choices (#16337).
fn radios(ui: &mut egui::Ui, label: &str, value: Bind<'_, String>, items: &[(&str, &str)]) {
    RadioGroup::new(label.to_owned(), value).show(ui, |ui, _| {
        Row::new().show(ui, |ui, _| {
            for (v, l) in items {
                Radio::new((*v).to_owned()).label((*l).to_owned()).show(ui);
            }
        });
    });
}

/// The first alert of two cells, both of which have been shown.
fn first(a: Option<RangeAlert>, b: Option<RangeAlert>) -> Option<RangeAlert> {
    a.or(b)
}

/// Remove's options. The apply and cancel pair belongs to the bar's pending strip.
pub(super) fn remove(ui: &mut egui::Ui, app: &mut PhotocraftApp) -> Option<RangeAlert> {
    let composite = crate::canvas::paint_target(app).as_str() == Some("pixels");
    // Add to / Subtract from brushed area first, right after the tool preset picker, as the
    // reference's pair of brush icons (#12543). The segment's words are its hover tooltip and its
    // accessible name; Add is picked by default and after Reset Tool.
    let modes = [
        Entry::new(false, tl!("Add to brushed area").to_owned()).icon(IconId::new("plus")),
        Entry::new(true, tl!("Subtract from brushed area").to_owned()).icon(IconId::new("minus")),
    ];
    Segmented::new(tl!("Brushed area").to_owned(), bind_tracked!(app.ui.tool_options => remove_subtract), &modes).show(ui);
    Divider::vertical().show(ui);
    generative_mode(ui, app);
    let (sample_all, after_each, new_layer) = bind_tracked!(app.ui.tool_options => sample_all.remove, remove_after_each_stroke, remove_new_layer);
    // The reference's options bar, in its order and words (#12546).
    check(ui, tl!("Sample all layers"), sample_all, true, Some(tl!("Sample content from all visible layers")));
    check(ui, tl!("Remove after each stroke"), after_each, true, Some(tl!("Remove area after a single stroke")));
    check(ui, tl!("Create new layer"), new_layer, composite, Some(tl!("Create new layer with results")));
    None
}

/// Whether the Remove tool's Generative AI mode popup is open, kept by the framework per viewer.
#[derive(Clone, Copy, Default)]
struct GenerativeOpen(bool);

/// Why Auto and Generative AI on are greyed: no generative fill is wired through craft-ai-integrations yet.
const NO_GENERATIVE_FILL: &str = "Generative fill is not available in PhotoCraft yet, so the Remove tool fills without generative AI";

/// The Remove tool's Generative AI mode button and its popup (#12558): Mode (Auto, Generative AI on,
/// Generative AI off) and Generative AI processing (Cloud, Device), the processing greyed while the mode
/// is Off. The button shows the current mode. Auto and On are greyed with the reason, since no generative
/// fill is available; Off keeps today's fill.
fn generative_mode(ui: &mut egui::Ui, app: &mut PhotocraftApp) {
    use crate::state::{GenerativeMode, GenerativeProcessing};
    // Copies, written back only on a pick: a borrow of the tracked options every frame moves their revision.
    let mut picked = app.ui.tool_options.remove_generative;
    let caption = match picked.mode {
        GenerativeMode::Auto => tl!("Auto"),
        GenerativeMode::On => tl!("Generative AI on"),
        GenerativeMode::Off => tl!("Generative AI off"),
    };
    let off = picked.mode == GenerativeMode::Off;
    Row::new().show(ui, |ui, cx| {
        let open = &mut cx.memory.shown::<GenerativeOpen>(cx.id).0;
        let button = Button::new(caption.to_owned())
            .trailing_icon(IconId::new("chevron_down"))
            .popup(PopupKind::Dialog)
            .expanded(*open)
            .tooltip(tl!("Choose whether the Remove tool can use generative AI. Auto decides depending on the scene").to_owned())
            .show(ui)
            .response;
        if craft::ui::contract::clicked(&button) {
            *open = !*open;
        }
        Popover::new(tl!("Generative AI mode").to_owned(), Bind::bound(open)).opened_by(&button).show(ui, |ui, _| {
            Text::new(tl!("Mode").to_owned()).role(TypeRole::BodyStrong).show(ui);
            RadioGroup::new(tl!("Mode").to_owned(), Bind::bound(&mut picked.mode)).show(ui, |ui, _| {
                let why = tl!(NO_GENERATIVE_FILL).to_owned();
                Radio::new(GenerativeMode::Auto)
                    .label(tl!("Auto").to_owned())
                    .detail(tl!("May use generative AI").to_owned())
                    .enabled(false)
                    .tooltip(why.clone())
                    .show(ui);
                Radio::new(GenerativeMode::On).label(tl!("Generative AI on").to_owned()).enabled(false).tooltip(why).show(ui);
                Radio::new(GenerativeMode::Off).label(tl!("Generative AI off").to_owned()).show(ui);
            });
            Divider::horizontal().show(ui);
            let shade = if off { Shade::Faint } else { Shade::Normal };
            Text::new(tl!("Generative AI processing").to_owned()).role(TypeRole::BodyStrong).shade(shade).enabled(!off).show(ui);
            RadioGroup::new(tl!("Generative AI processing").to_owned(), Bind::bound(&mut picked.processing)).enabled(!off).show(ui, |ui, _| {
                Radio::new(GenerativeProcessing::Cloud).label(tl!("Cloud").to_owned()).enabled(!off).show(ui);
                Radio::new(GenerativeProcessing::Device).label(tl!("Device").to_owned()).enabled(!off).show(ui);
            });
        });
    });
    if picked != app.ui.tool_options.remove_generative {
        app.ui.tool_options.remove_generative = picked;
    }
}

/// Patch's options: the lasso's operation, then Normal (Source / Destination) or Content-Aware.
pub(super) fn patch(ui: &mut egui::Ui, app: &mut PhotocraftApp) -> Option<RangeAlert> {
    crate::panels::options_bar::selection::operation_segments(app, ui, true);
    Divider::vertical().show(ui);
    let kinds = [Entry::new(false, tl!("Normal")), Entry::new(true, tl!("Content-Aware"))];
    choose(ui, tl!("Patch"), bind_tracked!(app.ui.tool_options => patch_content_aware), &kinds, true, Some(tl!("Choose how the Patch tool fills a selection")));
    let alert = if app.ui.tool_options.patch_content_aware {
        let (structure, color, sample_all) = bind_tracked!(app.ui.tool_options => patch_structure, patch_color, sample_all.patch);
        let structure = number(tl!("Structure"), structure, 1.0..=7.0)
            .whole()
            .popup_slider()
            .tooltip(tl!("Control how closely the patch preserves edges and texture"))
            .show(ui)
            .out_of_range;
        let color = number(tl!("Color"), color, 0.0..=10.0)
            .whole()
            .popup_slider()
            .tooltip(tl!("Control how much the patch color adapts to its surroundings"))
            .show(ui)
            .out_of_range;
        check(ui, tl!("Sample All Layers"), sample_all, true, None);
        first(structure, color)
    } else {
        radios(ui, tl!("Patch"), bind_tracked!(app.ui.tool_options => patch_mode), &[("source", tl!("Source")), ("destination", tl!("Destination"))]);
        check(ui, tl!("Transparent"), bind_tracked!(app.ui.tool_options => patch_transparent), true, Some(tl!("Use transparency when blending patch")));
        let diffusion = bind_tracked!(app.ui.tool_options => patch_diffusion);
        number(tl!("Diffusion"), diffusion, 1.0..=7.0).whole().popup_slider().tooltip(tl!("Adjust the degree of diffusion")).show(ui).out_of_range
    };
    Divider::vertical().show(ui);
    hint(ui, tl!("Lasso around an area, then drag the selection"));
    alert
}

/// Content-Aware Move's options; every cell is disabled while the Transform On Drop box is up.
pub(super) fn content_aware_move(ui: &mut egui::Ui, app: &mut PhotocraftApp) -> Option<RangeAlert> {
    let live = crate::cam_transform::active(app);
    crate::panels::options_bar::selection::operation_segments(app, ui, !live);
    Divider::vertical().show(ui);
    let (mode, cam_structure, cam_color, sample_all, on_drop) =
        bind_tracked!(app.ui.tool_options => cam_mode, cam_structure, cam_color, sample_all.content_aware_move, cam_transform_on_drop);
    let modes = string_entries(&[("move", tl!("Move")), ("extend", tl!("Extend"))]);
    choose(ui, tl!("Mode"), mode, &modes, !live, Some(tl!("Choose a remix mode")));
    let structure = number(tl!("Structure"), cam_structure, 1.0..=7.0).whole().popup_slider().tooltip(tl!(STRUCTURE_TIP)).enabled(!live).show(ui).out_of_range;
    let color = number(tl!("Color"), cam_color, 0.0..=10.0).whole().popup_slider().tooltip(tl!(COLOR_TIP)).enabled(!live).show(ui).out_of_range;
    check(ui, tl!("Sample All Layers"), sample_all, !live, Some(tl!("Enable to remix all layers")));
    check(ui, tl!("Transform On Drop"), on_drop, !live, Some(tl!("Allows rotation and scaling of selection")));
    if !live {
        Divider::vertical().show(ui);
        hint(ui, tl!("Lasso around an area, then drag the selection"));
    }
    first(structure, color)
}

/// Spot Healing's options.
pub(super) fn spot_healing(ui: &mut egui::Ui, app: &mut PhotocraftApp) -> Option<RangeAlert> {
    let (mut spot_type, sample_all) = bind_tracked!(app.ui.tool_options => spot_type, sample_all.spot_healing);
    Field::new(tl!("Type")).show(ui, |ui, _| {
        radios(
            ui,
            tl!("Type"),
            spot_type.reborrowed(),
            &[("contentAware", tl!("Content-Aware")), ("createTexture", tl!("Create Texture")), ("proximityMatch", tl!("Proximity Match"))],
        );
    });
    Divider::vertical().show(ui);
    check(ui, tl!("Sample All Layers"), sample_all, true, None);
    None
}

/// The measured Healing angle discards a typed fraction rather than rounding it. The shared
/// number field still owns parsing, the range, stepping, scrubbing and range alerts.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HealingAngle(f32);

impl NumberValue for HealingAngle {
    fn number(&self) -> Option<f64> {
        Some(f64::from(self.0))
    }
    fn of_number(number: f64) -> Self {
        Self(number.trunc() as f32)
    }
    fn blank() -> Option<Self> {
        None
    }
    fn named(&self) -> Option<u32> {
        None
    }
    fn from_name(_: u32) -> Option<Self> {
        None
    }
}

/// Healing-only Angle and Pressure for Size, after Sample. The shell switches in the active
/// tool's brush; the same keyed command path as Brush Settings keeps the other tools independent.
fn healing_brush_controls(ui: &mut egui::Ui, app: &mut PhotocraftApp) -> Option<RangeAlert> {
    let before = (*app.session.tools.brush).clone();
    let mut brush = before.clone();
    let mut angle = HealingAngle(brush.angle);
    let shown = Field::new(tl!("Angle"))
        .side(SideLabel::new().scrub(true).icon(IconSpec::svg(IconId::new("rotate_cw"))).layout(FieldLayout::Inside))
        .sizing(Sizing::Content)
        .show(ui, |ui, _| {
            NumberField::named(tl!("Angle"), Bind::bound(&mut angle))
                .range(-180.0..=180.0)
                .step(1.0)
                .codec(NumberCodec::new(Env::of(ui).units().reader(None), 0))
                .unit("°")
                .scrub_by_label()
                .tooltip(tl!("Set the brush angle"))
                .show(ui)
        })
        .inner;
    let mut key = None;
    let mut alert = None;
    if let Some(shown) = shown {
        brush.angle = angle.0;
        key = shown.edit.events.iter().find_map(|e| crate::history_keys::coalesce("brush", e));
        // The original angle control truncates before deciding whether a typed value is out of range.
        alert = shown.out_of_range.filter(|alert| !alert.range.contains(&alert.typed.trunc()));
    }
    let pressure = ToggleButton::new(tl!("Always use pressure for size"), Bind::given(brush.pressure_size))
        .icon(IconId::new("target"))
        .icon_only()
        .tooltip(tl!("Always use Pressure for Size. When off, Brush Preset controls pressure").to_owned())
        .show(ui);
    if let Some(on) = pressure.value().copied() {
        brush.pressure_size = on;
        key = pressure.events.iter().find_map(|e| crate::history_keys::coalesce("brush", e)).or(key);
    }
    crate::brush_panel::commit_keyed(app, &before, &brush, key);
    alert
}

/// The options of Clone Stamp and Healing Brush. In an Indexed Color document the Clone Stamp's
/// Sample greys at Current Layer and keeps the stored choice for other documents (#12613).
pub(super) fn clone(ui: &mut egui::Ui, app: &mut PhotocraftApp) -> Option<RangeAlert> {
    let source_unset = app.session.presets().clone.active().source.is_none();
    let clone_stamp = app.ui.tool == Tool::CloneStamp;
    let indexed = crate::retouch_ui::clone_stamp_indexed(app);
    {
        let (aligned, clone_sample) = if app.ui.tool == Tool::Healing {
            bind_tracked!(app.ui.tool_options => healing_aligned, clone_sample)
        } else {
            bind_tracked!(app.ui.tool_options => clone_aligned, clone_sample)
        };
        check(ui, tl!("Aligned"), aligned, true, clone_stamp.then(|| tl!("Keep the same source offset between strokes")));
        let samples = string_entries(&[("current", tl!("Current Layer")), ("currentAndBelow", tl!("Current & Below")), ("all", tl!("All Layers"))]);
        let mut greyed = "current".to_owned();
        let sample = if indexed { Bind::bound(&mut greyed) } else { clone_sample };
        choose(ui, tl!("Sample"), sample, &samples, !indexed, clone_stamp.then(|| tl!("Choose which layers to sample")));
    }
    let alert = if app.ui.tool == Tool::Healing { healing_brush_controls(ui, app) } else { None };
    if source_unset {
        Divider::vertical().show(ui);
        hint(ui, crate::i18n::fmt(tl!("{key}-click to set the source"), &[("key", &crate::shortcuts::pretty("Alt"))]));
    }
    alert
}

#[allow(dead_code)]
fn _json_is_not_used(_: Json) {}
