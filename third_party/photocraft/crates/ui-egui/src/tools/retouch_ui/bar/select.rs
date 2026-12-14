//! The Retouch options bar's selection family: Quick Selection and Object Selection.

use craft::behavior::IconId;
use craft::behavior::geometry::SelectionOperation;
use craft::imaging::ui::select::{SelectionOpWords, selection_operations};
use craft::ui::buttons::{IconButton, ToggleButton};
use craft::ui::choice::{Radio, RadioGroup, Segmented};
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, ShowContainer as _, Trigger, bind_tracked, clicked};
use craft::ui::display::Divider;
use craft::ui::form::Field;
use craft::ui::menu::{Menu, MenuItem};
use craft::ui::pickers::Select;
use craft::ui::primitives::ContentPainterCx;
use craft::ui::runtime::access::PopupKind;
use craft::ui::runtime::env::Env;
use craft::ui::text::RangeAlert;
use egui::Color32;

use super::heal::check;
use crate::PhotocraftApp;
use crate::option_cells::{hint, number};
use crate::panels::options_bar::selection::select_subject;
use crate::state::{ObjectFinderMode, OverlayShow, QuickSelectionMode};

/// Quick Selection's New / Add / Subtract segments (#12925), after the preset picker: its own
/// mode in the tool options, without Intersect, apart from the per-tool modes the other selection
/// tools' bars keep in `ToolOptions::selection_modes`.
fn quick_mode(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let words = Env::of(ui).words::<SelectionOpWords>();
    let entries: Vec<Entry<SelectionOperation>> = selection_operations(&words).into_iter().take(3).collect();
    let current = match app.ui.tool_options.quick_selection_mode {
        QuickSelectionMode::New => SelectionOperation::New,
        QuickSelectionMode::Add => SelectionOperation::Add,
        QuickSelectionMode::Subtract => SelectionOperation::Subtract,
    };
    let picked = Segmented::new(tl!("Selection mode").to_owned(), Bind::given(current), &entries).show(ui).value().copied();
    if let Some(op) = picked {
        app.ui.tool_options.quick_selection_mode = match op {
            SelectionOperation::Add => QuickSelectionMode::Add,
            SelectionOperation::Subtract => QuickSelectionMode::Subtract,
            _ => QuickSelectionMode::New,
        };
    }
}

/// Quick Selection's options: the New / Add / Subtract mode (#12925), the brush tip's Angle
/// (#12926, the angle the Brush Settings panel shows), Sample All Layers, Enhance Edge and Select
/// Subject.
pub(super) fn quick_selection(ui: &mut egui::Ui, app: &mut PhotocraftApp) -> Option<RangeAlert> {
    quick_mode(app, ui);
    Divider::vertical().show(ui);
    let angle = super::tone::brush_angle(ui, app);
    let (sample_all, enhance_edge) = bind_tracked!(app.ui.tool_options => sample_all.quick_selection, enhance_edge);
    check(ui, tl!("Sample All Layers"), sample_all, true, None);
    check(ui, tl!("Enhance Edge"), enhance_edge, true, None);
    hint(ui, crate::i18n::fmt(tl!("{key} to subtract"), &[("key", &crate::shortcuts::pretty("Alt"))]));
    Divider::vertical().show(ui);
    select_subject(app, ui, tl!("No subject found — try Object Selection or the Lasso"));
    angle
}

/// A row of the Object Selection gear menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GearOption {
    Finder,
    Subtract,
    Auto,
    Manual,
}

/// The gear's four entries (#12857), in the reference's order.
fn gear_entries(o: &crate::state::ToolOptions) -> [Entry<GearOption>; 4] {
    let auto = o.object_finder_mode == ObjectFinderMode::Auto;
    [
        Entry::new(GearOption::Finder, tl!("Object Finder").to_string()).checked(o.object_finder),
        Entry::new(GearOption::Subtract, tl!("Object Subtract").to_string()).checked(o.object_subtract),
        Entry::new(GearOption::Auto, tl!("Auto Refresh").to_string()).checked(auto),
        Entry::new(GearOption::Manual, tl!("Manual Refresh").to_string()).checked(!auto),
    ]
}

/// The swatch of an Overlay Options colour: the name's colour in a square, both in the list's row and
/// on the closed dropdown (#12860).
fn overlay_swatch(id: &str, cx: &ContentPainterCx, rect: egui::Rect) {
    let rgb = crate::object_finder::OVERLAY_COLORS.iter().find(|(known, ..)| *known == id).map_or([0, 0, 0], |(.., rgb)| *rgb);
    cx.painter.add(egui::Shape::rect_filled(rect, egui::CornerRadius::same(1), Color32::from_rgb(rgb[0], rgb[1], rgb[2])));
}

/// The section the gear popup ends with (#12860): Color with its thirteen names and their swatches,
/// the Outline and Opacity fields at 0-50 px and 0-100 %, and the three Show Overlay radios. The
/// range alert of the two fields comes back in `alert` for the bar to open.
fn overlay_options(app: &mut PhotocraftApp, ui: &mut egui::Ui, alert: &mut Option<RangeAlert>) {
    Divider::horizontal().show(ui);
    MenuItem::heading(tl!("Overlay Options")).show(ui);
    let o = &mut app.ui.tool_options;
    let colors: Vec<Entry<String>> =
        crate::object_finder::OVERLAY_COLORS.iter().map(|(id, name, _)| Entry::new((*id).to_owned(), (*name).to_owned())).collect();
    let picked = Field::new(tl!("Color"))
        .show(ui, |ui, _| {
            Select::new(tl!("Color"), Bind::given(o.object_overlay_color.clone()), &colors)
                .picture(|id: &String, cx: &ContentPainterCx, rect: egui::Rect| overlay_swatch(id, cx, rect))
                .show(ui)
                .value()
                .cloned()
        })
        .inner
        .flatten();
    if let Some(picked) = picked {
        o.object_overlay_color = picked;
    }
    // Both fields take whole numbers, show a slider over their range, and hand back the alert of a
    // typed value past an end, which the bar's own range-alert rule words.
    let (outline, opacity) = bind_tracked!(app.ui.tool_options => object_overlay_outline, object_overlay_opacity);
    let outline = number(tl!("Outline"), outline, 0.0..=50.0).whole().unit(tl!("px")).popup_slider().show(ui).out_of_range;
    let opacity = number(tl!("Opacity"), opacity, 0.0..=100.0)
        .whole()
        .unit("%")
        .popup_slider()
        .tooltip(tl!("Set selection preview overlay opacity."))
        .show(ui)
        .out_of_range;
    *alert = outline.or(opacity);
    let modes = [
        (tl!("Auto Show Overlay").to_string(), OverlayShow::Auto),
        (tl!("Always Show Overlay").to_string(), OverlayShow::Always),
        (tl!("Never Show Overlay").to_string(), OverlayShow::Never),
    ];
    let o = &mut app.ui.tool_options;
    let picked = RadioGroup::new(tl!("Show Overlay"), Bind::given(o.object_overlay_show))
        .show(ui, |ui, _| {
            for (label, mode) in &modes {
                Radio::new(*mode).label(label.clone()).show(ui);
            }
        })
        .output
        .value()
        .cloned();
    if let Some(picked) = picked {
        o.object_overlay_show = picked;
    }
}

/// The bar's Show all objects toggle (#12860): off by default, square icon. On, every object the
/// finder detects is tinted at once (`object_finder`, #18430). The held Toggle Preview Mode key
/// turns it on while down and off on release (`tool_shortcuts::preview_mode_key`, #18431).
fn show_all_objects(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let o = &mut app.ui.tool_options;
    let out = ToggleButton::new(tl!("Show all objects").to_string(), Bind::given(o.object_show_all_objects))
        .icon(IconId::new("square"))
        .icon_only()
        .tooltip(tl!("Show all objects (hold N to toggle preview mode)"))
        .show(ui);
    if let Some(picked) = out.value().copied() {
        o.object_show_all_objects = picked;
    }
}

/// The Refresh button, the Show all objects toggle and the gear menu after the operation segments
/// (#12857, #12860), the popup ending with the Overlay Options section.
fn finder_buttons(app: &mut PhotocraftApp, ui: &mut egui::Ui) -> Option<RangeAlert> {
    let refresh = IconButton::new(IconId::new("rotate_cw")).label(tl!("Refresh").to_string()).tooltip(tl!("Click to refresh object finder.")).show(ui);
    show_all_objects(app, ui);
    let label = tl!("Set additional options").to_string();
    let button = IconButton::new(IconId::new("settings")).label(label.clone()).tooltip(tl!("Set additional options")).popup(PopupKind::Menu).show(ui);
    let entries = gear_entries(&app.ui.tool_options);
    let mut alert = None;
    // The section is the menu's companion, not one of its rows: a menu closes on the first row that
    // runs, which would drop the popup the moment a field or a radio is touched. The companion is the
    // framework's modeless layer, shown in the menu's end region - below the four rows - and it closes
    // with the menu.
    let mut section = |ui: &mut egui::Ui| overlay_options(app, ui, &mut alert);
    let picked = Menu::new(label).opened_by(&button, Trigger::Press).companion(&mut section).pick(ui, &entries).picked;
    match picked {
        Some(GearOption::Finder) => app.ui.tool_options.object_finder = !app.ui.tool_options.object_finder,
        Some(GearOption::Subtract) => app.ui.tool_options.object_subtract = !app.ui.tool_options.object_subtract,
        Some(GearOption::Auto) => app.ui.tool_options.object_finder_mode = ObjectFinderMode::Auto,
        Some(GearOption::Manual) => app.ui.tool_options.object_finder_mode = ObjectFinderMode::Manual,
        None => {}
    }
    if clicked(&refresh) {
        crate::object_finder::refresh(app);
    }
    alert
}

/// Object Selection's options: the selection operation (#12853), Refresh, the Show all objects
/// toggle and the gear menu with its Overlay Options section, Sample All Layers and Hard Edge.
pub(super) fn object_selection(ui: &mut egui::Ui, app: &mut PhotocraftApp) -> Option<RangeAlert> {
    crate::panels::options_bar::selection::operation_segments(app, ui, true);
    Divider::vertical().show(ui);
    let alert = finder_buttons(app, ui);
    let (sample_all, hard_edge) = bind_tracked!(app.ui.tool_options => sample_all.object_selection, object_hard_edge);
    check(ui, tl!("Sample All Layers"), sample_all, true, None);
    check(ui, tl!("Hard Edge"), hard_edge, true, None);
    Divider::vertical().show(ui);
    select_subject(app, ui, tl!("No subject found — try a rectangle around the object"));
    alert
}
