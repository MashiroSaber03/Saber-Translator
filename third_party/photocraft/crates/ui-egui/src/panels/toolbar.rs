use super::{PhotocraftApp, Tool, json};
use craft::behavior::IconId;
use craft::behavior::overlay::{Align, Side};
use craft::color_ui::ui::{PairWell, SwatchPair, Well};
use craft::ui::buttons::{IconButton, PopupMark};
use craft::ui::contract::overlay::{Anchor, Place};
use craft::ui::contract::{Bind, Entry, Gap, MemoProps, MemoView, PopupKind, Props as _, Show as _, ShowContainer as _, Tracked, clicked};
use craft::ui::layout::RowAlign;
use craft::ui::layout_components::{Row, Stack};
use craft::ui::menu::Menu;
use craft::ui::popover::Popover;
use craft::ui::primitives::IconSpec;
use craft::ui::rails::{FlyoutButton, LastUsed, RailFooter, RailTool, ToolRail, ToolSlot, visible_slots};
use craft::ui::runtime::commands::{CommandRef, CommandState};
use craft::ui::runtime::env::Label;
use craft::ui::shell::ScreenModeButton;
use photocraft_color::ColorMode;
use photocraft_doc::ColorIndicates;
use photocraft_engine::color_cmds::ColorExt;
use photocraft_engine::prefs::ToolbarCustomization;
use std::sync::Arc;

use crate::app::framework::{SourceStates, derived_states};

#[cfg(test)]
#[path = "../toolbar_add_image_slot_tests.rs"]
mod toolbar_add_image_slot_tests;
#[cfg(test)]
#[path = "toolbar_docking_tests.rs"]
mod toolbar_docking_tests;
#[cfg(test)]
#[path = "toolbar_flyout_mark_tests.rs"]
mod toolbar_flyout_mark_tests;
#[cfg(test)]
#[path = "toolbar_quick_mask_icon_tests.rs"]
mod toolbar_quick_mask_icon_tests;
#[cfg(test)]
#[path = "toolbar_rotate_view_reset_tests.rs"]
mod toolbar_rotate_view_reset_tests;
#[cfg(test)]
#[path = "toolbar_tab_reveal_tests.rs"]
mod toolbar_tab_reveal_tests;

#[cfg(test)]
#[path = "toolbar_measure_tests.rs"]
mod toolbar_measure_tests;

// ----------------------------------------------------------------------------- toolbar

/// Tool groups separated by hairlines, Photoshop order.
/// Photoshop toolbar: divider-separated sections of slots; each slot is a flyout group whose button
/// shows the group's last-used tool.
pub(crate) const TOOL_SECTIONS: &[&[&[Tool]]] = &[
    &[&[Tool::Move, Tool::Artboard]],
    &[
        &[Tool::RectMarquee, Tool::EllipseMarquee, Tool::SingleRowMarquee, Tool::SingleColumnMarquee],
        &[Tool::SelectionBrush, Tool::Lasso, Tool::PolygonLasso, Tool::MagneticLasso],
        &[Tool::ObjectSelection, Tool::QuickSelection, Tool::MagicWand],
        &[Tool::Crop, Tool::PerspectiveCrop, Tool::Slice, Tool::SliceSelect],
        &[Tool::Frame],
        &[Tool::Eyedropper, Tool::ColorSampler, Tool::Ruler, Tool::Note, Tool::Count],
    ],
    &[
        &[Tool::SpotHealing, Tool::Remove, Tool::Healing, Tool::Patch, Tool::ContentAwareMove, Tool::RedEye],
        &[Tool::Brush, Tool::Pencil, Tool::ColorReplacement, Tool::MixerBrush],
        &[Tool::CloneStamp, Tool::PatternStamp],
        &[Tool::HistoryBrush, Tool::ArtHistoryBrush],
        &[Tool::Eraser, Tool::BackgroundEraser, Tool::MagicEraser],
        &[Tool::Gradient, Tool::PaintBucket],
        &[Tool::Blur, Tool::Sharpen, Tool::Smudge],
        &[Tool::AdjustmentBrush],
        &[Tool::Dodge, Tool::Burn, Tool::Sponge],
    ],
    &[
        &[Tool::Pen, Tool::FreeformPen, Tool::CurvaturePen, Tool::AddAnchorPoint, Tool::DeleteAnchorPoint, Tool::ConvertPoint],
        &[Tool::Type, Tool::VerticalType, Tool::VerticalTypeMask, Tool::HorizontalTypeMask],
        &[Tool::PathSelection, Tool::DirectSelection],
        &[Tool::Rectangle, Tool::EllipseShape, Tool::Triangle, Tool::Polygon, Tool::Star, Tool::Line, Tool::CustomShape],
    ],
    &[&[Tool::Hand, Tool::RotateView], &[Tool::Zoom]],
];

/// Position of `tool` in [`TOOL_SECTIONS`] read top to bottom, slot by slot. Tools outside the
/// toolbar sort last. A key's first tool follows this order.
pub(crate) fn toolbar_position(tool: Tool) -> usize {
    TOOL_SECTIONS.iter().flat_map(|section| section.iter()).flat_map(|slot| slot.iter()).position(|&t| t == tool).unwrap_or(usize::MAX)
}

/// The toolbar's group layout from Edit › Toolbar (`edit.toolbar`), as tools: the slots' groups
/// in order, then the Extra Tools groups. Names were resolved by the engine
/// (`ToolbarCustomization::layout`), which writes `Tool` debug names.
pub(crate) fn tool_layout(custom: &ToolbarCustomization) -> (Vec<Vec<Tool>>, Vec<Vec<Tool>>) {
    let layout = custom.layout();
    let tools = |groups: Vec<Vec<String>>| -> Vec<Vec<Tool>> {
        groups.iter().map(|g| g.iter().filter_map(|n| Tool::from_name(n)).collect::<Vec<Tool>>()).filter(|g| !g.is_empty()).collect()
    };
    (tools(layout.toolbar), tools(layout.extras))
}

/// Edit › Toolbar's extra tools, as the toolbar's resolved layout has them ([`tool_layout`]), in order. Only the
/// toolbar's Extra Tools slot (the Edit Toolbar button's cell while there are any) and their letters reach them.
pub(crate) fn extra_tools(custom: &ToolbarCustomization) -> Vec<Tool> {
    tool_layout(custom).1.into_iter().flatten().collect()
}

/// Every tool in layout order: the slots' groups, then the extras. Shift+letter steps through a
/// key's tools in this order, across slots.
pub(crate) fn layout_order(custom: &ToolbarCustomization) -> Vec<Tool> {
    let (toolbar, extras) = tool_layout(custom);
    toolbar.into_iter().chain(extras).flatten().collect()
}

/// The default slot (section, index in [`TOOL_SECTIONS`] read slot by slot) that holds `tool`.
fn home_slot(tool: Tool) -> Option<(usize, usize)> {
    let mut index = 0usize;
    for (si, section) in TOOL_SECTIONS.iter().enumerate() {
        for slot in section.iter() {
            if slot.contains(&tool) {
                return Some((si, index));
            }
            index += 1;
        }
    }
    None
}

/// The slots the toolbar draws: one per toolbar group of the stored layout, in order, each
/// listing its group's tools in order. Consecutive groups whose first tools come from the same
/// default section share a section, so the default layout keeps its dividers. Each slot carries
/// the index of its first tool's default slot in `TOOL_SECTIONS` (or one past the defaults when
/// that index is taken), so its flyout stays put when other slots are hidden or moved.
pub(crate) fn layout_sections(custom: &ToolbarCustomization) -> Vec<Vec<(usize, Vec<Tool>)>> {
    let (groups, _) = tool_layout(custom);
    let defaults: usize = TOOL_SECTIONS.iter().map(|section| section.len()).sum();
    let mut used: Vec<usize> = Vec::new();
    let mut sections: Vec<Vec<(usize, Vec<Tool>)>> = Vec::new();
    let mut last_section = None;
    for (i, group) in groups.into_iter().enumerate() {
        let home = group.first().copied().and_then(home_slot);
        let index = match home {
            Some((_, slot)) if !used.contains(&slot) => slot,
            _ => defaults + i,
        };
        used.push(index);
        let section = home.map(|(si, _)| si);
        if sections.is_empty() || section != last_section {
            sections.push(Vec::new());
        }
        last_section = section;
        if let Some(current) = sections.last_mut() {
            current.push((index, group));
        }
    }
    sections
}

/// The tool each slot, the Extra Tools slot included, shows when the current tool is not in it: the most recent tool of
/// `group_tools` (most recent first) that the slot holds.
fn last_used(slots: &[ToolSlot<Tool>], extras: &ToolSlot<Tool>, group_tools: &[Tool]) -> LastUsed<Tool> {
    let mut last = LastUsed::default();
    for slot in slots.iter().chain(std::iter::once(extras)) {
        if let Some(tool) = group_tools.iter().find(|tool| slot.tools.iter().any(|held| held.id == **tool)) {
            last.set(slot.id, *tool);
        }
    }
    last
}

/// The cells of the toolbar's grid: its visible slots and the Edit Toolbar button, the last of them
/// only while the toolbar's Show flags ask for it (#14622). The dock column's width in steps goes
/// up to this many content columns.
pub(crate) fn cells(app: &PhotocraftApp) -> usize {
    visible_slots(&app.toolbar_slots.get(&app.session.prefs), &[]).len() + usize::from(app.session.prefs().toolbar.show_more)
}

/// The toolbar's four Show flags (#14622): its "…" slot, then the footer's colour chips, Quick Mask
/// button and Screen Mode button.
fn shown(app: &PhotocraftApp) -> (bool, bool, bool, bool) {
    let toolbar = &app.session.prefs().toolbar;
    (toolbar.show_more, toolbar.show_colors, toolbar.show_quick_mask, toolbar.show_screen_mode)
}

/// The Edit in Quick Mask Mode command, which the rail's footer shows as a rail button.
pub(crate) const QUICK_MASK: &str = "select.editInQuickMaskMode";

/// The File > Place Embedded command, which the rail footer's "Add or generate images" flyout runs (#16880).
pub(crate) const PLACE_IMAGE: &str = "file.placeEmbedded";

/// The Quick Mask "Don't show again" for [`run_quick_mask`]'s warning.
pub(crate) const QUICK_MASK_NO_PIXELS_PREF: &str = "quickMask.noPixelsSelected";

/// Edit in Quick Mask Mode as the button, Q and the menu run it: leaving with a mask that selects nothing, after
/// entering with a selection, warns "No pixels are selected." with OK and "Don't show again", as the reference
/// application does (#17492). The command channel's `engine.execute` doesn't come here and stays non-modal.
pub(crate) fn run_quick_mask(app: &mut PhotocraftApp, params: serde_json::Value) -> Result<serde_json::Value, String> {
    let reply = app.run(QUICK_MASK, params)?;
    if reply.get("noPixels").and_then(serde_json::Value::as_bool) == Some(true) {
        let _ = crate::dialogs::alerts::alert_once(app, tl!("No pixels are selected."), QUICK_MASK_NO_PIXELS_PREF);
    }
    Ok(reply)
}

/// The Quick Mask glyph and selected state shown for the active document.
#[derive(Clone, Copy, PartialEq, Eq, Hash, MemoProps)]
pub(super) enum QuickMaskState {
    Off,
    MaskedAreas,
    SelectedAreas,
}

impl QuickMaskState {
    pub(super) fn of(app: &PhotocraftApp) -> Self {
        match app.session.active().and_then(|st| st.doc.quick_mask.as_ref()).map(|mask| mask.indicates) {
            None => Self::Off,
            Some(ColorIndicates::MaskedAreas) => Self::MaskedAreas,
            Some(ColorIndicates::SelectedAreas) => Self::SelectedAreas,
        }
    }

    fn icon(self) -> IconSpec<'static> {
        IconSpec::svg(match self {
            Self::Off => IconId::new("quick-mask-off"),
            Self::MaskedAreas => IconId::new("quick-mask-masked-areas"),
            Self::SelectedAreas => IconId::new("quick-mask-selected-areas"),
        })
    }
}

/// The Quick Mask button's accessible description follows the active document's mask.
pub(super) fn source_states(app: &PhotocraftApp, name: &'static str) -> Arc<SourceStates> {
    let state = QuickMaskState::of(app);
    let facts = (state, crate::i18n::current().code());
    derived_states(app, name, &facts, || {
        let hint = match state {
            QuickMaskState::Off => return Vec::new(),
            QuickMaskState::MaskedAreas => tl!("Color marks masked areas"),
            QuickMaskState::SelectedAreas => tl!("Color marks selected areas"),
        };
        vec![(CommandRef::new(QUICK_MASK), CommandState::new().hint(hint.to_string()))]
    })
}

/// A rail button that runs Edit in Quick Mask Mode and shows which areas the active mask marks.
fn quick_mask_button(app: &PhotocraftApp, ui: &mut egui::Ui) {
    let state = QuickMaskState::of(app);
    let tools = [RailTool::new(0_u8, CommandRef::new(QUICK_MASK)).icon(state.icon())];
    let _ = FlyoutButton::new(&tools, &0).id_salt("quick-mask").selected(state != QuickMaskState::Off).show(ui);
}

/// The footer's "Add or generate images" button (#16880): the picture-and-plus icon with the tool flyout's
/// corner mark and that tooltip. A left or a right click opens its flyout to the button's right, holding the
/// single current entry "Add from device", which runs [`PLACE_IMAGE`] exactly as File > Place Embedded... does;
/// Escape or a click outside closes the flyout and changes nothing. The entry is disabled while the File menu's
/// row is. The ticket marks a shortcut not measured, so the button has none.
///
/// `measuring` is the dock's measuring run of the rail. The framework skips sensing there, so the run's button reports
/// no click; keeping the open flag and the entry out of the run makes that a rule of this view and not an accident of
/// the pass, so one frame's click opens the flyout once and runs [`PLACE_IMAGE`] once (#16880).
fn add_image_button(app: &mut PhotocraftApp, ui: &mut egui::Ui, measuring: bool) {
    let tip = tl!("Add or generate images");
    let button = IconButton::new(IconSpec::svg(IconId::new("image-plus")))
        .label(tip.to_owned())
        .tooltip(tip.to_owned())
        .popup(PopupKind::Menu)
        .popup_mark(PopupMark::ToolGroup)
        .show(ui)
        .response;
    if measuring {
        // The measuring pass drew its button; the flyout and its entry stay out of a run that only wants a height.
        return;
    }
    let key = button.id.with("add-image-flyout");
    let mut open = ui.ctx().data(|d| d.get_temp::<bool>(key)).unwrap_or(false);
    // The button only senses the primary button; the right click reads the frame's pointer.
    let right = button.contains_pointer() && ui.input(|i| i.pointer.secondary_clicked());
    if clicked(&button) || right {
        open = !open;
    }
    let mut ran = false;
    if open {
        let entry = [Entry::new(0_u8, tl!("Add from device")).checked(true).enabled(crate::menus::is_enabled(app, PLACE_IMAGE))];
        let shown = Popover::new(tip.to_owned(), Bind::bound(&mut open))
            .opened_by(&button)
            .overlay(|overlay| overlay.place(Place::anchored(Anchor::Response, FLYOUTS_OPEN, Align::Start)))
            .show(ui, |ui, _| Menu::inline(tip.to_owned()).pick(ui, &entry).picked);
        if shown.inner.flatten().is_some() {
            (ran, open) = (true, false);
        }
    }
    ui.ctx().data_mut(|d| d.insert_temp(key, open));
    if ran {
        let ctx = ui.ctx().clone();
        if let Err(e) = crate::menus::invoke(app, &ctx, PLACE_IMAGE, json!({})) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
    }
}

/// The side of the toolbar its tool flyouts and "…" flyout open on: the end (the right in a
/// left-to-right layout) wherever the toolbar is docked or floats, as in the reference application, which opens them
/// to the right even when the toolbar sits on the right between the dock's columns. The overlay flips them to the
/// other side only when they would leave the window.
const FLYOUTS_OPEN: Side = Side::End;

/// The rail over `slots`, with the Extra Tools slot over `extras` in the Edit Toolbar button's cell while it holds tools
/// (#14620), its flyouts opening on `opens`, and the "…" slot when `show_more` asks for it.
fn rail<'a>(
    slots: &'a Tracked<Vec<ToolSlot<Tool>>>,
    extras: &'a Tracked<ToolSlot<Tool>>,
    current: &'a Tool,
    remembered: &'a Tracked<LastUsed<Tool>>,
    opens: Side,
    show_more: bool,
) -> ToolRail<'a, Tool> {
    let rail = ToolRail::new(Label::Empty, slots, current, remembered).extras(extras).opens(opens);
    // Without the "…" slot the rail lays out its tool slots alone (#14622), the Extra Tools with it.
    let rail = if show_more { rail.edit_toolbar(tl!("Edit Toolbar…").to_string()) } else { rail };
    // The "…" button is drawn selected while its pseudo-tool is current (#17833).
    if *current == Tool::EditToolbar { rail.edit_toolbar_current() } else { rail }
}

/// The footer's view: the app it reads, which its version stands for, the rail's columns, which lay its buttons
/// out side by side or stacked, and whether this is the dock's measuring run, which draws the footer inert.
#[derive(MemoProps)]
struct FooterProps<'a> {
    version: u64,
    columns: usize,
    measuring: bool,
    #[memo_props(covered_by = "version", reason = "the footer's version holds everything the footer shows of the app")]
    app: &'a mut PhotocraftApp,
}

/// The rail's footer, a memoized view: it replays while [`region_versions::toolbar_footer`](super::region_versions::toolbar_footer)
/// holds and no input reaches it. The rail replays its tool buttons but calls its footer every pass, and running the
/// chips and the buttons was more than half of the toolbar's time in a frame whose pointer only moved over the
/// canvas (#15493).
fn footer(app: &mut PhotocraftApp, ui: &mut egui::Ui, rail: RailFooter, measuring: bool) {
    let version = super::region_versions::toolbar_footer(app);
    let props = FooterProps { version, columns: rail.columns, measuring, app };
    let _ = MemoView::new("photocraft.toolbar_footer", props, |props: &mut FooterProps<'_>, ui: &mut egui::Ui| {
        footer_now(props.app, ui, props.columns, props.measuring)
    })
    .show(ui);
}

/// The footer's content: the colour chips, then the Quick Mask and Screen Mode buttons, each drawn only while its Show
/// flag is on (#14622), and the Add or generate images button (#16880). The flags live in the preferences, whose
/// revision the footer's version holds.
fn footer_now(app: &mut PhotocraftApp, ui: &mut egui::Ui, columns: usize, measuring: bool) {
    let (_, show_colors, show_quick_mask, show_screen_mode) = shown(app);
    if show_colors {
        color_chips(app, ui);
    }
    let modes = |ui: &mut egui::Ui, app: &mut PhotocraftApp| {
        if show_quick_mask {
            quick_mask_button(app, ui);
        }
        if show_screen_mode {
            ScreenModeButton::new(app.ui.view.screen_mode).show(ui);
        }
    };
    // The buttons sit centred in the rail's columns, side by side in two columns. A two-column rail is two cells wide,
    // so the mode buttons take one row and Add or generate images the next: all three in one row would hang past the
    // panel's right edge (#16880).
    let row = || Row::new().fill_width().align(RowAlign::Center).gap(Gap::Tight);
    if columns > 1 {
        if show_quick_mask || show_screen_mode {
            row().show(ui, |ui, _| modes(ui, app));
        }
        row().show(ui, |ui, _| add_image_button(app, ui, measuring));
    } else {
        row().show(ui, |ui, _| {
            Stack::new().gap(Gap::Tight).show(ui, |ui, _| {
                modes(ui, app);
                add_image_button(app, ui, measuring);
            });
        });
    }
}

/// What the rail's measured height depends on: the width and room it is laid out in, the slots (the same `Arc` while
/// the preferences are the same), where its flyouts open, and the scale, direction and resolved
/// tokens (theme, density, text size) it is drawn with. The current and remembered tools change which icon a button
/// shows, not its size, and the footer's buttons keep their sizes whatever they show.
#[derive(Clone)]
struct MeasureKey {
    width: u32,
    room: [u32; 2],
    slots: super::tool_commands::RailSlots,
    opens: Side,
    pixels_per_point: u32,
    rtl: bool,
    tokens: std::sync::Arc<craft::ui::style::UiTokens>,
}

impl PartialEq for MeasureKey {
    fn eq(&self, other: &Self) -> bool {
        (self.width, self.room, self.opens, self.pixels_per_point, self.rtl) == (other.width, other.room, other.opens, other.pixels_per_point, other.rtl)
            && std::sync::Arc::ptr_eq(&self.slots, &other.slots)
            && std::sync::Arc::ptr_eq(&self.tokens, &other.tokens)
    }
}

/// The height of the toolbar's rail laid out `width` wide: as many tool columns as `width` holds, with the footer.
///
/// The dock asks for it on every frame before it shows the rail, and a measuring run of the rail (every tool button
/// and the footer, each resolving its command) was the largest part of the UI pass (#15493). The last height is kept
/// with what it depends on ([`MeasureKey`]) and measured again only when one of them changes.
pub(crate) fn measure(app: &mut PhotocraftApp, ui: &egui::Ui, width: f32) -> f32 {
    thread_local! {
        static LAST: std::cell::RefCell<Option<(MeasureKey, f32)>> = const { std::cell::RefCell::new(None) };
    }
    let slots = app.toolbar_slots.get(&app.session.prefs);
    let opens = FLYOUTS_OPEN;
    let env = craft::ui::runtime::env::Env::of(ui);
    let room = ui.available_size();
    let key = MeasureKey {
        width: width.to_bits(),
        room: [room.x.to_bits(), room.y.to_bits()],
        slots: std::sync::Arc::clone(&slots),
        opens,
        pixels_per_point: ui.ctx().pixels_per_point().to_bits(),
        rtl: env.direction.is_rtl(),
        tokens: std::sync::Arc::clone(&env.tokens),
    };
    if let Some(height) = LAST.with(|last| last.borrow().as_ref().filter(|(kept, _)| *kept == key).map(|(_, height)| *height)) {
        return height;
    }
    let height = measure_now(app, ui, width);
    LAST.with(|last| *last.borrow_mut() = Some((key, height)));
    height
}

/// [`measure`] without the kept height: a measuring run of the rail.
fn measure_now(app: &mut PhotocraftApp, ui: &egui::Ui, width: f32) -> f32 {
    let slots = app.toolbar_slots.get(&app.session.prefs);
    let extras = app.toolbar_slots.extras(&app.session.prefs);
    let remembered = app.toolbar_slots.remembered(last_used(&slots, &extras, &app.ui.group_tools));
    let current = app.ui.tool;
    let opens = FLYOUTS_OPEN;
    let (show_more, ..) = shown(app);
    rail(&slots, &extras, &current, &remembered, opens, show_more).measure_rail(ui, width, |ui, at| footer(app, ui, at, true)).y
}

/// The tool palette: a `ToolRail` over the slots, with the colour chips and then the Quick Mask, Screen Mode and
/// Add or generate images buttons in its footer. The Toolbar panel's group view shows it in the group's full rect; the
/// rail takes as many tool columns as the rect's width holds.
///
/// A frame can run this twice. Every outcome comes from the pass's own widgets (a click, a drop), and the slots and
/// remembered tools are read again at the start of each pass, so a second pass applies only its own input.
pub fn toolbar(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let ctx = ui.ctx().clone();
    let slots = app.toolbar_slots.get(&app.session.prefs);
    let extras = app.toolbar_slots.extras(&app.session.prefs);
    let remembered = app.toolbar_slots.remembered(last_used(&slots, &extras, &app.ui.group_tools));
    let current = app.ui.tool;
    let opens = FLYOUTS_OPEN;
    let (show_more, ..) = shown(app);
    let out = rail(&slots, &extras, &current, &remembered, opens, show_more).show_rail(ui, |ui, at| footer(app, ui, at, false));

    if let Some(tool) = out.select {
        crate::tool_memory::select(app, tool);
    }
    // A double click on Hand fits the image on screen, Rotate View resets its angle, and Zoom shows it at 100%; with no document open there
    // is nothing to do. The framework reports no double click after a modified click.
    match out.double_clicked {
        Some(Tool::Hand) => {
            let _ = crate::menus::invoke(app, &ctx, "view.fitOnScreen", json!({}));
        }
        Some(Tool::Zoom) => {
            let _ = crate::menus::invoke(app, &ctx, "view.actualPixels", json!({}));
        }
        Some(Tool::RotateView) => {
            let _ = crate::menus::invoke(app, &ctx, "view.resetView", json!({}));
        }
        _ => {}
    }
    if let Some(next) = &out.last_used {
        for slot in slots.iter().chain(std::iter::once(&**extras)) {
            if let Some(tool) = next.get(slot.id)
                && remembered.get(slot.id) != Some(tool)
            {
                app.ui.remember_group_tool(*tool);
            }
        }
    }
    // A click on the Edit Toolbar cell while Extra Tools is empty (not the release ending a hold, which opens its flyout,
    // #17831) makes its pseudo-tool current and opens nothing, as in the reference application (#17833). The Edit
    // Toolbar row of its flyout or of the Extra Tools slot's flyout opens Customize Toolbar, as Edit › Toolbar… does
    // (#14616).
    if out.edit_toolbar_clicked {
        crate::tool_memory::select(app, Tool::EditToolbar);
    }
    if out.edit_toolbar_row {
        crate::prefs_ui::open_customize_toolbar(app);
    }
}

/// Photoshop's foreground / background colour chips: `SwatchPair` in host-picker mode, the
/// foreground in front, Default Colors (D) and Switch Colors (X) over them, centred in the tool
/// column.
fn chip_pair<'a>(app: &PhotocraftApp, active: &'a mut Well) -> SwatchPair<'a> {
    let [fg, bg] = chip_colors(app);
    let wells = [
        PairWell::new(tl!("Set foreground color"), crate::panels::color::srgba(fg)),
        PairWell::new(tl!("Set background color"), crate::panels::color::srgba(bg)),
    ];
    SwatchPair::new(tl!("Colors"), wells, Bind::bound(active))
        .popover(false)
        .click_activates(false)
        .default_button(tl!("Default Foreground and Background Colors (D)"))
        .swap_button(tl!("Switch Foreground and Background Colors (X)"))
}

/// The foreground and background as the chips draw them. In a Bitmap document each is drawn as
/// its grey equivalent in the Gray working space (red 255,0,0 as 130,130,130), as in Photoshop;
/// the stored colours keep their RGB values. Other modes draw the colours as they are (#17605).
/// In Quick Mask, or with a layer mask or an ordinary alpha channel targeted, every mode draws them in grey (#17490).
/// With one colour channel of an RGB document targeted they are greys too (#17567).
pub(crate) fn chip_colors(app: &PhotocraftApp) -> [[f32; 4]; 2] {
    let tools = &app.session.tools;
    let colors = [tools.foreground, tools.background];
    // The chips show the tone of the current swatches on a mask or an ordinary alpha channel, and in Quick Mask (#17490).
    if tools.quick_mask_on || app.layer_mask_targeted() || crate::panels::color::alpha_target(app) {
        return colors.map(|c| {
            let g = photocraft_color::convert::rgb_to_gray([c[0], c[1], c[2]]).clamp(0.0, 1.0);
            [g, g, g, c[3]]
        });
    }
    // Exactly one colour channel of an RGB document targeted: the chips draw the grey level that painting the colour
    // there writes, as the Gray working space shows it (#17567). Two channels and other modes were not measured and
    // keep the stored colours.
    let one_channel = app
        .session
        .active()
        .is_some_and(|st| st.doc.mode == ColorMode::Rgb && photocraft_engine::color_channels::selected(&app.session).is_some_and(|c| c.len() == 1));
    if one_channel {
        return colors.map(|c| channel_grey(&app.session, c).unwrap_or(c));
    }
    if app.session.active().is_none_or(|st| st.doc.mode != ColorMode::Bitmap) {
        return colors;
    }
    colors.map(|c| grey_equivalent(&app.session, c).unwrap_or(c))
}

/// What a one-channel target shows for a tool colour (#17567): the flat 8-bit grey level a brush writes into a
/// colour channel (`0.30 R + 0.59 G + 0.11 B`, as `mask_rgb_gray` in the paint engine: 0,0,255 writes 28),
/// read in the Gray working space and drawn in sRGB (0,0,255 shows 40, 255,255,0 shows 233, 220,30,30 shows 110).
/// `None` when a conversion fails.
fn channel_grey(session: &photocraft_engine::Session, c: [f32; 4]) -> Option<[f32; 4]> {
    let level = ((0.30 * f64::from(c[0]) + 0.59 * f64::from(c[1]) + 0.11 * f64::from(c[2])) * 255.0).round_ties_even();
    let gray = session.color().working(ColorMode::Grayscale);
    let srgb = std::sync::Arc::new(craft::cms::Builtin::Srgb.profile().clone());
    let opts = craft::cms::TransformOptions { intent: craft::cms::Intent::RelativeColorimetric, bpc: true, ..Default::default() };
    let mut out = [0.0f32; 16];
    craft::cms::cached(&gray, &srgb, opts).ok()?.eval(&[(level / 255.0).clamp(0.0, 1.0) as f32], &mut out).ok()?;
    let [r, g, b] = [out[0], out[1], out[2]];
    [r, g, b].iter().all(|v| v.is_finite()).then(|| [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), c[3]])
}

/// A tool colour (stored as sRGB, whatever the RGB working space) through the Gray working space
/// and back to the sRGB the chips draw in; `None` when a conversion fails.
fn grey_equivalent(session: &photocraft_engine::Session, c: [f32; 4]) -> Option<[f32; 4]> {
    let color = session.color();
    let gray = color.working(ColorMode::Grayscale);
    let srgb = std::sync::Arc::new(craft::cms::Builtin::Srgb.profile().clone());
    let opts = craft::cms::TransformOptions { intent: craft::cms::Intent::RelativeColorimetric, bpc: true, ..Default::default() };
    let mut g = [0.0f32; 16];
    craft::cms::cached(&srgb, &gray, opts).ok()?.eval(&[c[0], c[1], c[2]], &mut g).ok()?;
    let mut out = [0.0f32; 16];
    craft::cms::cached(&gray, &srgb, opts).ok()?.eval(&[g[0]], &mut out).ok()?;
    let [r, gr, b] = [out[0], out[1], out[2]];
    [r, gr, b].iter().all(|v| v.is_finite()).then(|| [r.clamp(0.0, 1.0), gr.clamp(0.0, 1.0), b.clamp(0.0, 1.0), c[3]])
}

/// The colour chips: a click on a chip opens the Color Picker for that colour (Photoshop).
pub(super) fn color_chips(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let mut active = Well::Primary;
    let Some(out) = Row::new().fill_width().align(RowAlign::Center).show(ui, |ui, _| chip_pair(app, &mut active).show(ui)).inner else { return };
    match out.clicked {
        Some(Well::Secondary) => {
            crate::color_picker_ui::open(app, "background");
        }
        Some(_) => {
            crate::color_picker_ui::open(app, "foreground");
        }
        None => {}
    }
    if out.swap {
        chip_command(app, "tools.swapColors");
    }
    if out.defaults {
        chip_command(app, "tools.defaultColors");
    }
}

/// Run Switch Colors or Default Colors from the chips. As in Photoshop, characters highlighted
/// in the type layer being edited take the new foreground colour, like picking one (#5690).
fn chip_command(app: &mut PhotocraftApp, id: &str) {
    if app.run(id, json!({})).is_ok() {
        crate::type_tool::foreground_changed(app);
    }
}

#[cfg(test)]
#[path = "../toolbar_bitmap_swatch_tests.rs"]
mod toolbar_bitmap_swatch_tests;

#[cfg(test)]
#[path = "../toolbar_swatch_grey_channel_tests.rs"]
mod toolbar_swatch_grey_channel_tests;

#[cfg(test)]
#[path = "../screen_mode_button_shift_click_tests.rs"]
mod screen_mode_button_shift_click_tests;
