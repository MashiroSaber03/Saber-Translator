use std::sync::LazyLock;

use craft::layers::ui::tree::{LayerInfo, LayerProperties, LayerSelection, LayerTree, SubRowGroup, SubRows};
use craft::ui::contract::{Entry, PlainData, Tracked};
use craft::ui::runtime::env::with_env;

use super::{BlendMode, LayerId, PhotocraftApp};

// ----------------------------------------------------------------------------- layers

/// The Layers panel's blend modes: Photoshop's, plus the layer's own Paint.NET mode when it has one
/// (an imported `.pdn`), so the menu matches Photoshop's for every other layer.
pub(crate) fn blend_options(groups: bool, current: BlendMode) -> Vec<(BlendMode, &'static str)> {
    let own = Some(current).filter(|m| !m.has_psd_equivalent());
    std::iter::once(BlendMode::PassThrough).filter(|_| groups).chain(BlendMode::LAYER_MODES).chain(own).map(|m| (m, m.label())).collect()
}

pub(super) fn layers(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    use craft::layers::ui::panel::LayersPanel;
    use craft::layers::ui::thumbs::LayerThumb;
    use craft::ui::contract::Bind;
    use craft::ui::primitives::textures::{ThumbnailOptions, Thumbnails};

    use super::layers_tree::{self, PhotoThumbs};

    // A Move-way pick of a layer opens its groups only when the Move option says so (#11381).
    let reveal = app.pending_reveal;
    let ctx = ui.ctx().clone();
    // A press here commits a pending crop before the rows are built, so it acts on the cropped document (#17660).
    let holds_menu = crate::crop_ui::commit_on_panel_press(app, ui);
    // Thumbnail Contents is the clip preference alone, so the panel reads it each pass.
    app.ui.layers_settings.options.thumbnail_contents = crate::layers_panel_ui::thumbnail_contents(app);
    let Some(st) = app.session.active_tracked() else {
        layers_tree::no_model(app);
        static TREE: LazyLock<Tracked<EmptyLayers>> = LazyLock::new(|| Tracked::new(EmptyLayers));
        with_env(
            ui,
            |set| {
                set.enabled = Some(false);
                set.id_salt = Some(egui::Id::unique("layers-without-document"));
            },
            |ui| {
                let _ =
                    LayersPanel::new(&TREE).settings(&app.ui.layers_settings).filter(Bind::given(app.ui.layer_filter.clone())).footer(disabled_footer).show(ui);
            },
        );
        return;
    };
    // A pending crop lists its own rows in place of the layers (#17661).
    if let Some(rows) = crate::layer_row_ui::CropRows::of(app) {
        crop_rows(app, ui, st, rows);
        return;
    }
    // While the drag shows another document, its rows take no drop.
    let foreign = crate::layer_transfer::source(app, &ctx).is_some_and(|source| source != st.doc.id);
    let settings = &app.ui.layers_settings;
    // The tree borrows the app for the pass, so the filter is bound through a copy and stored back after it.
    let mut filter = app.ui.layer_filter.clone();
    let before = filter.clone();
    let picked = crate::smart_ui::selected(&app.smart_filter_picks, &st.doc, st.active_layer);
    let model = layers_tree::model(app, st, &filter, foreign, picked);
    let Some(tree) = &*model else { return };
    let thumbs = Thumbnails::<LayerThumb<LayerId>>::in_context(&ctx, "photocraft-layer-thumbs", ThumbnailOptions::new());
    let source = PhotoThumbs::new(app, &st.doc);
    let mut panel = LayersPanel::new(tree).settings(settings).thumbnails(&thumbs, &source).filter(Bind::bound(&mut filter)).document(st.doc.id);
    if !holds_menu {
        panel = panel.row_menu(|target| layers_tree::row_menu_rows(app, tree, target));
    }
    if let Some((id, groups)) = reveal {
        panel = panel.reveal(id, groups);
    }
    if let Some(key) = crate::shortcuts::chord(app, "layer.hideLayers") {
        panel = panel.visibility_key(key);
    }
    if app.find_layers_focus {
        panel = panel.focus_filter_name();
    }
    if let Some(id) = app.layers_rename {
        panel = panel.start_rename(id);
    }
    let out = panel.show(ui);
    // A press in the panel marks the key focus it gives the rows as a click's; the mark lasts while the rows keep the
    // focus, and goes once they lose it with the pointer at rest (Tab elsewhere, a click on another panel).
    let panel = ui.max_rect();
    let (pressed_here, pointer_busy) = ctx.input(|i| {
        let here = i.pointer.any_pressed() && i.pointer.press_origin().is_some_and(|at| panel.contains(at));
        (here, i.pointer.any_down() || i.pointer.any_released())
    });
    // A measuring run or a replay reports no focus: only the real run's says where the keys go.
    if out.requests_taken {
        app.layers_rows_clicked = pressed_here || (app.layers_rows_clicked && (out.focused || pointer_busy));
        app.layers_rows_focus = if out.focused { ctx.memory(|m| m.focused()) } else { None };
        let held = &mut app.layers_held_arrows;
        held.panel = Some(panel);
        // The press is taken once a pass after it runs with the pointer at rest and no row event left to apply.
        held.settled |= !held.events.is_empty() && !pointer_busy && out.events.is_empty();
    }
    if out.requests_taken {
        crate::layer_reveal::take(app);
        app.find_layers_focus = false;
        app.layers_rename = None;
    }
    if filter != before {
        app.ui.layer_filter = filter;
    }
    if out.hovered.is_some() {
        app.hover_layer = out.hovered;
    }
    // Preview on Canvas When Reordering Layers: the move the release would make.
    match out.drop_preview.as_ref().filter(|_| app.ui.layers_settings.options.preview_on_canvas_when_reordering) {
        Some(mv) => crate::layers_panel_ui::preview_reorder(app, &super::layers_events::move_params(mv)),
        None => app.reorder_preview = None,
    }
    super::layers_events::apply_layers_events(app, &ctx, out.events);
}

/// Arrow keys held after a press on the Layers panel, until a pass of the panel has taken the press.
#[derive(Default)]
pub(crate) struct HeldArrows {
    events: Vec<egui::Event>,
    frames: u8,
    settled: bool,
    /// The panel's area in its last pass: only a press there holds the arrows.
    panel: Option<egui::Rect>,
}

/// Frames held arrows wait at most, for a panel that draws no pass after the press.
const HOLD_FRAMES: u8 = 8;

fn is_arrow(event: &egui::Event) -> bool {
    matches!(event, egui::Event::Key { key: egui::Key::ArrowLeft | egui::Key::ArrowRight | egui::Key::ArrowUp | egui::Key::ArrowDown, .. })
}

/// The arrow keys of rows a click focused go to the tool, as they do with the canvas focused: the Move tool nudges the
/// selected layers, a selection tool moves the outline (`move_mods::arrow_key`). A click on a row does not take the
/// arrows from the canvas in the reference application. A key the tool does not use stays for the rows, and rows
/// reached with Tab keep their arrows. Runs on the frame's raw input, before the rows' key focus takes the keys.
///
/// The rows must still hold the focus the panel's last drawn pass saw, so another control that took the focus keeps
/// its keys. An open Free Transform or symmetry box leaves the rows their arrows: the box's own keys belong to the
/// canvas, and a nudge would move the layer outside the box. Arrows after a press on the panel in the same batch wait,
/// in order, until the panel has taken the press: it may select another row, whose layers they then move. While the
/// rows take the arrows, so do arrows after a press anywhere else (a canvas click may select other layers first).
pub(crate) fn arrows_to_tool(app: &mut PhotocraftApp, ctx: &egui::Context, raw: &mut egui::RawInput) {
    let rows_focus = app.layers_rows_focus;
    let focused = rows_focus.is_some() && ctx.memory(|m| m.focused()) == rows_focus;
    let canvas_box = app.ui.transform.is_some() || app.ui.symmetry_transform.is_some();
    let routed = app.layers_rows_clicked && focused && !canvas_box && !ctx.text_edit_focused();
    let held = &mut app.layers_held_arrows;
    if !held.events.is_empty() {
        held.frames += 1;
        if held.settled || held.frames > HOLD_FRAMES {
            let events = std::mem::take(&mut held.events);
            (held.frames, held.settled) = (0, false);
            raw.events.splice(0..0, events);
        } else {
            // Later arrows queue behind the held ones.
            let (arrows, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut raw.events).into_iter().partition(is_arrow);
            raw.events = rest;
            held.events.extend(arrows);
            ctx.request_repaint();
            return;
        }
    }
    let holds = |e: &egui::Event| matches!(e, egui::Event::PointerButton { pressed: true, pos, .. } if routed || held.panel.is_some_and(|r| r.contains(*pos)));
    if let Some(press) = raw.events.iter().position(holds) {
        let (arrows, rest): (Vec<_>, Vec<_>) = raw.events.split_off(press + 1).into_iter().partition(is_arrow);
        raw.events.extend(rest);
        if !arrows.is_empty() {
            held.events = arrows;
            ctx.request_repaint();
        }
    }
    if !routed {
        return;
    }
    let platform = craft::keymap::Platform::current();
    let time = raw.time.unwrap_or_else(|| ctx.input(|i| i.time));
    let outline_open = app.canvas_tools.selection.outline_open();
    raw.events.retain(|event| {
        let egui::Event::Key { key, pressed: true, modifiers, .. } = event else { return true };
        let direction = match key {
            egui::Key::ArrowLeft => egui::vec2(-1.0, 0.0),
            egui::Key::ArrowRight => egui::vec2(1.0, 0.0),
            egui::Key::ArrowUp => egui::vec2(0.0, -1.0),
            egui::Key::ArrowDown => egui::vec2(0.0, 1.0),
            _ => return true,
        };
        let mods = craft::keymap::Mods::from_egui(modifiers, platform);
        !crate::move_mods::arrow_key(app, direction, mods, time, outline_open)
    });
}

/// A Layers panel with no document, selection or rows.
#[derive(PlainData)]
struct EmptyLayers;

#[derive(Clone, Debug, Eq, Hash, PartialEq, PlainData)]
enum EmptyLayerId {}

impl LayerTree for EmptyLayers {
    type Id = EmptyLayerId;

    fn children(&self, _parent: Option<&Self::Id>) -> Vec<Self::Id> {
        Vec::new()
    }

    fn parent(&self, id: &Self::Id) -> Option<Self::Id> {
        match *id {}
    }

    fn is_open(&self, id: &Self::Id) -> bool {
        match *id {}
    }

    fn effects_open(&self, id: &Self::Id) -> bool {
        match *id {}
    }

    fn info(&self, id: &Self::Id) -> LayerInfo {
        match *id {}
    }

    fn selection(&self) -> LayerSelection<Self::Id> {
        LayerSelection::default()
    }

    fn sub_rows(&self, id: &Self::Id, _group: SubRowGroup) -> Option<SubRows> {
        match *id {}
    }

    fn properties(&self) -> Option<LayerProperties> {
        None
    }

    fn blend_modes(&self, _group: bool, current: &str) -> Vec<Entry<String>> {
        let mode = BlendMode::from_key(current).unwrap_or(BlendMode::Normal);
        vec![Entry::new(mode.key().to_string(), tl!(mode.label()).to_string())]
    }
}

/// The Layers panel during a pending crop in default mode: the Crop Preview row (and the Background row) in place of
/// the layers, the Kind filter, the locks, Fill and the footer greyed. The rows only show: what the user does in the
/// panel changes nothing until the crop is committed or cancelled.
fn crop_rows(app: &PhotocraftApp, ui: &mut egui::Ui, st: &craft::ui::contract::Tracked<photocraft_engine::DocState>, rows: crate::layer_row_ui::CropRows) {
    use craft::layers::ui::panel::LayersPanel;
    use craft::layers::ui::thumbs::LayerThumb;
    use craft::ui::contract::Bind;
    use craft::ui::primitives::textures::{ThumbnailOptions, Thumbnails};

    let ctx = ui.ctx().clone();
    let settings = &app.ui.layers_settings;
    // The panel draws its own filter bar greyed, in the place it has over the layers, so a press that commits the crop
    // lands on the row now in its place (#21144).
    let keys = rows.keys;
    let tree = Tracked::new(rows);
    let thumbs = Thumbnails::<LayerThumb<photocraft_doc::LayerId>>::in_context(&ctx, "photocraft-layer-thumbs", ThumbnailOptions::new());
    let source = crate::layer_row_ui::CropThumbs::new(&st.doc, keys, st.revision(), app.session.tools.background);
    let _ = LayersPanel::new(&tree)
        .settings(settings)
        .thumbnails(&thumbs, &source)
        .filter(Bind::given(app.ui.layer_filter.clone()))
        .filter_enabled(false)
        .footer(disabled_footer)
        .document(st.doc.id)
        .show(ui);
}

/// The panel's disabled footer has no menu openers or layer drop targets.
fn disabled_footer(ui: &mut egui::Ui) {
    use craft::behavior::IconId;
    use craft::layers::ui::panel::LayersPanelWords;
    use craft::ui::primitives::IconSpec;
    use craft::ui::runtime::env::Env;
    use craft::ui::sections::{FooterAction, FooterBar};

    let words = Env::of(ui).words::<LayersPanelWords>();
    let icon = |name: &'static str| IconSpec::svg(IconId::new(name));
    let actions = [
        FooterAction::new(icon("trash"), tl!("Delete layer").to_string()),
        FooterAction::new(icon("new_layer"), words.new_layer.clone()),
        FooterAction::new(icon("new_folder"), words.new_group.clone()),
        FooterAction::new(icon("adjustment_layer"), words.add_adjustment.clone()),
        FooterAction::new(icon("layer_mask"), words.add_mask.clone()),
        FooterAction::new(icon("fx"), words.add_style.clone()),
        FooterAction::new(icon("link_layers"), words.link_layers.clone()),
    ];
    let _ = FooterBar::actions(actions.map(|action| action.enabled(false))).show_footer(ui);
}

#[cfg(test)]
#[path = "layers_no_document_tests.rs"]
mod no_document_tests;

#[cfg(test)]
#[path = "layers_chain_icon_tests.rs"]
mod chain_icon_tests;
