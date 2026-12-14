//! The Brush, Pencil, Eraser and Mixer Brush members of the options bar: the host's preset picker
//! and settings toggle, the framework's `PaintBar`, and the symmetry menu.

use craft::behavior::DocKey;
use craft::draw::ui::symmetry::SymmetryCommand;
use craft::draw::ui::{EraserMode, MixerLoad, MixerValues, PaintBar, PaintTool, PaintValues, Smoothing};
use craft::theme::Srgba;
use craft::ui::choice::SwatchImage;
use craft::ui::contract::{Entry, MemoProps, MemoView, Outbox};
use craft::ui::dialog::{Alert, HostedAlert};
use craft::ui::patterns::blend_keys::{BlendKeyEntry, blend_entries};
use craft::ui::runtime::env::{Env, Label};
use craft::ui::runtime::focus::{self, FocusTarget};
use craft::ui::text::RangeAlert;
use photocraft_doc::BlendMode;
use photocraft_paint::BrushSettings;
use serde_json::json;

use crate::PhotocraftApp;
use crate::brush_mode_menu;
use crate::state::Tool;

/// The blend key of the Brush's and Pencil's Mode list: a blend mode, or one of the two
/// painting-only modes the brush stores apart from its blend mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, MemoProps)]
pub(crate) enum PaintMode {
    /// A blend mode.
    Blend(#[memo_props(hash = "a field-less enum: its derived Hash is its variant")] BlendMode),
    /// Paint behind the layer's pixels.
    Behind,
    /// Paint transparency.
    Clear,
    /// The Healing Brush's Replace (#12101): copy the source without healing. A tool option, not a
    /// brush value; only the Healing Brush's Mode list offers it.
    HealingReplace,
}

impl PaintMode {
    /// The English text of the mode's entry.
    fn text(self) -> &'static str {
        match self {
            PaintMode::Blend(m) => m.label(),
            PaintMode::Behind => "Behind",
            PaintMode::Clear => "Clear",
            PaintMode::HealingReplace => "Replace",
        }
    }
}

/// The Brush's Opacity field, which Enter on the canvas puts the keyboard in (#17611).
const BRUSH_OPACITY: DocKey = DocKey::new("photocraft.brush-opacity");

/// Where the bar keeps the egui widget of the Brush's Opacity text once the Brush's Enter has put the
/// keyboard there (#17611).
fn brush_opacity_widget() -> egui::Id {
    egui::Id::unique("photocraft.brush-opacity-widget")
}

/// Whether Enter without a modifier went down in this pass, whether or not a field took it.
fn plain_enter_pressed(ui: &egui::Ui) -> bool {
    let enter = |event: &egui::Event| matches!(event, egui::Event::Key { key: egui::Key::Enter, pressed: true, modifiers, .. } if modifiers.is_none());
    ui.input(|input| input.events.iter().any(enter) || input.raw.events.iter().any(enter))
}

/// The framework's tool for `tool`; `None` for a tool without a paint bar.
fn paint_tool(tool: Tool) -> Option<PaintTool> {
    Some(match tool {
        Tool::Brush => PaintTool::Brush,
        Tool::Pencil => PaintTool::Pencil,
        Tool::Eraser => PaintTool::Eraser,
        Tool::MixerBrush => PaintTool::MixerBrush,
        _ => return None,
    })
}

/// The Eraser's mode as the tool options store it ("brush", "pencil" or "block").
fn eraser_mode_of(name: &str) -> EraserMode {
    match name {
        "pencil" => EraserMode::Pencil,
        "block" => EraserMode::Block,
        _ => EraserMode::Brush,
    }
}

/// The stored name of an Eraser mode; the inverse of [`eraser_mode_of`].
fn eraser_mode_name(mode: EraserMode) -> &'static str {
    match mode {
        EraserMode::Pencil => "pencil",
        EraserMode::Block => "block",
        _ => "brush",
    }
}

/// The Mode list of the Brush and Pencil: the blend modes with Behind and Clear after Dissolve. The `disabled`
/// modes, what the active layer, document and target can't paint with ([`disabled_modes`]), are greyed, and `threshold` names Normal Threshold
/// (#11815, [`brush_mode_menu::PaintModes`]).
fn mode_entries(disabled: &[PaintMode], threshold: bool) -> Vec<Entry<PaintMode>> {
    static CACHE: crate::i18n::LangCache<(Vec<PaintMode>, bool), Vec<Entry<PaintMode>>> = crate::i18n::LangCache::new();
    CACHE.get_or_build((disabled.to_vec(), threshold), || {
        let keys: Vec<BlendKeyEntry<PaintMode>> = brush_mode_menu::choices()
            .into_iter()
            .map(|((mode, behind), _)| match (mode, behind) {
                (Some(m), _) => crate::panels::blend_entry(PaintMode::Blend(m), m),
                (None, true) => BlendKeyEntry::behind(PaintMode::Behind),
                (None, false) => BlendKeyEntry::clear(PaintMode::Clear),
            })
            .collect();
        blend_entries(&keys, |entry| match entry.key {
            PaintMode::Blend(BlendMode::Normal) if threshold => Label::from(tl!("Threshold").to_string()),
            key => Label::from(tl!(key.text()).to_string()),
        })
        .into_iter()
        .map(|entry| if entry.value().is_some_and(|mode| disabled.contains(mode)) { entry.enabled(false) } else { entry })
        .collect()
    })
}

/// The rows the Brush or Pencil can't paint with here, as the Mode list's keys: what the document and layer exclude
/// ([`brush_mode_menu::PaintModes`]), and on a Brush targeting a layer mask the modes that need colour or
/// transparency. `PaintModes` greys Behind and Clear on the Background too.
fn disabled_modes(modes: &brush_mode_menu::PaintModes, layer_mask: bool) -> Vec<PaintMode> {
    let as_mode = |choice: (Option<BlendMode>, bool)| match choice {
        (Some(m), _) => PaintMode::Blend(m),
        (None, true) => PaintMode::Behind,
        (None, false) => PaintMode::Clear,
    };
    let mut disabled: Vec<PaintMode> = modes.disabled.iter().map(|choice| as_mode(*choice)).collect();
    if layer_mask {
        for (choice, _) in brush_mode_menu::choices() {
            let item = match choice {
                (Some(m), _) => brush_mode_menu::Item::Blend(m),
                (None, true) => brush_mode_menu::Item::Behind,
                (None, false) => brush_mode_menu::Item::Clear,
            };
            let mode = as_mode(choice);
            if !brush_mode_menu::allowed_on_layer_mask(item) && !disabled.contains(&mode) {
                disabled.push(mode);
            }
        }
    }
    disabled
}

/// The bar's values for `tool` from its brush `b` and the tool options. Opacity, Flow and Hardness
/// are fractions 0..1 in the brush and in the bar.
// The framework's value structs are `#[non_exhaustive]`, so they are built from their defaults.
#[allow(clippy::field_reassign_with_default)]
fn paint_values(app: &PhotocraftApp, tool: Tool, b: &BrushSettings) -> PaintValues<PaintMode> {
    let o = &app.ui.tool_options;
    let clear_flag = match tool {
        Tool::Brush => o.brush_clear,
        Tool::Pencil => o.pencil_clear,
        _ => false,
    };
    // `~` held makes the Brush and Pencil erase with the brush; the list shows Clear meanwhile.
    let clear = clear_flag || (matches!(tool, Tool::Brush | Tool::Pencil) && app.held_erase);
    let mode = if clear {
        PaintMode::Clear
    } else if b.behind {
        PaintMode::Behind
    } else {
        PaintMode::Blend(b.mode)
    };
    let mut v = PaintValues::new(mode);
    // #17618: the HUD opacity drag can reach 0 %, while the options bar displays at least 1 %
    // without overwriting `b.opacity` until the field is edited.
    v.opacity = fraction(b.opacity.max(0.01));
    v.flow = fraction(b.flow);
    let mut smoothing = Smoothing::default();
    smoothing.amount = fraction(b.smoothing.amount);
    smoothing.pulled_string = b.smoothing.pulled_string;
    smoothing.catch_up = b.smoothing.catch_up;
    smoothing.catch_up_on_end = b.smoothing.catch_up_on_end;
    smoothing.adjust_for_zoom = b.smoothing.adjust_for_zoom;
    v.smoothing = smoothing;
    v.pressure_opacity = b.pressure_opacity;
    v.pressure_size = b.pressure_size;
    v.build_up = b.build_up;
    v.erase_to_history = o.erase_to_history;
    v.auto_erase = o.pencil_auto_erase;
    v.angle = f64::from(b.angle);
    let mut mixer = MixerValues::default();
    mixer.load_after_stroke = b.mixer.load_after_stroke;
    mixer.clean_after_stroke = b.mixer.clean_after_stroke;
    mixer.wet = fraction(b.mixer.wet);
    mixer.load = fraction(b.mixer.load);
    mixer.mix = fraction(b.mixer.mix);
    mixer.flow = fraction(b.mixer.flow);
    mixer.sample_all_layers = b.mixer.sample_all_layers;
    mixer.combination = o.mixer_combination;
    mixer.current_load = mixer_load(app);
    mixer.solid_colors_only = b.mixer.solid_colors_only;
    v.mixer = mixer;
    v
}

/// A fraction the brush keeps as `f32`, read without its float noise. 0.51 as `f32` reads back as
/// 0.50999999..., which the bar's whole-percent fields take for a value off their step grid, so Up
/// stepped it to 51 again and only the first press moved the value (#16806). Six decimals keep every
/// value the fields can set (a tenth of a percent at the finest).
fn fraction(x: f32) -> f64 {
    (f64::from(x) * 1e6).round() / 1e6
}

/// What the Mixer Brush holds, as the Current Brush Load swatch shows it: the sampled tip image of an Alt-click while
/// the foreground stays, else the loaded colour, else nothing (a clean brush).
fn mixer_load(app: &PhotocraftApp) -> MixerLoad {
    let mixer = &app.session.tools.mixer;
    let foreground = app.session.tools.foreground;
    match mixer.next_load(foreground) {
        None => MixerLoad::Clean,
        Some(color) => match mixer.spatial.as_deref().filter(|load| load.len() == 64 * 64 && mixer.color == Some(foreground)) {
            Some(load) => MixerLoad::Image(SwatchImage::new(mixer_load_image(load))),
            None => MixerLoad::Color(Srgba::from_array(color)),
        },
    }
}

/// The sampled tip image of a Mixer Brush load (64 x 64 straight RGBA cells, row by row) as the swatch draws it.
pub(crate) fn mixer_load_image(load: &[[f32; 4]]) -> egui::ColorImage {
    let bytes: Vec<u8> = load.iter().flat_map(|c| c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)).collect();
    egui::ColorImage::from_rgba_unmultiplied([64, 64], &bytes)
}

/// Writes the bar's `after` values onto `brush` and the tool options. Only what differs from
/// `before` is written, so a Mode list that shows Clear because `~` is held does not store it.
fn apply_values(app: &mut PhotocraftApp, tool: Tool, brush: &mut BrushSettings, before: &PaintValues<PaintMode>, after: &PaintValues<PaintMode>) {
    // The brush keeps at least 1 % opacity and flow (0 % paints nothing, #11812). PaintBar's Opacity and
    // Flow fields hold 1..=100 too, so a typed 0 is reported out of range (the alert) and arrives here as 1 %.
    const MIN_FRACTION: f32 = 0.01;
    // The bar shows the fractions rounded (`fraction`), so an untouched one is left as the brush
    // holds it rather than written back rounded.
    if after.opacity != before.opacity {
        brush.opacity = (after.opacity as f32).max(MIN_FRACTION);
    }
    if tool != Tool::MixerBrush && after.flow != before.flow {
        brush.flow = (after.flow as f32).max(MIN_FRACTION);
    }
    if after.smoothing.amount != before.smoothing.amount {
        brush.smoothing.enabled = true;
        brush.smoothing.amount = after.smoothing.amount as f32;
    }
    brush.smoothing.pulled_string = after.smoothing.pulled_string;
    brush.smoothing.catch_up = after.smoothing.catch_up;
    brush.smoothing.catch_up_on_end = after.smoothing.catch_up_on_end;
    brush.smoothing.adjust_for_zoom = after.smoothing.adjust_for_zoom;
    brush.pressure_opacity = after.pressure_opacity;
    brush.pressure_size = after.pressure_size;
    brush.build_up = after.build_up;
    // The Brush's and Pencil's Angle field edits the tip angle the Brush Settings panel shows (#11811, #11964).
    if after.angle != before.angle {
        brush.angle = after.angle as f32;
    }
    let m = &mut brush.mixer;
    m.load_after_stroke = after.mixer.load_after_stroke;
    m.clean_after_stroke = after.mixer.clean_after_stroke;
    for (field, was, now) in [
        (&mut m.wet, before.mixer.wet, after.mixer.wet),
        (&mut m.load, before.mixer.load, after.mixer.load),
        (&mut m.mix, before.mixer.mix, after.mixer.mix),
        (&mut m.flow, before.mixer.flow, after.mixer.flow),
    ] {
        if now != was {
            *field = now as f32;
        }
    }
    m.sample_all_layers = after.mixer.sample_all_layers;
    m.solid_colors_only = after.mixer.solid_colors_only;
    let o = &mut app.ui.tool_options;
    o.erase_to_history = after.erase_to_history;
    o.pencil_auto_erase = after.auto_erase;
    o.mixer_combination = after.mixer.combination;
    if after.mode != before.mode {
        let clear = match tool {
            Tool::Pencil => &mut o.pencil_clear,
            _ => &mut o.brush_clear,
        };
        *clear = after.mode == PaintMode::Clear;
        match after.mode {
            PaintMode::Blend(m) => {
                brush.behind = false;
                brush.mode = m;
            }
            PaintMode::Behind => {
                brush.behind = true;
                brush.mode = BlendMode::Normal;
            }
            PaintMode::Clear => brush.behind = false,
            // Replace is the Healing Brush's row; a paint-bar tool's list never shows it, so
            // `after.mode` is never this here.
            PaintMode::HealingReplace => {}
        }
    }
}

/// The Eraser's range alert for a value typed out of range. One alert at a time: a second typed
/// value while one is open adds none.
fn open_range_alert(app: &mut PhotocraftApp, ui: &egui::Ui, range: &RangeAlert) {
    let alert = Alert::range(tl!("PhotoCraft").to_owned(), range, &Env::of(ui));
    // An `Err` is the alert that was not opened because one is already up.
    let _ = app.framework.dialogs.open_unless_open(HostedAlert::new(alert));
}

/// The alert for text the Brush's Angle does not take (#17613): a fraction or no number. The
/// field shows its last valid value again; the alert names its range as the range alert does.
fn open_invalid_entry_alert(app: &mut PhotocraftApp, ui: &egui::Ui, range: &RangeAlert) {
    let env = Env::of(ui);
    let units = env.units();
    let end = |n: f64| match range.unit_kind {
        Some(kind) => units.text(kind, n, range.decimals.clone()),
        None => units.number(n, range.decimals.clone()),
    };
    let message = crate::i18n::fmt(
        tl!("Invalid numeric entry. An integer between {low} and {high} is required. Restored last valid value."),
        &[("low", end(*range.range.start()).as_str()), ("high", end(*range.range.end()).as_str())],
    );
    let alert = Alert::new(tl!("PhotoCraft").to_owned(), message);
    // An `Err` is the alert that was not opened because one is already up.
    let _ = app.framework.dialogs.open_unless_open(HostedAlert::new(alert));
}

/// Every input of the paint members' view: what `PaintBar` and the symmetry menu show.
#[derive(MemoProps)]
struct PaintProps<'a> {
    tool: PaintTool,
    values: PaintValues<PaintMode>,
    /// The Eraser's mode; `None` for the other tools.
    eraser: Option<EraserMode>,
    /// The symmetry menu, for the Brush, Pencil and Eraser.
    symmetry: Option<crate::symmetry_ui::MenuInput>,
    /// The Brush's and Pencil's Mode entries the active layer, document and target can't paint with (#11815, #17638).
    disabled_modes: Vec<PaintMode>,
    /// Whether the Brush's and Pencil's Normal reads Threshold (an Indexed or Bitmap document).
    threshold: bool,
    /// The Brush's Enter asked for the keyboard in Opacity and no pass has moved it there yet (#17611).
    focus_opacity: bool,
    out: Outbox<'a, PaintEvent>,
}

/// What a run of the paint members' view reports.
enum PaintEvent {
    /// The run's edits of the values: the last edit's history key, and the values before and after the run.
    Edited { key: Option<String>, before: Box<PaintValues<PaintMode>>, after: Box<PaintValues<PaintMode>> },
    /// The Eraser's mode changed.
    EraserMode(EraserMode),
    /// Load Brush was chosen.
    MixerLoad,
    /// Clean Brush was chosen.
    MixerClean,
    /// A value was typed out of range.
    OutOfRange(RangeAlert),
    /// Text the field does not take was entered.
    InvalidEntry(RangeAlert),
    /// The symmetry menu picked a command.
    Symmetry(SymmetryCommand),
    /// The keyboard moved into Opacity, as the Brush's Enter asked.
    OpacityFocused,
}

/// Shows the members of `tool`'s bar; false for a tool without a paint bar. The picker field, the settings toggle and
/// the bar's members are memoized views, so a pass where none of their inputs changed and no input reaches them
/// replays them.
///
/// A pass applies only its own edits: the values are read from the app at the start of each pass and `PaintBar`
/// reports an edit only in the run that read the input, so a second pass in the same frame sees the stored result and
/// writes nothing.
pub(super) fn members(app: &mut PhotocraftApp, ui: &mut egui::Ui, tool: Tool) -> bool {
    let Some(paint) = paint_tool(tool) else { return false };
    // The picker and its settings toggle are the host's; a Block-mode Eraser has no brush behind them.
    let block = crate::eraser_ui::block_mode(app, tool);
    crate::brush_picker::show_field(ui, app, !block);
    crate::brush_picker::settings_toggle(ui, app);

    let mut sent = Vec::new();
    let modes = brush_mode_menu::PaintModes::of(app);
    let props = PaintProps {
        tool: paint,
        values: paint_values(app, tool, &app.session.tools.brush),
        eraser: (tool == Tool::Eraser).then(|| eraser_mode_of(&app.ui.tool_options.eraser_mode)),
        symmetry: matches!(tool, Tool::Brush | Tool::Pencil | Tool::Eraser).then(|| crate::symmetry_ui::menu_input(app, ui)),
        disabled_modes: disabled_modes(&modes, brush_mode_menu::limits_layer_mask_modes(app, tool)),
        threshold: modes.threshold,
        focus_opacity: tool == Tool::Brush && app.ui.focus_brush_opacity,
        out: Outbox::new(&mut sent),
    };
    let _ = MemoView::new("paint-members", props, paint_view).show(ui);

    for event in sent {
        match event {
            PaintEvent::Edited { key, before, after } => {
                let brush_before = (*app.session.tools.brush).clone();
                let mut brush = brush_before.clone();
                apply_values(app, tool, &mut brush, &before, &after);
                crate::brush_panel::commit_keyed(app, &brush_before, &brush, key);
            }
            PaintEvent::EraserMode(mode) => crate::canvas::strokes::set_eraser_mode(app, eraser_mode_name(mode)),
            PaintEvent::MixerLoad => {
                let result = app.run("brush.mixer.load", json!({}));
                report(app, result);
            }
            PaintEvent::MixerClean => {
                let result = app.run("brush.mixer.clean", json!({}));
                report(app, result);
            }
            // Eraser, Pencil and Brush alert when a typed value is outside the range.
            PaintEvent::OutOfRange(range) => {
                if matches!(tool, Tool::Eraser | Tool::Pencil | Tool::Brush) {
                    open_range_alert(app, ui, &range);
                }
            }
            PaintEvent::InvalidEntry(range) => open_invalid_entry_alert(app, ui, &range),
            PaintEvent::Symmetry(command) => crate::symmetry_ui::pick(app, ui.ctx(), command),
            PaintEvent::OpacityFocused => app.ui.focus_brush_opacity = false,
        }
    }
    true
}

/// The paint members' view: `PaintBar` and the symmetry menu.
fn paint_view(props: &mut PaintProps<'_>, ui: &mut egui::Ui) {
    let before = props.values.clone();
    let modes = if matches!(props.tool, PaintTool::Brush | PaintTool::Pencil) { mode_entries(&props.disabled_modes, props.threshold) } else { Vec::new() };
    let mut bar = PaintBar::new(props.tool, &mut props.values).modes(&modes);
    // The Brush's Opacity and Flow take only digits, `-` and `%` as typed (#17610), and its Opacity
    // is where Enter on the canvas puts the keyboard (#17611).
    let brush = props.tool == PaintTool::Brush;
    if brush {
        bar = bar.whole_percent_typing(true).opacity_key(BRUSH_OPACITY);
    }
    if let Some(eraser) = props.eraser.as_mut() {
        bar = bar.eraser_mode(eraser);
    }
    // A plain Enter in the Opacity field the Brush's Enter put the keyboard in commits the value and
    // gives the keyboard back (#17611). Read before the bar runs, while the field still holds the focus.
    let opacity_widget = ui.data(|data| data.get_temp::<egui::Id>(brush_opacity_widget()));
    let leave_opacity = opacity_widget.filter(|id| brush && ui.memory(|memory| memory.has_focus(*id)) && plain_enter_pressed(ui));
    let out = bar.show(ui);
    // A measuring run moves no focus: the request is made again until a run takes it.
    if brush && props.focus_opacity && focus::request(ui.ctx(), FocusTarget::Doc(BRUSH_OPACITY)) {
        // The request moved egui's focus in this pass: the widget holding it is Opacity's text.
        if let Some(widget) = ui.memory(|memory| memory.focused()) {
            ui.data_mut(|data| data.insert_temp(brush_opacity_widget(), widget));
        }
        props.out.send(PaintEvent::OpacityFocused);
    }
    if let Some(widget) = leave_opacity {
        ui.memory_mut(|memory| memory.surrender_focus(widget));
    }
    if let (Some(_), Some(mode)) = (out.eraser_mode, props.eraser) {
        props.out.send(PaintEvent::EraserMode(mode));
    }
    // One run is one `tools.setBrush`, keyed by the run's last edit event, so one gesture is one history step.
    // The Brush applies a keystroke only while the text it leaves is in range (#17612): one that leaves
    // it out of range keeps the value the last in-range keystroke set, until the commit clamps it.
    let held_back = brush && out.live_out_of_range.is_some();
    if let Some(last) = out.edits.iter().next_back().filter(|_| !held_back) {
        let key = crate::history_keys::coalesce("brush", last);
        props.out.send(PaintEvent::Edited { key, before: Box::new(before), after: Box::new(props.values.clone()) });
    }
    if out.mixer_load {
        props.out.send(PaintEvent::MixerLoad);
    }
    if out.mixer_clean {
        props.out.send(PaintEvent::MixerClean);
    }
    if let Some(range) = out.out_of_range {
        props.out.send(PaintEvent::OutOfRange(range));
    }
    if let Some(range) = out.invalid_entry {
        props.out.send(PaintEvent::InvalidEntry(range));
    }
    if let Some(input) = &props.symmetry
        && let Some(command) = crate::symmetry_ui::show_menu(input, ui)
    {
        props.out.send(PaintEvent::Symmetry(command));
    }
}

/// Puts a command's error on the status line.
fn report(app: &mut PhotocraftApp, result: Result<serde_json::Value, String>) {
    if let Err(e) = result {
        app.ui.status = e;
        app.ui.status_error = true;
    }
}

#[cfg(test)]
#[path = "../../brush_mode_mask_target_tests.rs"]
mod brush_mode_mask_target_tests;

#[cfg(test)]
#[path = "../../mixer_blend_combination_tests.rs"]
mod mixer_blend_combination_tests;

#[cfg(test)]
#[path = "../../mixer_load_solid_colors_tests.rs"]
mod mixer_load_solid_colors_tests;

#[cfg(test)]
#[path = "../../brush_options_bar_range_alert_tests.rs"]
mod brush_options_bar_range_alert_tests;

#[cfg(test)]
#[path = "../../brush_options_bar_live_apply_tests.rs"]
mod brush_options_bar_live_apply_tests;

#[cfg(test)]
#[path = "../../brush_options_bar_typing_filter_tests.rs"]
mod brush_options_bar_typing_filter_tests;

#[cfg(test)]
#[path = "brush_enter_focus_tests.rs"]
mod brush_enter_focus_tests;

#[cfg(test)]
#[path = "../../brush_angle_field_tests.rs"]
mod brush_angle_field_tests;

#[cfg(test)]
#[path = "../../brush_options_bar_angle_alerts_tests.rs"]
mod brush_options_bar_angle_alerts_tests;

#[cfg(test)]
#[path = "../../pencil_angle_field_tests.rs"]
mod pencil_angle_field_tests;

#[cfg(test)]
mod apply_values_tests {
    use super::{apply_values, paint_values};
    use crate::PhotocraftApp;
    use crate::state::Tool;

    /// An edit of an unrelated control (Pressure for Size) leaves the brush's fractions exactly as
    /// they were, not rounded to the six decimals the bar shows them with.
    #[test]
    fn an_unrelated_edit_keeps_the_untouched_fractions_exact() {
        for tool in [Tool::Brush, Tool::MixerBrush] {
            let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
            let mut brush = (*app.session.tools.brush).clone();
            let odd = 0.123_456_78_f32;
            brush.opacity = odd;
            brush.flow = odd;
            brush.smoothing.amount = odd;
            brush.mixer.wet = odd;
            brush.mixer.load = odd;
            brush.mixer.mix = odd;
            brush.mixer.flow = odd;
            let before = paint_values(&app, tool, &brush);
            let mut after = before.clone();
            after.pressure_size = !after.pressure_size;
            let kept = brush.clone();
            apply_values(&mut app, tool, &mut brush, &before, &after);
            assert_eq!(brush.pressure_size, after.pressure_size, "{tool:?}: the edit lands");
            let fractions =
                |b: &super::BrushSettings| [b.opacity, b.flow, b.smoothing.amount, b.mixer.wet, b.mixer.load, b.mixer.mix, b.mixer.flow].map(f32::to_bits);
            assert_eq!(fractions(&brush), fractions(&kept), "{tool:?}: untouched fractions stay exact");
            assert_eq!(brush.smoothing.enabled, kept.smoothing.enabled, "{tool:?}: smoothing stays as it was");
        }
    }
}

#[cfg(test)]
mod mixer_load_image_tests {
    use super::mixer_load_image;

    const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

    #[test]
    fn the_sampled_image_keeps_its_left_right_top_and_bottom() {
        let load: Vec<[f32; 4]> = (0..64 * 64).map(|i| if i % 64 < 32 { GREEN } else { BLUE }).collect();
        let image = mixer_load_image(&load);
        assert_eq!(image.size, [64, 64]);
        assert_eq!(image[(10, 32)], egui::Color32::from_rgb(0, 255, 0));
        assert_eq!(image[(54, 32)], egui::Color32::from_rgb(0, 0, 255));
        // Row 0 is the tip's top, as `load_at` reads it; alpha is kept and values past 0..1 clamp.
        let load: Vec<[f32; 4]> = (0..64 * 64).map(|i| if i < 32 * 64 { [1.0, 0.0, 0.0, 0.5] } else { [1.5, -0.2, 0.0, 1.0] }).collect();
        let image = mixer_load_image(&load);
        let (top, bottom) = (image[(32, 10)], image[(32, 54)]);
        assert_eq!((top.r() > 0, top.g(), top.b(), top.a()), (true, 0, 0, 128), "top of the image {top:?}");
        assert_eq!(bottom, egui::Color32::from_rgb(255, 0, 0), "bottom of the image");
    }
}
