//! The Preferences rows the app draws itself (`RuleKind::Custom`): memory, graphics, scratch disks, the lists with a
//! Clear button, the pressure curve, the tablet input and the Appearance page; and the Agents page
//! (`craft::automation::ui::agents`), drawn whole on the desktop. Every row edits the window's draft; nothing is
//! written before Apply or OK.

use craft::behavior::{IconId, NumberCodec, PaintedCursor};
use craft::theme::variant::Tone;
use craft::theme::{ModeChoice, Size, ThemeId};
use craft::theme_store::ui::AppearancePage;
use craft::theme_store::{SelectionChange, SuiteView};
use craft::ui::buttons::Button;
use craft::ui::choice::{Checkbox, Radio, RadioGroup, Swatch};
use craft::ui::contract::{Bind, Entry, FieldLayout, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Picture, PictureSize, Text};
use craft::ui::form::Field;
use craft::ui::layout_components::{Row, Stack};
use craft::ui::patterns::preferences::PathSetting;
use craft::ui::pickers::Select;
use craft::ui::primitives::painted_image;
use craft::ui::runtime::cursor::CursorBitmap;
use craft::ui::runtime::env::{Env, Label, Word, system_appearance};
use craft::ui::runtime::requests::ColorRequest;
use craft::ui::sections::{GroupBox, Section};
use craft::ui::style::TypeRole;
use craft::ui::text::{NumberField, TextField, TextWords};
use serde_json::{Value, json};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use super::fields::{PrefPages, RECENT_FONTS, RESET_WARNING_DIALOGS_ROW, choice_label};
use super::{PhotocraftApp, prefs};
use craft::ui::patterns::preferences::{CustomSettings, PreferencesWords, SettingsDraft};
use photocraft_engine::prefs::{BrushTipOutlineWeight, RawSharpen, RawSharpenAmount};

pub(super) mod artboard_guides;

const MEMORY_PERCENT: &str = "performance.memoryUsagePercent";
const MEMORY_MB: &str = "performance.memoryUsageMb";
const RENDERING_MODE: &str = "performance.renderingMode";
const USE_GPU: &str = "performance.useGpu";
const GPU_BACKEND: &str = "performance.gpuBackend";
const GPU_ADAPTER: &str = "performance.gpuAdapter";
const SCRATCH_DISKS: &str = "scratchDisks.disks";
const APPEARANCE_MODE: &str = "interface.appearanceMode";
const LIGHT_THEME: &str = "interface.lightTheme";
const DARK_THEME: &str = "interface.darkTheme";
const FAVORITE_THEMES: &str = "interface.favoriteThemes";
const DENSITY: &str = "interface.density";
const RAW_XMP_SIDECARS: &str = "rawDefaults.writeXmpSidecars";
const RAW_IGNORE_XMP_SIDECARS: &str = "rawDefaults.ignoreXmpSidecars";
const RAW_RESOLUTION: &str = "rawDefaults.resolution";
const RAW_COLOR_SPACE: &str = "rawDefaults.colorSpace";
const RAW_SHARPEN_FOR: &str = "rawDefaults.sharpenFor";
const RAW_SHARPEN_AMOUNT: &str = "rawDefaults.sharpenAmount";
const GRIDLINE_EVERY: &str = "guidesGridAndSlices.gridlineEvery";
const GRID_UNIT: &str = "guidesGridAndSlices.gridUnit";
const GRID_SUBDIVISIONS: &str = "guidesGridAndSlices.subdivisions";
/// The page agents' settings live on, drawn whole by [`craft::automation::ui::agents::AgentsPage`].
#[cfg(not(target_arch = "wasm32"))]
pub(super) const AGENTS_PAGE: &str = "integrations";
/// The scratch disk entry that names the system's temporary folder rather than a path.
const SYSTEM_TEMP: &str = "(system temp)";

/// The custom rows of the Preferences window. They read a copy of what they need from the app, taken before each pass
/// of the dialog host (`PrefsCustom::new`), because the dialog runs inside the host and has no app to read.
#[derive(Clone)]
pub(super) struct PrefsCustom {
    suite: SuiteView,
    picker_open: bool,
    // Shared only by clones for this Preferences pass; never a global pending picker request.
    pending_color: Arc<Mutex<Option<ColorRequest>>>,
    lang: crate::i18n::Lang,
    gpu_info: Vec<String>,
    adapters: Vec<String>,
    installed_ram: Option<u64>,
    /// The agent link's state, for the Agents page.
    #[cfg(not(target_arch = "wasm32"))]
    agent_status: craft::automation::agents::AgentLinkStatus,
    /// The suite's `AI-MCP` flag: the Agents page points to the ArtCraft Launcher's switch.
    #[cfg(not(target_arch = "wasm32"))]
    mcp_flag: bool,
}

impl PrefsCustom {
    pub(super) fn take_pending_color(&self) -> Option<ColorRequest> {
        self.pending_color.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
    }

    /// The rows for the next pass. `picker_open` is the dialog host's answer: whether a Color Picker opened from the
    /// window is open.
    pub(super) fn new(app: &PhotocraftApp, picker_open: bool) -> Self {
        let mut gpu_info = app.perf.gpu_info.lines();
        gpu_info.extend(gpu_memory_lines(app));
        PrefsCustom {
            suite: app.framework.suite().view(),
            picker_open,
            pending_color: Arc::default(),
            lang: crate::i18n::Lang::from_pref(&app.session.prefs().interface.language),
            gpu_info,
            adapters: app.perf.gpu_info.adapters.clone(),
            installed_ram: crate::gpu_canvas::physical_memory().filter(|n| *n > 0),
            #[cfg(not(target_arch = "wasm32"))]
            agent_status: app.services.agent_link.as_ref().map(|link| link.status().clone()).unwrap_or_default(),
            #[cfg(not(target_arch = "wasm32"))]
            mcp_flag: app.services.agent_switch.as_ref().is_some_and(|switch| switch.mcp_flag()),
        }
    }
}

// Every custom row and page writes the draft only: none has state of its own to report changed.
impl CustomSettings<PrefPages> for PrefsCustom {
    fn row(&mut self, ui: &mut egui::Ui, key: &str, draft: &mut SettingsDraft) -> bool {
        match key {
            RESET_WARNING_DIALOGS_ROW => {
                if Button::new(tl!("Reset All Warning Dialogs")).show(ui).clicked() {
                    ui.data_mut(|data| data.insert_temp(reset_warning_dialogs_id(), true));
                }
            }
            artboard_guides::SHOW_INACTIVE => artboard_guides::rows(ui, draft, &self.pending_color),
            MEMORY_PERCENT => memory_percent_row(ui, draft),
            MEMORY_MB => self.memory_mb_row(ui, draft),
            RENDERING_MODE => rendering_mode_row(ui, draft),
            RAW_XMP_SIDECARS => raw_xmp_sidecars_row(ui, draft),
            GPU_BACKEND => self.gpu_rows(ui, draft),
            SCRATCH_DISKS => scratch_disks_row(ui, draft),
            "fileHandling.recentFiles" | "type.favoriteFonts" => self.clear_row(ui, key, draft),
            "tools.pressureCurve" => pressure_curve_row(ui, draft),
            "tools.tabletInput" => tablet_input_row(ui, draft),
            APPEARANCE_MODE => self.appearance_row(ui, draft),
            RAW_RESOLUTION => raw_resolution_row(ui, draft),
            RECENT_FONTS => recent_fonts_row(ui, draft),
            RAW_COLOR_SPACE => raw_color_space_row(ui, draft),
            RAW_SHARPEN_FOR => raw_sharpen_for_row(ui, draft),
            RAW_SHARPEN_AMOUNT => raw_sharpen_amount_row(ui, draft),
            super::fields::raw_workflow_presets::WORKFLOW_PRESET => super::fields::raw_workflow_presets::row(ui, draft),
            GRIDLINE_EVERY => gridline_every_row(ui, draft),
            GRID_UNIT => grid_unit_row(ui, draft, self.lang),
            GRID_SUBDIVISIONS => grid_subdivisions_row(ui, draft),
            _ => {}
        }
        false
    }

    fn page(&mut self, ui: &mut egui::Ui, page: &str, draft: &mut SettingsDraft) -> bool {
        if page == "cursors" {
            cursors_rows(ui, draft, &self.pending_color);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if page == AGENTS_PAGE {
            craft::automation::ui::agents::AgentsPage::new(AGENTS_PAGE, draft, &self.agent_status).mcp_flag(self.mcp_flag).show(ui);
        }
        false
    }

    fn nested_open(&self) -> bool {
        self.picker_open
    }
}

pub(super) fn reset_warning_dialogs_id() -> egui::Id {
    egui::Id::unique(RESET_WARNING_DIALOGS_ROW)
}

/// The GPU memory budget lines of Performance › Graphics.
fn gpu_memory_lines(app: &PhotocraftApp) -> Vec<String> {
    let mut v = Vec::new();
    if app.perf.gpu_budget_mb > 0 {
        let budget = crate::chrome_ui::fmt_bytes(app.perf.gpu_budget_mb.saturating_mul(1 << 20));
        v.push(crate::i18n::fmt(tl!("GPU memory budget: {budget}"), &[("budget", &budget)]));
    }
    let doc = app.session.active().map(|st| st.doc.id.0);
    if let Some(fit) = app.perf.gpu_layer_fit.filter(|f| Some(f.doc) == doc) {
        let args = [("needed", crate::chrome_ui::fmt_bytes(fit.needed)), ("budget", crate::chrome_ui::fmt_bytes(fit.budget))];
        let args: Vec<(&str, &str)> = args.iter().map(|(k, v)| (*k, v.as_str())).collect();
        v.push(if fit.fits() {
            crate::i18n::fmt(tl!("This document's layers: {needed} of {budget} for layers"), &args)
        } else {
            crate::i18n::fmt(tl!("This document's layers need {needed} but may hold {budget}: whole-document redraws use the CPU"), &args)
        });
    }
    v
}

/// A line of help text under a row.
fn help(ui: &mut egui::Ui, text: &str) {
    Text::new(text.to_string()).role(TypeRole::Caption).show(ui);
}

/// A select over `(id, label)` options; the id picked this pass.
fn choose(ui: &mut egui::Ui, label: &str, salt: &'static str, current: String, options: &[(String, String)]) -> Option<String> {
    let entries: Vec<Entry<String>> = options.iter().map(|(id, name)| Entry::new(id.clone(), name.clone())).collect();
    let mut picked = None;
    Field::new(label.to_string()).id_salt(salt).show(ui, |ui, _| {
        picked = Select::new(label.to_string(), Bind::given(current.clone()), &entries).id_salt(salt).show(ui).value().cloned();
    });
    picked
}

/// The reference offers embedded DNG XMP, sidecars, or ignoring sidecars. Embedded DNG writing
/// is not supported here, so the selector exposes the two implemented choices and keeps the
/// legacy choice to write only when Done is requested.
fn raw_xmp_sidecars_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let ignore: bool = draft.get(RAW_IGNORE_XMP_SIDECARS).unwrap_or(false);
    let write: bool = draft.get(RAW_XMP_SIDECARS).unwrap_or(true);
    let current = if ignore {
        "ignore"
    } else if write {
        "sidecars"
    } else {
        "readOnly"
    };
    let options = [
        ("sidecars".into(), tl!("Always use sidecar XMP files").to_string()),
        ("ignore".into(), tl!("Ignore sidecar XMP files").to_string()),
        ("readOnly".into(), tl!("Use sidecars, write only on Done").to_string()),
    ];
    if let Some(selected) = choose(ui, tl!("Sidecars"), "raw-xmp-sidecars", current.to_string(), &options) {
        match selected.as_str() {
            "sidecars" => {
                draft.set(RAW_XMP_SIDECARS, &true);
                draft.set(RAW_IGNORE_XMP_SIDECARS, &false);
            }
            "ignore" => {
                draft.set(RAW_XMP_SIDECARS, &false);
                draft.set(RAW_IGNORE_XMP_SIDECARS, &true);
            }
            "readOnly" => {
                draft.set(RAW_XMP_SIDECARS, &false);
                draft.set(RAW_IGNORE_XMP_SIDECARS, &false);
            }
            _ => {}
        }
    }
}

/// The choices a preference path lists, with their shown labels.
fn choices_of(path: &str) -> Vec<(String, String)> {
    prefs::choices(path).unwrap_or(&[]).iter().map(|o| (o.to_string(), choice_label(o))).collect()
}

/// Whether this system has the graphics backend `id`: the table startup keeps (`gpu_startup::sanitize` turns the others
/// into Automatic).
fn backend_available(id: &str) -> bool {
    if cfg!(windows) {
        id != "metal"
    } else if cfg!(target_os = "macos") {
        !matches!(id, "vulkan" | "dx12" | "gl")
    } else {
        !matches!(id, "dx12" | "metal")
    }
}

/// The backends this system can use. A saved one it can't use stays listed, so opening the window doesn't change the
/// choice.
fn backend_choices(current: &str) -> Vec<(String, String)> {
    let mut choices: Vec<(String, String)> = choices_of(GPU_BACKEND).into_iter().filter(|(id, _)| backend_available(id) || id == current).collect();
    if !choices.iter().any(|(id, _)| id == current) {
        choices.push((current.to_string(), choice_label(current)));
    }
    choices
}

/// A modal validation message left by a custom numeric row for the dialog host.
#[derive(Clone, Default)]
pub(super) struct RangeNotice {
    pub(super) title: Label,
    pub(super) message: String,
    pub(super) error_icon: bool,
}

pub(super) fn range_alert_id() -> egui::Id {
    egui::Id::unique("photocraft.preferences.range-alert")
}

fn recent_fonts_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let Some((lo, hi)) = prefs::range(RECENT_FONTS) else { return };
    let stored: u32 = draft.get(RECENT_FONTS).unwrap_or_else(|| prefs::TypePrefs::default().recent_fonts);
    let env = Env::of(ui);
    let reader = env.units().reader(None);
    let mut codec = NumberCodec::new(reader.clone(), 0);
    if env.format().separators() == (',', Some('.')) {
        // This field drops grouping periods even when they precede fewer than three digits.
        codec = codec.parse_with(move |text| reader.read(&text.replace('.', ""), Some(f64::from(stored))).ok());
    }
    let label = Word::keyed("setting.type.recentFonts", "Recent fonts");
    let shown = NumberField::new(label, Bind::given(Some(f64::from(stored)))).range(lo..=hi).step(1.0).codec(codec).whole_only(true).show(ui);
    if let Some(next) = shown.edit.events.landed().copied().flatten()
        && next as u32 != stored
    {
        draft.set(RECENT_FONTS, &(next as u32));
    }
    if shown.out_of_range.is_some() {
        let (low, high) = (env.units().number(lo, 0..=0), env.units().number(hi, 0..=0));
        let message = env.words::<TextWords>().range_integer.fill(&[("low", low.as_str()), ("high", high.as_str())]);
        let title = env.words::<PreferencesWords>().title.as_str().to_owned().into();
        ui.data_mut(|data| data.insert_temp(range_alert_id(), RangeNotice { title, message, error_icon: true }));
    }
}

/// RAW Defaults › Resolution: whole numbers within [`prefs::RawDefaults::RESOLUTION`], as the reference application's
/// field takes them (#18027). A typed comma is dropped, so "72,5" is 725. A typed value past the range keeps the
/// closest end and leaves the message that says so under [`range_alert_id`].
fn raw_resolution_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let (lo, hi) = prefs::RawDefaults::RESOLUTION.into_inner();
    let (lo, hi) = (f64::from(lo), f64::from(hi));
    let stored: u32 = draft.get(RAW_RESOLUTION).unwrap_or_else(|| prefs::RawDefaults::default().resolution);
    let start = f64::from(stored);
    let env = Env::of(ui);
    // The reader's expressions and relative input stay; only the comma goes before it reads.
    let reader = env.units().reader(None);
    let codec = NumberCodec::new(reader.clone(), 0).parse_with(move |text| reader.read(&text.replace(',', ""), Some(start)).ok());
    let shown = NumberField::new(tl!("Resolution"), Bind::given(Some(start))).range(lo..=hi).step(1.0).codec(codec).show(ui);
    if let Some(next) = shown.edit.events.landed().cloned().flatten() {
        draft.set(RAW_RESOLUTION, &(next.round().clamp(lo, hi) as u32));
    }
    if shown.out_of_range.is_some() {
        // The sentence of a value with a unit: the reference words this field's alert with "A value".
        let (low, high) = (env.units().number(lo, 0..=0), env.units().number(hi, 0..=0));
        let message = env.words::<TextWords>().range_value.fill(&[("low", low.as_str()), ("high", high.as_str())]);
        ui.data_mut(|data| data.insert_temp(range_alert_id(), RangeNotice { title: "PhotoCraft".into(), message, ..Default::default() }));
    }
}

/// None is the saved off state. Show Screen as the disabled choice and start there when turned on.
fn raw_color_space_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    use prefs::RawColorSpace;
    let current: String = draft.get(RAW_COLOR_SPACE).unwrap_or_else(|| RawColorSpace::default().name().into_owned());
    let mut picked = current.clone();
    let builtin = [
        (RawColorSpace::AdobeRgb, tl!("Adobe RGB (1998) compatible")),
        (RawColorSpace::DisplayP3, tl!("Display P3")),
        (RawColorSpace::ProPhoto, tl!("ProPhoto RGB")),
        (RawColorSpace::Rec2020, tl!("Rec. 2020")),
        (RawColorSpace::Srgb, tl!("sRGB IEC61966-2.1")),
    ];
    let mut choices: Vec<_> = builtin.into_iter().map(|(space, label)| Entry::new(space.name().into_owned(), label.to_string())).collect();
    choices.push(Entry::separator());
    choices.push(Entry::new(RawColorSpace::Lab.name().into_owned(), tl!("Lab Color").to_string()));
    let installed = RawColorSpace::installed_rgb();
    let missing = matches!(RawColorSpace::parse(&current), Some(RawColorSpace::Installed(path)) if !installed.iter().any(|p| p.path == path));
    if !installed.is_empty() || missing {
        choices.push(Entry::separator());
    }
    choices.extend(installed.into_iter().map(|profile| Entry::new(RawColorSpace::Installed(profile.path).name().into_owned(), profile.description)));
    if missing {
        choices.push(Entry::new(current.clone(), tl!("Saved RGB profile unavailable").to_string()).enabled(false));
    }
    let label = tl!("Color space");
    Field::new(label.to_string()).show(ui, |ui, _| {
        Select::new(label.to_string(), Bind::bound(&mut picked), &choices).show(ui);
    });
    if picked != current {
        draft.set(RAW_COLOR_SPACE, &picked);
    }
}

fn raw_sharpen_for_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let stored: RawSharpen = draft.get(RAW_SHARPEN_FOR).unwrap_or_default();
    let was_on = stored != RawSharpen::None;
    let mut on = was_on;
    let mut medium = if was_on { stored } else { RawSharpen::Screen };
    let options = [
        Entry::new(RawSharpen::Screen, tl!("Screen").to_string()),
        Entry::new(RawSharpen::Glossy, tl!("Glossy Paper").to_string()),
        Entry::new(RawSharpen::Matte, tl!("Matte Paper").to_string()),
    ];
    Row::new().show(ui, |ui, _| {
        Checkbox::new(Bind::bound(&mut on)).label(tl!("Sharpen For")).show(ui);
        Select::new(tl!("Output Medium").to_string(), Bind::bound(&mut medium), &options).enabled(on).show(ui);
    });
    let next = if on { medium } else { RawSharpen::None };
    if next != stored {
        draft.set(RAW_SHARPEN_FOR, &next);
    }
}

fn raw_sharpen_amount_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let on = draft.get::<RawSharpen>(RAW_SHARPEN_FOR).unwrap_or_default() != RawSharpen::None;
    let stored: RawSharpenAmount = draft.get(RAW_SHARPEN_AMOUNT).unwrap_or_default();
    let mut amount = stored;
    let options = [
        Entry::new(RawSharpenAmount::Low, tl!("Low").to_string()),
        Entry::new(RawSharpenAmount::Standard, tl!("Standard").to_string()),
        Entry::new(RawSharpenAmount::High, tl!("High").to_string()),
    ];
    let label = tl!("Amount");
    Field::new(label.to_string()).show(ui, |ui, _| {
        Select::new(label.to_string(), Bind::bound(&mut amount), &options).enabled(on).show(ui);
    });
    if amount != stored {
        draft.set(RAW_SHARPEN_AMOUNT, &amount);
    }
}

/// The grid field and its alert use the unit's precision. Only the alert pads trailing zeroes.
fn grid_decimals(unit: prefs::Unit) -> usize {
    match unit {
        prefs::Unit::Pixels | prefs::Unit::Millimeters => 3,
        prefs::Unit::Inches => 5,
        prefs::Unit::Centimeters => 4,
        prefs::Unit::Points => 1,
        prefs::Unit::Picas | prefs::Unit::Percent => 2,
    }
}

fn gridline_every_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let grid: prefs::GuidesGridAndSlices = draft.get("guidesGridAndSlices").unwrap_or_default();
    let range = prefs::gridline_range(grid.grid_unit);
    if let Some(value) = grid_number(ui, tl!("Gridline every"), grid.gridline_every, range, grid_decimals(grid.grid_unit)) {
        draft.set(GRIDLINE_EVERY, &value);
    }
}

fn grid_unit_row(ui: &mut egui::Ui, draft: &mut SettingsDraft, lang: crate::i18n::Lang) {
    let grid: prefs::GuidesGridAndSlices = draft.get("guidesGridAndSlices").unwrap_or_default();
    let options: Vec<_> = choices_of(GRID_UNIT).into_iter().map(|(id, label)| (id, crate::i18n::tr(lang, &label).to_owned())).collect();
    let picked = choose(ui, tl!("Grid unit"), GRID_UNIT, grid.grid_unit.name().into(), &options);
    let Some(unit) = picked.as_deref().and_then(prefs::Unit::parse).filter(|unit| *unit != grid.grid_unit) else { return };
    let (lo, hi) = prefs::gridline_range(unit);
    let relative = |unit| matches!(unit, prefs::Unit::Pixels | prefs::Unit::Percent);
    let mut spacing = grid.gridline_every;
    if !relative(grid.grid_unit) && !relative(unit) {
        let point_size: prefs::PointSize = draft.get("unitsAndRulers.pointSize").unwrap_or_default();
        let ppi = point_size.per_inch();
        let inches = grid.grid_unit.to_px(spacing, 1.0, 1.0, ppi);
        spacing = unit.from_px(inches, 1.0, 1.0, ppi);
    }
    draft.set(GRID_UNIT, &unit);
    draft.set(GRIDLINE_EVERY, &spacing.clamp(lo, hi));
}

fn grid_subdivisions_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let grid: prefs::GuidesGridAndSlices = draft.get("guidesGridAndSlices").unwrap_or_default();
    let Some(range) = prefs::range(GRID_SUBDIVISIONS) else { return };
    if let Some(value) = grid_number(ui, tl!("Subdivisions"), f64::from(grid.subdivisions), range, 0) {
        draft.set(GRID_SUBDIVISIONS, &(value.round() as u32));
    }
}

fn grid_number(ui: &mut egui::Ui, label: &str, value: f64, (lo, hi): (f64, f64), decimals: usize) -> Option<f64> {
    let env = Env::of(ui);
    let units = env.units();
    let integer = decimals == 0;
    let shown = NumberField::new(label.to_owned(), Bind::given(Some(value)))
        .range(lo..=hi)
        .step(1.0)
        .whole_only(integer)
        .codec(NumberCodec::new(units.reader(None), decimals))
        .show(ui);
    if shown.out_of_range.is_some() {
        let text = env.words::<TextWords>();
        let template = if integer { &text.range_integer } else { &text.range_number };
        let low = units.number_ungrouped(lo, decimals..=decimals);
        let high = units.number_ungrouped(hi, decimals..=decimals);
        let message = template.fill(&[("low", &low), ("high", &high)]);
        ui.data_mut(|data| data.insert_temp(range_alert_id(), RangeNotice { title: tl!("Preferences").into(), message, ..Default::default() }));
    }
    shown.edit.events.landed().cloned().flatten()
}

/// A checkbox enabling a 1–95 % field; off stores no value.
fn memory_percent_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let stored: Option<u32> = draft.get(MEMORY_PERCENT);
    let mut on = stored.is_some();
    let mut percent = Some(f64::from(stored.unwrap_or(70)));
    let (was_on, was) = (on, percent);
    Row::new().show(ui, |ui, _| {
        Checkbox::new(Bind::bound(&mut on)).label(tl!("Memory Usage Percent")).show(ui);
        NumberField::new(tl!("Memory Usage Percent"), Bind::bound(&mut percent)).range(1.0..=95.0).unit("%").enabled(on).show(ui);
    });
    if (on, percent) == (was_on, was) {
        return;
    }
    if on {
        draft.set(MEMORY_PERCENT, &(percent.unwrap_or(70.0).clamp(1.0, 95.0).round() as u32));
    } else {
        // A TOML table holds no null: off removes the key.
        draft.remove(MEMORY_PERCENT);
    }
}

impl PrefsCustom {
    /// The per-document RAM limit with the installed-RAM line and its help.
    fn memory_mb_row(&self, ui: &mut egui::Ui, draft: &mut SettingsDraft) {
        let stored: u64 = draft.get(MEMORY_MB).unwrap_or(8192);
        let mut mb = Some(stored as f64);
        Text::new(tl!("Memory Usage").to_string()).role(TypeRole::BodyStrong).show(ui);
        NumberField::new(tl!("Per-document RAM limit (MB)"), Bind::bound(&mut mb)).range(256.0..=1_048_576.0).unit(" MB").show(ui);
        let mb = mb.unwrap_or(stored as f64).clamp(256.0, 1_048_576.0).round() as u64;
        if mb != stored {
            draft.set(MEMORY_MB, &mb);
        }
        if let Some(ram) = self.installed_ram {
            let installed = ram / (1 << 20);
            let percent = mb as f64 * 100.0 / installed as f64;
            help(
                ui,
                &crate::i18n::fmt(
                    tl!("Installed RAM: {ram} MB; this limit: {percent}%"),
                    &[("ram", &installed.to_string()), ("percent", &format!("{percent:.1}"))],
                ),
            );
        }
        help(ui, tl!("Limits each open document's pixels plus History. Oldest undo states are discarded when the limit is exceeded."));
        help(ui, tl!("Applies immediately when saved. Memory is not reserved in advance."));
        help(
            ui,
            tl!(
                "With GPU Memory set to Automatic, this also limits the GPU layer budget. That budget is capped at one quarter of installed RAM and, when known, three eighths of the graphics card's memory, with a 512 MB minimum. Raising this limit beyond those caps does not increase the GPU budget."
            ),
        );
    }

    /// The Graphics status block: GPU info lines, then the backend and adapter under Advanced.
    fn gpu_rows(&self, ui: &mut egui::Ui, draft: &mut SettingsDraft) {
        Text::new(tl!("Graphics").to_string()).role(TypeRole::BodyStrong).show(ui);
        for line in &self.gpu_info {
            Text::new(line.clone()).show(ui);
        }
        help(ui, tl!("Applies at next launch."));
        Section::new(tl!("Advanced")).initially_open(false).show(ui, |ui, _| {
            let backend: String = draft.get(GPU_BACKEND).unwrap_or_else(|| "auto".into());
            if let Some(next) = choose(ui, tl!("GPU Backend"), "graphics-backend", backend.clone(), &backend_choices(&backend)) {
                draft.set(GPU_BACKEND, &next);
            }
            if prefs::is_hidden(GPU_ADAPTER) {
                return;
            }
            self.adapter_row(ui, draft);
        });
    }

    /// Which GPU draws on a machine with several. A saved adapter no listed one matches stays listed, marked ⚠, so
    /// opening the window doesn't change the choice. A saved name fragment ("nvidia") that matches one is not marked.
    fn adapter_row(&self, ui: &mut egui::Ui, draft: &mut SettingsDraft) {
        let current: String = draft.get(GPU_ADAPTER).unwrap_or_default();
        let mut names = self.adapters.clone();
        let kept = !current.is_empty() && !names.contains(&current);
        let missing = kept && !names.iter().any(|n| prefs::gpu_adapter_matches(n, &current));
        if kept {
            names.push(current.clone());
        }
        let mut options = vec![(String::new(), tl!("Automatic").to_string())];
        options.extend(names.into_iter().map(|n| {
            let shown = if missing && n == current { format!("⚠ {n}") } else { n.clone() };
            (n, shown)
        }));
        if let Some(next) = choose(ui, tl!("GPU adapter"), "graphics-adapter", current, &options) {
            draft.set(GPU_ADAPTER, &next);
        }
        help(ui, tl!("Applies at next launch."));
    }

    /// The count of a list and a Clear button.
    fn clear_row(&self, ui: &mut egui::Ui, key: &str, draft: &mut SettingsDraft) {
        let n = draft.get::<Vec<Value>>(key).map_or(0, |items| items.len());
        help(ui, &crate::i18n::trn(self.lang, n as u64, "{n} item", "{n} items"));
        if n > 0 && Button::new(tl!("Clear")).show(ui).clicked() {
            draft.set(key, &Vec::<String>::new());
        }
    }

    /// The Appearance page over the suite. Its selection goes into the draft's own keys, so OK and Apply commit it like
    /// any row and Cancel drops it; `Framework::sync_theme` sends the saved keys to the suite.
    fn appearance_row(&self, ui: &mut egui::Ui, draft: &mut SettingsDraft) {
        let theme = |key: &str| draft.get::<String>(key).and_then(|s| ThemeId::parse(&s).ok());
        let mode = match draft.get::<String>(APPEARANCE_MODE).as_deref() {
            Some("light") => ModeChoice::Light,
            Some("dark") => ModeChoice::Dark,
            _ => ModeChoice::System,
        };
        let size = match draft.get::<String>(DENSITY).as_deref() {
            Some("comfortable") => Size::Comfortable,
            _ => Size::Compact,
        };
        let shown =
            SelectionChange { mode: Some(mode), theme_light: theme(LIGHT_THEME), theme_dark: theme(DARK_THEME), size: Some(size), ..Default::default() };
        let mut change = shown.clone();
        let favorites: Vec<ThemeId> = draft.get::<Vec<String>>(FAVORITE_THEMES).unwrap_or_default().iter().filter_map(|s| ThemeId::parse(s).ok()).collect();
        // Unknown OS answer previews light, which is what Auto resolves to then.
        let system_dark = system_appearance(ui.ctx()).appearance.mode == Some(craft::theme::Mode::Dark);
        let out = AppearancePage::new(&self.suite, Bind::bound(&mut change)).favorites(&favorites).text_size(false).system_dark(system_dark).show(ui);
        if change != shown {
            if change.mode != shown.mode {
                let name = match change.mode {
                    Some(ModeChoice::Light) => "light",
                    Some(ModeChoice::Dark) => "dark",
                    _ => "auto",
                };
                draft.set(APPEARANCE_MODE, &name);
            }
            if change.theme_light != shown.theme_light
                && let Some(id) = &change.theme_light
            {
                draft.set(LIGHT_THEME, &id.as_str());
            }
            if change.theme_dark != shown.theme_dark
                && let Some(id) = &change.theme_dark
            {
                draft.set(DARK_THEME, &id.as_str());
            }
            if change.size != shown.size
                && let Some(size) = change.size
            {
                draft.set(DENSITY, &if size == Size::Comfortable { "comfortable" } else { "compact" });
            }
        }
        if let Some(id) = out.favorite_toggled {
            let mut saved: Vec<String> = draft.get(FAVORITE_THEMES).unwrap_or_default();
            if let Some(at) = saved.iter().position(|f| f == id.as_str()) {
                saved.remove(at);
            } else {
                saved.push(id.as_str().to_owned());
            }
            draft.set(FAVORITE_THEMES, &saved);
        }
    }
}

/// One user-facing choice; legacy flags remain compatible with older settings.
pub(super) fn rendering_mode_value(draft: &SettingsDraft) -> String {
    draft.get::<String>(RENDERING_MODE).unwrap_or_else(|| {
        if draft.get::<bool>(USE_GPU) == Some(false) || draft.get::<String>(GPU_BACKEND).as_deref() == Some("cpu") { "cpu".into() } else { "auto".into() }
    })
}

/// Automatic / GPU / CPU; a change also writes `useGpu`, which older builds read.
fn rendering_mode_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let options = [
        ("auto".to_string(), tl!("Automatic (recommended)").to_string()),
        ("gpu".to_string(), tl!("GPU").to_string()),
        ("cpu".to_string(), tl!("CPU / Compatibility").to_string()),
    ];
    let current = rendering_mode_value(draft);
    if let Some(next) = choose(ui, tl!("Rendering Mode"), "rendering-mode", current.clone(), &options)
        && next != current
    {
        draft.set(USE_GPU, &(next != "cpu"));
        draft.set(RENDERING_MODE, &next);
    }
    help(ui, tl!("Automatic uses GPU acceleration when available and falls back to CPU rendering on errors."));
    help(ui, tl!("Applies at next launch."));
}

/// Per disk a checkbox and a path, an Add disk button, and the warning when the scratch directory reports no free space.
fn scratch_disks_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let disks: Vec<Value> = draft.get(SCRATCH_DISKS).unwrap_or_default();
    for (i, disk) in disks.iter().enumerate() {
        let on = disk.get("enabled").and_then(Value::as_bool).unwrap_or(false);
        let path = disk.get("path").and_then(Value::as_str).unwrap_or("").to_string();
        let path_key = format!("{SCRATCH_DISKS}[{i}].path");
        Row::new().show(ui, |ui, _| {
            let mut next = on;
            Checkbox::new(Bind::bound(&mut next)).label(tl!("Enabled")).id_salt(("disk-enabled", i)).show(ui);
            if next != on {
                draft.set(&format!("{SCRATCH_DISKS}[{i}].enabled"), &next);
            }
            // The system's temporary folder is named, not browsed for.
            if path.trim() == SYSTEM_TEMP {
                let mut typed = path.clone();
                TextField::new(tl!("Path"), Bind::bound(&mut typed)).id_salt(("disk-path", i)).show(ui);
                if typed != path {
                    draft.set(&path_key, &typed);
                }
            } else {
                PathSetting::new(tl!("Path"), &path_key, draft, craft::host::PickRequest::folder("scratch")).show(ui);
            }
        });
        // Which folder that names: on Linux a /tmp kept in memory gives way to one on disk. One line, cut in the
        // middle with the whole path in its tooltip: wrapped, a long path grew past the Disks field and put Add disk
        // out of reach.
        #[cfg(not(target_arch = "wasm32"))]
        if path.trim() == SYSTEM_TEMP {
            let dir = photocraft_engine::system_temp_dir().display().to_string();
            Text::new(crate::i18n::fmt(tl!("System temp folder: {path}"), &[("path", &dir)]))
                .role(TypeRole::Caption)
                .elide(craft::ui::display::Elide::Middle)
                .show(ui);
        }
    }
    if Button::new(tl!("Add disk")).show(ui).clicked() {
        let mut disks: Vec<Value> = draft.get(SCRATCH_DISKS).unwrap_or_default();
        disks.push(json!({"enabled": true, "path": ""}));
        draft.set(SCRATCH_DISKS, &disks);
    }
    let scratch = photocraft_raster::spill::stats();
    if scratch.free_space_unmeasured {
        let dir = scratch.dir.as_deref().map(|p| p.display().to_string()).unwrap_or_else(|| tl!("Unknown").into());
        let warning = crate::i18n::fmt(
            tl!(
                "The current scratch directory ({path}) doesn't report its free space, so PhotoCraft can't stop before it fills up, and large files get no extra room from it without a Scratch Size Limit. This warning applies to the current configuration; changes above take effect on Apply or OK. Set a limit or use a local disk."
            ),
            &[("path", &dir)],
        );
        Text::new(warning).tone(Tone::Warn).show(ui);
    }
}

/// The pen's pressure response.
fn pressure_curve_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let mut points: Vec<[f32; 2]> = draft.get("tools.pressureCurve").unwrap_or_default();
    let events = crate::pressure_curve_ui::editor(ui, tl!("Pressure Curve"), &mut points);
    if let Some(next) = events.value() {
        draft.set("tools.pressureCurve", next);
    }
}

/// The tablet input choice, with the WinTab note; Windows only.
fn tablet_input_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    if !cfg!(target_os = "windows") {
        return;
    }
    let current: String = draft.get("tools.tabletInput").unwrap_or_default();
    if let Some(next) = choose(ui, tl!("Tablet Input"), "tablet-input", current, &choices_of("tools.tabletInput")) {
        draft.set("tools.tabletInput", &next);
    }
    help(
        ui,
        tl!(
            "WinTab reads pressure, tilt, rotation and the eraser end from the tablet driver. Turn off Windows Ink in your tablet's software utility (for example Wacom Center) before using it."
        ),
    );
    help(ui, tl!("Applies at next launch."));
}

const CURSOR_PAINTING: &str = "cursors.painting";
const CURSOR_OUTLINE: &str = "cursors.brushTipOutline";
const CURSOR_CROSSHAIR: &str = "cursors.showCrosshairInBrushTip";
const CURSOR_ONLY: &str = "cursors.showOnlyCrosshairWhilePainting";
const CURSOR_HIDE: &str = "cursors.noCursorWhilePainting";
const CURSOR_OTHER: &str = "cursors.other";
const CURSOR_COLOR: &str = "cursors.brushPreviewColor";
const CURSOR_LEASH: &str = "cursors.showBrushLeashWhileSmoothing";
const CURSOR_LEASH_COLOR: &str = "cursors.brushLeashColor";

/// Draws only settings already implemented by the engine. Disabled/forced checks are presentation,
/// never writes to the stored crosshair preference when Standard or Precise is selected.
fn cursors_rows(ui: &mut egui::Ui, draft: &mut SettingsDraft, pending: &Mutex<Option<ColorRequest>>) {
    Row::new().show(ui, |ui, _| {
        GroupBox::new(tl!("Painting Cursors"), None).fill(false).show(ui, |ui, _| {
            let mut painting: String = draft.get(CURSOR_PAINTING).unwrap_or_else(|| "normalTip".into());
            cursor_preview(ui, painting_preview(draft), true);
            let before = painting.clone();
            RadioGroup::new(tl!("Painting Cursor"), Bind::bound(&mut painting)).show(ui, |ui, _| {
                Stack::new().show(ui, |ui, _| {
                    for (value, label, tooltip) in [
                        ("standard", tl!("Standard"), tl!("Painting tools show their tool icon as the pointer.")),
                        ("precise", tl!("Precise"), tl!("Painting tools show a crosshair as the pointer.")),
                        ("normalTip", tl!("Normal Brush Tip"), tl!("The brush outline marks where the brush paints at half strength.")),
                        ("fullSizeTip", tl!("Full Size Brush Tip"), tl!("The brush outline marks the whole area the brush covers.")),
                    ] {
                        Radio::new(value.to_string()).label(label).tooltip(tooltip).show(ui);
                    }
                });
            });
            if painting != before {
                draft.set(CURSOR_PAINTING, &painting);
            }
            brush_tip_outline_row(ui, draft);
            let enabled = matches!(painting.as_str(), "normalTip" | "fullSizeTip");
            let stored: bool = draft.get(CURSOR_CROSSHAIR).unwrap_or(false);
            let mut checked = stored || painting == "precise";
            Checkbox::new(Bind::bound(&mut checked))
                .label(tl!("Show Crosshair in Brush Tip"))
                .tooltip(tl!("Draws a crosshair at the center of the brush outline."))
                .enabled(enabled)
                .show(ui);
            if enabled && checked != stored {
                draft.set(CURSOR_CROSSHAIR, &checked);
            }
            // Only Crosshair and No Cursor grey each other out. An edited file can store both on: Only Crosshair
            // wins there as it does on the canvas, so No Cursor shows unchecked and greyed.
            let only: bool = draft.get(CURSOR_ONLY).unwrap_or(false);
            let hide = !only && draft.get::<bool>(CURSOR_HIDE).unwrap_or(false);
            let only_enabled = enabled && !hide;
            let mut checked = only;
            Checkbox::new(Bind::bound(&mut checked))
                .label(tl!("Show Only Crosshair While Painting"))
                .tooltip(tl!("Shows just a crosshair during a stroke, which keeps large brushes responsive."))
                .enabled(only_enabled)
                .show(ui);
            if only_enabled && checked != only {
                draft.set(CURSOR_ONLY, &checked);
                if !checked {
                    // Drops a stale No Cursor from an edited file, so unchecking does not bring it back on.
                    draft.set(CURSOR_HIDE, &false);
                }
            }
            let hide_enabled = !only;
            let mut checked = hide;
            Checkbox::new(Bind::bound(&mut checked))
                .label(tl!("No Cursor While Painting"))
                .tooltip(tl!("Hides the cursor during a stroke, which keeps large brushes responsive."))
                .enabled(hide_enabled)
                .show(ui);
            if hide_enabled && checked != hide {
                draft.set(CURSOR_HIDE, &checked);
            }
            // The leash and its colour apply under every painting cursor, and the swatch stays enabled while the
            // leash is off.
            let stored: bool = draft.get(CURSOR_LEASH).unwrap_or(false);
            let mut checked = stored;
            Checkbox::new(Bind::bound(&mut checked))
                .label(tl!("Show Brush Leash While Smoothing"))
                .tooltip(tl!("While smoothing makes the stroke trail behind the pointer, a line joins the stroke to the pointer."))
                .show(ui);
            if checked != stored {
                draft.set(CURSOR_LEASH, &checked);
            }
            let value: String = draft.get(CURSOR_LEASH_COLOR).unwrap_or_else(|| "#ff4aff".into());
            let color = craft::theme::Srgba::from_hex(&value).unwrap_or_else(|| craft::theme::Srgba::from(craft::theme::Rgba([255, 74, 255, 255])));
            Row::new().show(ui, |ui, _| {
                Text::new(tl!("Brush Leash Color:")).show(ui);
                let shown = Swatch::new(tl!("Brush Leash Color"), color)
                    .picker(CURSOR_LEASH_COLOR)
                    .tooltip(tl!("The color of the line that joins a smoothed stroke to the pointer."))
                    .show(ui);
                if let Some(request) = shown.pick_color {
                    *pending.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(request.title(tl!("Brush Leash Color")));
                }
            });
        });
        GroupBox::new(tl!("Other Cursors"), None).fill(false).show(ui, |ui, _| {
            let mut other: String = draft.get(CURSOR_OTHER).unwrap_or_else(|| "standard".into());
            cursor_preview(ui, other_preview(draft), false);
            let before = other.clone();
            RadioGroup::new(tl!("Other Cursor"), Bind::bound(&mut other)).show(ui, |ui, _| {
                Stack::new().show(ui, |ui, _| {
                    Radio::new("standard".to_string()).label(tl!("Standard")).tooltip(tl!("Other tools show their tool icon as the pointer.")).show(ui);
                    Radio::new("precise".to_string()).label(tl!("Precise")).tooltip(tl!("Other tools show a crosshair as the pointer.")).show(ui);
                });
            });
            if other != before {
                draft.set(CURSOR_OTHER, &other);
            }
        });
        GroupBox::new(tl!("Brush Preview"), None).fill(false).show(ui, |ui, _| {
            let value: String = draft.get(CURSOR_COLOR).unwrap_or_else(|| "#ff0000".into());
            let color = craft::theme::Srgba::from_hex(&value).unwrap_or_else(|| craft::theme::Srgba::from(craft::theme::Rgba([255, 0, 0, 255])));
            Row::new().show(ui, |ui, _| {
                Text::new(tl!("Color:")).show(ui);
                let shown = Swatch::new(tl!("Brush Preview Color"), color)
                    .picker(CURSOR_COLOR)
                    .tooltip(tl!("The color of the preview shown while you edit a brush."))
                    .show(ui);
                if let Some(request) = shown.pick_color {
                    *pending.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(request.title(tl!("Brush Preview Color")));
                }
            });
        });
    });
}

/// Brush Tip Outline: enabled under every Painting Cursors choice, as in the reference application, though only the
/// brush tip settings draw an outline.
fn brush_tip_outline_row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let stored: BrushTipOutlineWeight = draft.get(CURSOR_OUTLINE).unwrap_or_default();
    let mut weight = stored;
    let options = [
        Entry::new(BrushTipOutlineWeight::Thin, tl!("Thin").to_string()),
        Entry::new(BrushTipOutlineWeight::Normal, tl!("Normal").to_string()),
        Entry::new(BrushTipOutlineWeight::Bold, tl!("Bold").to_string()),
        Entry::new(BrushTipOutlineWeight::ExtraBold, tl!("Extra Bold").to_string()),
    ];
    let label = tl!("Brush Tip Outline");
    // The label goes above the dropdown: beside it, the row widens the group and squeezes the Brush Preview group.
    Field::new(label.to_string()).layout(FieldLayout::Above).show(ui, |ui, _| {
        Select::new(label.to_string(), Bind::bound(&mut weight), &options).tooltip(tl!("How thick the brush outline is drawn on the canvas.")).show(ui);
    });
    if weight != stored {
        draft.set(CURSOR_OUTLINE, &weight);
    }
}

// These previews read only the radio choice and (for rings) the stored centre-mark choice.
// Painting-time cursor suppression and leash settings do not describe a preset preview.
fn painting_preview(draft: &SettingsDraft) -> PaintedCursor {
    let painting: String = draft.get(CURSOR_PAINTING).unwrap_or_else(|| "normalTip".into());
    let centre: bool = draft.get(CURSOR_CROSSHAIR).unwrap_or(false);
    match painting.as_str() {
        "standard" => PaintedCursor::tool(crate::icons::tool_icon(crate::state::Tool::Brush), egui::vec2(12.0, 12.0), None),
        "precise" => PaintedCursor::PreciseCrosshair,
        "fullSizeTip" => PaintedCursor::circle(10.0).marked(centre, None),
        _ => PaintedCursor::circle(5.0).marked(centre, None),
    }
}

fn other_preview(draft: &SettingsDraft) -> PaintedCursor {
    if draft.get::<String>(CURSOR_OTHER).as_deref() == Some("precise") {
        PaintedCursor::Crosshair
    } else {
        // The shared canvas eyedropper uses this icon and hotspot, rather than the toolbar icon.
        PaintedCursor::tool(IconId::new("eyedropper"), egui::vec2(2.0, 22.0), None)
    }
}

fn preview_scale(scale: f32) -> f32 {
    // Bound this tiny image independently of an unusually large display scale.
    if scale.is_finite() { scale.clamp(0.5, 8.0) } else { 1.0 }
}

fn cursor_preview(ui: &mut egui::Ui, cursor: PaintedCursor, painting: bool) {
    let scale = preview_scale(ui.ctx().pixels_per_point());
    let bitmap = painted_image(&Env::of(ui), &cursor, scale);
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    (painting, scale.to_bits()).hash(&mut hash);
    if let Some(bitmap) = &bitmap {
        bitmap.size.hash(&mut hash);
        bitmap.hotspot.hash(&mut hash);
        bitmap.rgba.hash(&mut hash);
    }
    // Picture caches the result by content, including theme/direction-dependent cursor art.
    let image = || cursor_preview_image(bitmap.as_ref(), scale, painting);
    // Decorative within its named group: Picture uses a nonempty label as a tooltip.
    Picture::new("", hash.finish(), &image).id_salt(("cursor-preview", painting)).extent(PictureSize::DevicePixels).checker(false).show(ui);
}

/// Original procedural sample strokes, overlaid with the same rasterised PaintedCursor art as
/// the canvas. Nothing is copied from a reference image. Stroke colours are sample artwork data;
/// the cursor's colours and outline thickness belong to the shared theme/rasterizer.
fn cursor_preview_image(bitmap: Option<&CursorBitmap>, scale: f32, painting: bool) -> egui::ColorImage {
    let scale = preview_scale(scale);
    let (width, height) = ((65.0 * scale).round() as usize, (38.0 * scale).round() as usize);
    let mut image = egui::ColorImage::filled([width, height], egui::Color32::TRANSPARENT);
    let end = if painting { egui::pos2(46.0, 19.0) } else { egui::pos2(42.0, 22.0) };
    let points = [egui::pos2(7.0, 28.0), egui::pos2(25.0, 21.0), end];
    let color = if painting { [255, 0, 0] } else { [0, 255, 255] };
    for (i, pixel) in image.pixels.iter_mut().enumerate() {
        let point = egui::pos2((i % width) as f32 / scale, (i / width) as f32 / scale);
        let mut distance = f32::INFINITY;
        for pair in points.windows(2) {
            let [start, finish] = pair else { continue };
            let line = *finish - *start;
            let t = ((point - *start).dot(line) / line.length_sq()).clamp(0.0, 1.0);
            distance = distance.min(point.distance(*start + line * t));
        }
        let alpha = ((2.5 + 0.5 / scale - distance) * scale).clamp(0.0, 1.0);
        *pixel = egui::Color32::from_rgba_unmultiplied(color[0], color[1], color[2], (alpha * 255.0).round() as u8);
    }
    if let Some(bitmap) = bitmap.filter(|bitmap| bitmap.size[0] > 0 && bitmap.size[1] > 0) {
        let bw = usize::from(bitmap.size[0]);
        let count = bw * usize::from(bitmap.size[1]);
        let origin = [(end.x * scale).round() as i32 - i32::from(bitmap.hotspot[0]), (end.y * scale).round() as i32 - i32::from(bitmap.hotspot[1])];
        for (i, rgba) in bitmap.rgba.as_chunks::<4>().0.iter().take(count).enumerate() {
            let (x, y) = (origin[0] + (i % bw) as i32, origin[1] + (i / bw) as i32);
            let (Ok(x), Ok(y)) = (usize::try_from(x), usize::try_from(y)) else { continue };
            if x >= width || y >= height {
                continue;
            }
            if let Some(pixel) = image.pixels.get_mut(y * width + x) {
                *pixel = pixel.blend(egui::Color32::from_rgba_unmultiplied(rgba[0], rgba[1], rgba[2], rgba[3]));
            }
        }
    }
    image
}

#[cfg(test)]
#[path = "cursors_preview_tests.rs"]
mod cursors_preview_tests;

#[cfg(test)]
#[path = "cursors_page_layout_tests.rs"]
mod cursors_page_layout_tests;

#[cfg(test)]
mod raw_resolution_alert_tests;

#[cfg(test)]
#[path = "recent_fonts_range_tests.rs"]
mod recent_fonts_range_tests;
