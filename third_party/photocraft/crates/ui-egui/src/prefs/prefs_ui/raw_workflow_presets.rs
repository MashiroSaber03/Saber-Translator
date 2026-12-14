//! RAW Defaults › Preset: the workflow presets above the workflow settings, and the New Workflow Preset prompt that
//! names one (#17777). Choosing or saving a preset edits the window's draft only, so nothing is written before Apply
//! or OK; automation does the same with `prefs.set` on `rawDefaults.workflowPresets`, `rawDefaults.workflowPreset` and
//! the settings.

use craft::ui::contract::{Bind, Entry, Props as _, Show as _, ShowContainer as _};
use craft::ui::form::Field;
use craft::ui::patterns::form_dialogs::FormDialog;
use craft::ui::patterns::preferences::SettingsDraft;
use craft::ui::pickers::Select;
use craft::ui::text::TextField;
use photocraft_engine::prefs::{RawDefaults, RawWorkflowPreset};

/// The row's key: the chosen preset's name, empty for Custom.
pub(in super::super) const WORKFLOW_PRESET: &str = "rawDefaults.workflowPreset";
/// The saved presets, a hidden setting the row edits.
pub(in super::super) const WORKFLOW_PRESETS: &str = "rawDefaults.workflowPresets";

/// What the Preset select offers.
#[derive(Clone, Debug, PartialEq)]
enum Pick {
    Custom,
    Preset(String),
    New,
}

/// The name prompt's state while the window is open: whether it shows, and the name typed so far.
#[derive(Clone, Default)]
struct Prompt {
    open: bool,
    name: String,
}

/// Forgets an unfinished name prompt. Preferences can close while the prompt is open (automation closes it without
/// the prompt's Cancel), so a newly opened window calls this to start without the prompt or its typed name.
pub(in super::super) fn forget_prompt(ctx: &egui::Context) {
    ctx.data_mut(|d| d.remove_temp::<Prompt>(prompt_id()));
}

fn prompt_id() -> egui::Id {
    egui::Id::unique("photocraft.preferences.raw-workflow-preset-prompt")
}

/// The workflow settings of `raw` under `name`.
pub(crate) fn workflow_of(raw: &RawDefaults, name: &str) -> RawWorkflowPreset {
    RawWorkflowPreset {
        name: name.to_owned(),
        color_space: raw.color_space.clone(),
        bit_depth: raw.bit_depth,
        resolution: raw.resolution,
        sharpen_for: raw.sharpen_for,
        sharpen_amount: raw.sharpen_amount,
        open_as_smart_object: raw.open_as_smart_object,
    }
}

/// The preset the row shows: the one chosen last, while the settings still equal it. Any other state is Custom.
pub(crate) fn shown(raw: &RawDefaults) -> Option<&RawWorkflowPreset> {
    if raw.workflow_preset.is_empty() {
        return None;
    }
    raw.workflow_presets.iter().find(|p| p.name == raw.workflow_preset && **p == workflow_of(raw, &p.name))
}

/// Stores the current settings as the preset `name`, replacing a preset of that name, and chooses it.
pub(crate) fn save(raw: &mut RawDefaults, name: &str) {
    let preset = workflow_of(raw, name);
    match raw.workflow_presets.iter_mut().find(|p| p.name == name) {
        Some(existing) => *existing = preset,
        None => raw.workflow_presets.push(preset),
    }
    raw.workflow_preset = name.to_owned();
}

/// Fills the settings from the preset `name` and chooses it; `false` when there is none of that name.
pub(crate) fn choose(raw: &mut RawDefaults, name: &str) -> bool {
    let Some(p) = raw.workflow_presets.iter().find(|p| p.name == name).cloned() else { return false };
    raw.color_space = p.color_space;
    raw.bit_depth = p.bit_depth;
    raw.resolution = p.resolution;
    raw.sharpen_for = p.sharpen_for;
    raw.sharpen_amount = p.sharpen_amount;
    raw.open_as_smart_object = p.open_as_smart_object;
    raw.workflow_preset = p.name;
    true
}

/// The name the prompt suggests: "Untitled-1", or the first numbered one no preset has.
pub(crate) fn untitled(raw: &RawDefaults) -> String {
    let base = tl!("Untitled");
    (1..).map(|n| format!("{base}-{n}")).find(|name| !raw.workflow_presets.iter().any(|p| &p.name == name)).unwrap_or_default()
}

/// Writes the RAW Defaults of `next` that differ from `before` into the draft, key by key as the other rows do.
fn write(draft: &mut SettingsDraft, before: &RawDefaults, next: &RawDefaults) {
    fn put<T: serde::Serialize + PartialEq>(draft: &mut SettingsDraft, key: &str, before: &T, next: &T) {
        if before != next {
            draft.set(key, next);
        }
    }
    put(draft, "rawDefaults.colorSpace", &before.color_space, &next.color_space);
    put(draft, "rawDefaults.bitDepth", &before.bit_depth, &next.bit_depth);
    put(draft, "rawDefaults.resolution", &before.resolution, &next.resolution);
    put(draft, "rawDefaults.sharpenFor", &before.sharpen_for, &next.sharpen_for);
    put(draft, "rawDefaults.sharpenAmount", &before.sharpen_amount, &next.sharpen_amount);
    put(draft, "rawDefaults.openAsSmartObject", &before.open_as_smart_object, &next.open_as_smart_object);
    put(draft, WORKFLOW_PRESETS, &before.workflow_presets, &next.workflow_presets);
    put(draft, WORKFLOW_PRESET, &before.workflow_preset, &next.workflow_preset);
}

/// The Preset row and, while it is open, the New Workflow Preset prompt.
pub(in super::super) fn row(ui: &mut egui::Ui, draft: &mut SettingsDraft) {
    let raw: RawDefaults = draft.get("rawDefaults").unwrap_or_default();
    let current = shown(&raw).map_or(Pick::Custom, |p| Pick::Preset(p.name.clone()));
    let mut choices = vec![Entry::new(Pick::Custom, tl!("Custom").to_string()), Entry::separator()];
    if !raw.workflow_presets.is_empty() {
        choices.extend(raw.workflow_presets.iter().map(|p| Entry::new(Pick::Preset(p.name.clone()), p.name.clone())));
        choices.push(Entry::separator());
    }
    choices.push(Entry::new(Pick::New, tl!("New Workflow Preset…").to_string()));
    let mut picked = current.clone();
    let label = tl!("Preset");
    Field::new(label.to_string()).id_salt(WORKFLOW_PRESET).show(ui, |ui, _| {
        Select::new(label.to_string(), Bind::bound(&mut picked), &choices).id_salt(WORKFLOW_PRESET).show(ui);
    });

    let mut prompt: Prompt = ui.data(|d| d.get_temp(prompt_id())).unwrap_or_default();
    let mut next = raw.clone();
    if picked != current {
        match &picked {
            Pick::Custom => next.workflow_preset.clear(),
            Pick::Preset(name) => {
                choose(&mut next, name);
            }
            Pick::New => prompt = Prompt { open: true, name: untitled(&raw) },
        }
    }
    if prompt.open {
        let shown = FormDialog::new(tl!("New Workflow Preset").to_string(), Bind::bound(&mut prompt.name))
            .opened(Bind::bound(&mut prompt.open))
            .alt_resets(false)
            .show(ui, |ui, _, name| {
                let label = tl!("Name:");
                Field::new(label.to_string()).show(ui, |ui, _| {
                    TextField::new(label.to_string(), Bind::bound(name)).width_chars(24).select_on_focus().show(ui);
                });
                !name.trim().is_empty()
            });
        if let Some(name) = shown.accepted {
            save(&mut next, name.trim());
        }
    }
    ui.data_mut(|d| d.insert_temp(prompt_id(), prompt));
    write(draft, &raw, &next);
}
