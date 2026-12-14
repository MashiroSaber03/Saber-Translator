//! Preset panels: Window › Gradients, Patterns, Styles, Shapes, Tool Presets and Clone Source.
//!
//! Photoshop keeps presets in named groups (folders) that the panels show as thumbnail grids or
//! lists. The engine owns that data so every frontend (GUI, CLI, MCP) sees and edits the same
//! sets through `<kind>.presets.*` commands:
//!
//! - gradients ([`gradients`]): colour + transparency stops; the selected one drives the
//!   Gradient tool (`paint.gradient` without `colors`) and Gradient Fill layers;
//! - patterns ([`patterns`]): groups over the existing pattern library (`pattern.*`);
//! - styles ([`styles`]): layer effects (plus optional blending) applied to the selected layers;
//! - shapes ([`shapes`]): vector shapes for the Custom Shape tool, placed as shape layers;
//! - tool presets ([`tools`]): a tool plus its options (opaque JSON the shell fills in);
//! - clone sources ([`clone_source`]): five source slots with offset, scale, rotation and flip
//!   that `paint.cloneStamp` / `paint.healingBrush` follow;
//! - swatches ([`swatches`]): named colours in their own colour model (commands in
//!   `crate::swatch_cmds`, `.aco`/`.ase` import and export).
//! - curve presets ([`curves`]): the Curves dialog's gear menu (`curves.presets.*`), one file per
//!   preset in our own `.pcrv` format.
//!
//! The built-in groups are our own (clean-room): colours, styles and shapes were designed here,
//! not copied from Photoshop's presets. User edits persist with the preferences document: see
//! [`PresetState::to_json`] (saved under `"presets"` by [`SavedPrefsExt::prefs_to_json`](crate::prefs::SavedPrefsExt::prefs_to_json)).

pub mod clone_source;
pub mod curves;
pub mod gradients;
pub mod patterns;
pub mod shapes;
pub mod styles;
pub mod swatches;
pub mod tools;

#[cfg(test)]
mod curves_preset_file_tests;
#[cfg(test)]
#[path = "presets_pattern_selection_persist_tests.rs"]
mod pattern_selection_persist_tests;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use craft_tracked::Tracked;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

/// A named folder of presets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, craft_ui_macros::PlainData)]
pub struct Group<T> {
    pub name: String,
    pub items: Vec<T>,
}

impl<T> Group<T> {
    pub fn new(name: &str, items: Vec<T>) -> Self {
        Group { name: name.into(), items }
    }
}

/// Anything with a display name (presets, pattern references).
pub trait Named {
    fn name(&self) -> &str;
    fn set_name(&mut self, n: String);
}

impl Named for String {
    fn name(&self) -> &str {
        self
    }
    fn set_name(&mut self, n: String) {
        *self = n;
    }
}

/// All preset sets plus the panel state the engine needs.
#[derive(Clone, Debug, craft_ui_macros::PlainData)]
pub struct PresetState {
    pub gradients: Vec<Group<gradients::GradientPreset>>,
    /// The Gradient tool's current gradient (Gradients panel selection / gradient picker).
    pub gradient: gradients::GradientPreset,
    pub styles: Vec<Group<styles::StylePreset>>,
    /// Product presets supplied by the host. They are never saved in user preferences.
    pub bundled_styles: &'static [Group<styles::StylePreset>],
    pub shapes: Vec<Group<shapes::ShapePreset>>,
    /// Pattern groups: pattern names per folder (patterns themselves live in the library).
    pub pattern_groups: Vec<Group<String>>,
    /// The pattern the Patterns panel selected (Fill, Pattern fill layers default to it).
    pub pattern: Option<String>,
    pub tool_presets: Vec<tools::ToolPreset>,
    /// File › New: named snapshots, separate from the name of the document being created.
    pub documents: Vec<crate::document_preset_cmds::DocumentPreset>,
    /// File › New › Recent: the settings of documents recently created there, newest first.
    pub recent_documents: Vec<crate::document_preset_cmds::DocumentSettings>,
    /// File › Export › Export As: named export configurations.
    pub export_presets: Vec<crate::export_preset_cmds::ExportPreset>,
    pub clone: clone_source::CloneSources,
    /// The user defaults "Make Default" in the Layer Style dialog saves
    /// (effect kind → param set); "Reset to Default" restores them.
    #[plain_data(assume = "JSON values: plain data")]
    pub layer_defaults: BTreeMap<String, Value>,
    /// Swatches panel library.
    #[plain_data(assume = "craft-color-ui swatch groups: plain values and strings")]
    pub swatches: Vec<swatches::SwatchGroup>,
    /// The user contour library of the Layer Style dialog (`layer.layerStyle.contours.*`).
    pub contours: Vec<photocraft_doc::Contour>,
    /// The curve presets the Curves dialog saved or loaded (`curves.presets.*`, #14379).
    pub curves_presets: Vec<curves::CurvePreset>,
    /// The curve preset the Curves dialog has selected; `None` is the Default curve.
    pub curves_preset: Option<String>,
}

impl Default for PresetState {
    fn default() -> Self {
        PresetState {
            gradients: gradients::builtin(),
            gradient: gradients::GradientPreset::foreground_to_background(),
            styles: styles::builtin(),
            bundled_styles: &[],
            shapes: shapes::builtin(),
            pattern_groups: patterns::builtin_groups(),
            pattern: None,
            tool_presets: tools::builtin(),
            documents: Vec::new(),
            recent_documents: Vec::new(),
            export_presets: Vec::new(),
            clone: Default::default(),
            layer_defaults: BTreeMap::new(),
            swatches: craft::color_ui::palette::default_swatches(),
            contours: Vec::new(),
            curves_presets: Vec::new(),
            curves_preset: None,
        }
    }
}

/// What persists (user-visible preset sets, not transient panel state).
#[derive(Serialize, Deserialize)]
struct Persisted {
    #[serde(default)]
    gradients: Option<Vec<Group<gradients::GradientPreset>>>,
    #[serde(default)]
    gradient: Option<gradients::GradientPreset>,
    #[serde(default)]
    styles: Option<Vec<Group<styles::StylePreset>>>,
    #[serde(default)]
    shapes: Option<Vec<Group<shapes::ShapePreset>>>,
    #[serde(default)]
    pattern_groups: Option<Vec<Group<String>>>,
    #[serde(default)]
    pattern: Option<String>,
    // Read entry by entry (`tools::load`): a bad entry must not discard the rest.
    #[serde(default)]
    tool_presets: Option<Value>,
    // Read this set independently: a bad entry must not discard the other preset kinds.
    #[serde(default)]
    documents: Option<Value>,
    #[serde(default)]
    recent_documents: Option<Value>,
    #[serde(default)]
    export_presets: Option<Value>,
    #[serde(default)]
    custom_shapes: Option<Vec<crate::edit_menu_cmds::CustomShape>>,
    #[serde(default)]
    layer_defaults: Option<BTreeMap<String, Value>>,
    swatches: Option<Vec<swatches::SwatchGroup>>,
    // Read entry by entry: a bad contour must not discard the other presets.
    #[serde(default)]
    contours: Option<Value>,
    // Read entry by entry: a bad curve preset must not discard the other presets.
    #[serde(default)]
    curves_presets: Option<Value>,
    /// The selected preset as the file has it, kept as a value: a name selects that preset, `null`
    /// (which is what saving with none selected writes) selects the Default curve, and no key at all
    /// leaves the session's choice alone.
    #[serde(default)]
    curves_preset: Option<Value>,
}

/// The libraries a new session starts with, built once: [`PresetState::to_saved_json`] compares
/// against them.
struct BuiltinLibraries {
    gradients: Vec<Group<gradients::GradientPreset>>,
    styles: Vec<Group<styles::StylePreset>>,
    shapes: Vec<Group<shapes::ShapePreset>>,
    pattern_groups: Vec<Group<String>>,
    tool_presets: Vec<tools::ToolPreset>,
    swatches: Vec<swatches::SwatchGroup>,
}

fn builtin_libraries() -> &'static BuiltinLibraries {
    static BUILTIN: std::sync::LazyLock<BuiltinLibraries> = std::sync::LazyLock::new(|| {
        let d = PresetState::default();
        BuiltinLibraries {
            gradients: d.gradients,
            styles: d.styles,
            shapes: d.shapes,
            pattern_groups: d.pattern_groups,
            tool_presets: d.tool_presets,
            swatches: d.swatches,
        }
    });
    &BUILTIN
}

impl PresetState {
    pub fn style_groups(&self) -> impl Iterator<Item = (bool, &Group<styles::StylePreset>)> {
        self.styles.iter().map(|group| (false, group)).chain(self.bundled_styles.iter().map(|group| (true, group)))
    }

    /// JSON of every preset set (`"presets"` key of `prefs.get`; copying presets between sessions).
    pub fn to_json(&self, s: &Session) -> Value {
        self.persisted(s, false)
    }

    /// [`Self::to_json`] for the settings file: a library equal to the set a new session starts
    /// with is left out, and [`PresetsExt::load_saved_presets_json`] gives that set for it (#20819).
    /// The built-in shapes, gradients and styles alone were about 97 KB of a fresh `config.toml`,
    /// which every launch reads twice.
    pub fn to_saved_json(&self, s: &Session) -> Value {
        self.persisted(s, true)
    }

    fn persisted(&self, s: &Session, leave_out_builtin: bool) -> Value {
        let builtin = leave_out_builtin.then(builtin_libraries);
        // A library to write: always, or (for the settings file) when it isn't the built-in set.
        fn keep<T: PartialEq + Clone>(set: &T, builtin: Option<&T>) -> Option<T> {
            (builtin != Some(set)).then(|| set.clone())
        }
        let p = Persisted {
            gradients: keep(&self.gradients, builtin.map(|b| &b.gradients)),
            gradient: Some(self.gradient.clone()),
            styles: keep(&self.styles, builtin.map(|b| &b.styles)),
            shapes: keep(&self.shapes, builtin.map(|b| &b.shapes)),
            pattern_groups: keep(&self.pattern_groups, builtin.map(|b| &b.pattern_groups)),
            pattern: self.pattern.clone(),
            tool_presets: keep(&self.tool_presets, builtin.map(|b| &b.tool_presets)).map(|t| json!(t)),
            documents: Some(json!(self.documents)),
            recent_documents: Some(json!(self.recent_documents)),
            export_presets: Some(json!(self.export_presets)),
            custom_shapes: Some(s.edit_state.custom_shapes.clone()),
            layer_defaults: Some(self.layer_defaults.clone()),
            swatches: keep(&self.swatches, builtin.map(|b| &b.swatches)),
            contours: Some(crate::contour_lib_cmds::to_json(&self.contours)),
            curves_presets: Some(curves::to_json(&self.curves_presets)),
            curves_preset: self.curves_preset.clone().map(Value::String),
        };
        serde_json::to_value(p).unwrap_or(Value::Null)
    }
}

/// The session's presets: its [`PresetState`] (a session slot of this module) and restoring them.
pub trait PresetsExt {
    /// Window › Gradients, Patterns (groups), Styles, Shapes, Tool Presets and Clone Source, with
    /// the revision every change moves (UIs key thumbnail caches on it).
    fn presets(&self) -> &Tracked<PresetState>;
    /// The presets, to change them.
    fn presets_mut(&mut self) -> &mut Tracked<PresetState>;
    /// Restore presets saved by [`PresetState::to_json`]. Missing or malformed sets keep their
    /// defaults (presets are never worth refusing to start over). Each set loads on its own: the
    /// shell writes back only the keys that changed, so one damaged set would otherwise discard
    /// every other set, saved document presets included, at each launch (#5602).
    fn load_presets_json(&mut self, v: Value);
    /// Restore the presets of the settings file, written by [`PresetState::to_saved_json`]:
    /// [`Self::load_presets_json`], except that a library the file leaves out is the built-in set,
    /// whatever the session held (another instance reset it, say).
    fn load_saved_presets_json(&mut self, v: Value);
}

impl PresetsExt for Session {
    fn presets(&self) -> &Tracked<PresetState> {
        self.slot_or_default::<Tracked<PresetState>>()
    }
    fn presets_mut(&mut self) -> &mut Tracked<PresetState> {
        self.slot_or_default_mut::<Tracked<PresetState>>()
    }
    fn load_saved_presets_json(&mut self, v: Value) {
        let b = builtin_libraries();
        let st = &mut **self.presets_mut();
        st.gradients = b.gradients.clone();
        st.styles = b.styles.clone();
        st.shapes = b.shapes.clone();
        st.pattern_groups = b.pattern_groups.clone();
        st.tool_presets = b.tool_presets.clone();
        st.swatches = b.swatches.clone();
        // The file can't hold the null that selects the Default curve: no key selects it here.
        st.curves_preset = None;
        self.load_presets_json(v);
    }
    fn load_presets_json(&mut self, v: Value) {
        let Value::Object(mut m) = v else { return };
        fn take<T: serde::de::DeserializeOwned>(m: &mut serde_json::Map<String, Value>, key: &str) -> Option<T> {
            m.remove(key).filter(|v| !v.is_null()).and_then(|v| serde_json::from_value(v).ok())
        }
        let p = Persisted {
            gradients: take(&mut m, "gradients"),
            gradient: take(&mut m, "gradient"),
            styles: take(&mut m, "styles"),
            shapes: take(&mut m, "shapes"),
            pattern_groups: take(&mut m, "pattern_groups"),
            pattern: take(&mut m, "pattern"),
            tool_presets: take(&mut m, "tool_presets"),
            documents: take(&mut m, "documents"),
            recent_documents: take(&mut m, "recent_documents"),
            export_presets: take(&mut m, "export_presets"),
            custom_shapes: take(&mut m, "custom_shapes"),
            layer_defaults: take(&mut m, "layer_defaults"),
            swatches: {
                if let Some(saved) = m.get_mut("swatches") {
                    swatches::upgrade_saved(saved);
                }
                take(&mut m, "swatches")
            },
            contours: take(&mut m, "contours"),
            curves_presets: take(&mut m, "curves_presets"),
            // Read as it stands, null included: the difference between a null and no key at all is
            // the difference between "no preset is selected" and "this file says nothing".
            curves_preset: m.remove("curves_preset"),
        };
        if let Some(c) = p.custom_shapes {
            self.edit_state.custom_shapes = c;
        }
        let st = &mut **self.presets_mut();
        if let Some(g) = p.gradient {
            st.gradient = g;
        }
        let saved_current = st.gradient.clone();
        if let Some(g) = p.gradients {
            st.gradients = g;
            // Older imports could contain duplicate names, which alias panel selections.
            // Reserve all original names so a duplicate cannot steal a later preset's name.
            // Lookup is case-sensitive: Foo and FOO are already independently addressable.
            let mut reserved: std::collections::HashSet<String> =
                st.gradients.iter().flat_map(|group| group.items.iter().map(|item| item.name.clone())).collect();
            let mut seen = std::collections::HashSet::new();
            let mut next = std::collections::HashMap::<String, usize>::new();
            for group in &mut st.gradients {
                for item in &mut group.items {
                    if seen.insert(item.name.clone()) {
                        continue;
                    }
                    let suffix = next.entry(item.name.clone()).or_insert(2);
                    loop {
                        let candidate = format!("{} {}", item.name, suffix);
                        *suffix = suffix.saturating_add(1);
                        if reserved.insert(candidate.clone()) {
                            if *item == saved_current {
                                st.gradient.name = candidate.clone();
                            }
                            item.name = candidate;
                            break;
                        }
                    }
                }
            }
        }
        if let Some(g) = p.styles {
            st.styles = g;
        }
        if let Some(g) = p.shapes {
            st.shapes = g;
        }
        if let Some(g) = p.pattern_groups {
            st.pattern_groups = g;
        }
        if let Some(id) = p.pattern {
            st.pattern = Some(id);
        }
        if let Some(t) = p.tool_presets {
            st.tool_presets = tools::load(t);
        }
        if let Some(d) = p.documents {
            st.documents = crate::document_preset_cmds::load(d);
        }
        if let Some(r) = p.recent_documents {
            st.recent_documents = crate::document_preset_cmds::load_recent(r);
        }
        if let Some(e) = p.export_presets {
            st.export_presets = crate::export_preset_cmds::load(e);
        }
        if let Some(d) = p.layer_defaults {
            st.layer_defaults = d;
        }
        if let Some(mut g) = p.swatches {
            // A hand-edited preferences file can't make the library unbounded.
            crate::swatch_cmds::cap_library(&mut g);
            st.swatches = g;
        }
        if let Some(c) = p.contours.filter(Value::is_array) {
            st.contours = crate::contour_lib_cmds::from_json(&c);
        }
        if let Some(c) = p.curves_presets.filter(Value::is_array) {
            st.curves_presets = curves::from_json(&c);
        }
        // The selection is read three ways, because the file says three things: a name selects that
        // preset, an explicit null (what saving with the Default curve writes) clears the selection,
        // and no key at all leaves the session alone. Either way a selection only means something
        // while that preset is in the list the same file just loaded: a hand-edited file, or a list
        // read entry by entry that dropped it, must not leave Delete aimed at a preset that is gone.
        if let Some(given) = p.curves_preset {
            let listed = matches!(&given, Value::String(name) if st.curves_presets.iter().any(|preset| &preset.name == name));
            st.curves_preset = match given {
                Value::String(name) if listed => Some(name),
                _ => None,
            };
        }
        if st.curves_preset.as_ref().is_some_and(|name| !st.curves_presets.iter().any(|preset| &preset.name == name)) {
            st.curves_preset = None;
        }
    }
}

/// Record a preset change: moves the presets' revision and marks the preferences document dirty
/// so the shell persists it.
pub(crate) fn presets_changed(s: &mut Session) {
    s.presets_mut().edit(|_| ());
    s.prefs.edit(|_| ());
}

// ------------------------------------------------------------------ shared helpers

pub(crate) fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

pub(crate) fn always(_: &Session) -> std::result::Result<(), String> {
    Ok(())
}

pub(crate) fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document open".into())
}

pub(crate) fn has_layer(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    d.active_layer.filter(|id| d.doc.layer(*id).is_some()).map(|_| ()).ok_or_else(|| "no active layer".into())
}

pub(crate) fn str_param<'a>(p: &'a Value, k: &str) -> Option<&'a str> {
    p.get(k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
}

pub(crate) fn req_str<'a>(p: &'a Value, k: &str, cmd: &str) -> Result<&'a str> {
    str_param(p, k).ok_or_else(|| bad(cmd, format!("missing `{k}`")))
}

/// Locate a preset by name (optionally within `group`): (group index, item index).
pub(crate) fn find<T: Named>(groups: &[Group<T>], name: &str, group: Option<&str>) -> Option<(usize, usize)> {
    find_in(groups.iter().map(|g| (g.name.as_str(), g.items.iter().map(|i| i.name()))), name, group)
}

/// [`find`] over any list of `(group name, item names)`: the one lookup rule, for libraries whose
/// groups are not a [`Group`].
pub(crate) fn find_in<'a, I: IntoIterator<Item = &'a str>>(
    groups: impl IntoIterator<Item = (&'a str, I)>,
    name: &str,
    group: Option<&str>,
) -> Option<(usize, usize)> {
    groups
        .into_iter()
        .enumerate()
        .filter(|(_, (g, _))| group.is_none_or(|n| *g == n))
        .find_map(|(gi, (_, items))| items.into_iter().position(|i| i == name).map(|ii| (gi, ii)))
}

/// `base`, or `base {first}`, `base {first + 1}`… the first of them `taken` does not claim.
fn numbered_name(base: &str, first: usize, taken: impl Fn(&str) -> bool) -> String {
    if !taken(base) {
        return base.to_string();
    }
    (first..).map(|i| format!("{base} {i}")).find(|n| !taken(n)).unwrap_or_else(|| base.to_string())
}

/// A preset name unique under `taken`: `base`, `base 2`, `base 3`…
pub(crate) fn unique_name_by(base: &str, taken: impl Fn(&str) -> bool) -> String {
    numbered_name(base, 2, taken)
}

/// A group name unique under `taken`: `base`, `base 1`, `base 2`…
pub(crate) fn unique_group(base: &str, taken: impl Fn(&str) -> bool) -> String {
    numbered_name(base, 1, taken)
}

/// `base`, or `base 2`, `base 3`… so names stay unique across all groups (Photoshop allows
/// duplicates, but agents address presets by name).
pub(crate) fn unique_name<T: Named>(groups: &[Group<T>], base: &str) -> String {
    unique_name_by(base, |n| groups.iter().any(|g| g.items.iter().any(|i| i.name() == n)))
}

/// Index of `group` (created at the end when missing), or the first group (created as
/// "Presets" when there is none).
pub(crate) fn group_index<T>(groups: &mut Vec<Group<T>>, group: Option<&str>) -> usize {
    match group {
        Some(n) => groups.iter().position(|g| g.name == n).unwrap_or_else(|| {
            groups.push(Group::new(n, Vec::new()));
            groups.len() - 1
        }),
        None => {
            if groups.is_empty() {
                groups.push(Group::new("Presets", Vec::new()));
            }
            0
        }
    }
}

/// Generic group/item edits shared by every preset kind: `rename`, `delete`, `move`,
/// `newGroup`, `renameGroup`, `deleteGroup`.
pub(crate) fn edit_groups<T: Named>(groups: &mut Vec<Group<T>>, action: &str, p: &Value, cmd: &str) -> Result<Value> {
    let group = str_param(p, "group");
    match action {
        "rename" => {
            let name = req_str(p, "preset", cmd)?;
            let to = req_str(p, "name", cmd)?.to_string();
            let (gi, ii) = find(groups, name, group).ok_or_else(|| bad(cmd, format!("no preset \"{name}\"")))?;
            if name != to && find(groups, &to, None).is_some() {
                return Err(bad(cmd, format!("a preset named \"{to}\" already exists")));
            }
            groups[gi].items[ii].set_name(to.clone());
            Ok(json!({"name": to}))
        }
        "delete" => {
            let names: Vec<String> = match p.get("preset") {
                Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(str::to_string).collect(),
                _ => vec![req_str(p, "preset", cmd)?.to_string()],
            };
            // All or nothing: a missing name deletes none of the others.
            if let Some(name) = names.iter().find(|n| find(groups, n, group).is_none()) {
                return Err(bad(cmd, format!("no preset \"{name}\"")));
            }
            let mut names = names;
            names.sort();
            names.dedup();
            for name in &names {
                if let Some((gi, ii)) = find(groups, name, group)
                    && let Some(g) = groups.get_mut(gi)
                    && ii < g.items.len()
                {
                    g.items.remove(ii);
                }
            }
            Ok(json!({"deleted": names.len()}))
        }
        "move" => {
            let name = req_str(p, "preset", cmd)?;
            let to = req_str(p, "to", cmd)?;
            let (gi, ii) = find(groups, name, group).ok_or_else(|| bad(cmd, format!("no preset \"{name}\"")))?;
            let item = groups[gi].items.remove(ii);
            let ti = group_index(groups, Some(to));
            let at = p.get("index").and_then(Value::as_u64).map_or(groups[ti].items.len(), |i| (i as usize).min(groups[ti].items.len()));
            groups[ti].items.insert(at, item);
            Ok(json!({"group": to}))
        }
        "newGroup" => {
            let base = str_param(p, "name").unwrap_or("Group");
            let taken = |n: &str| groups.iter().any(|g| g.name == n);
            let name = if taken(base) { (1..).map(|i| format!("{base} {i}")).find(|n| !taken(n)).unwrap_or_default() } else { base.to_string() };
            groups.push(Group::new(&name, Vec::new()));
            Ok(json!({"group": name}))
        }
        "renameGroup" => {
            let g = req_str(p, "group", cmd)?;
            let to = req_str(p, "name", cmd)?.to_string();
            let i = groups.iter().position(|x| x.name == g).ok_or_else(|| bad(cmd, format!("no group \"{g}\"")))?;
            if g != to && groups.iter().any(|x| x.name == to) {
                return Err(bad(cmd, format!("a group named \"{to}\" already exists")));
            }
            groups[i].name = to.clone();
            Ok(json!({"group": to}))
        }
        "deleteGroup" => {
            let g = req_str(p, "group", cmd)?;
            let i = groups.iter().position(|x| x.name == g).ok_or_else(|| bad(cmd, format!("no group \"{g}\"")))?;
            let removed = groups.remove(i);
            Ok(json!({"group": g, "deleted": removed.items.len()}))
        }
        _ => Err(bad(cmd, format!("unknown action {action}"))),
    }
}

/// Params doc for the generic group commands.
pub(crate) const GROUP_EDIT_PARAMS: &str = r##"{"action":"rename|delete|move|newGroup|renameGroup|deleteGroup","preset":name|[names] (rename/delete/move),"group":name? (narrows the lookup; the group for renameGroup/deleteGroup),"name":str (rename: new name; newGroup/renameGroup: group name),"to":group (move),"index":n? (move)}"##;

/// Every preset-panel command.
pub fn specs() -> Vec<CommandSpec> {
    let mut v = gradients::specs();
    v.extend(patterns::specs());
    v.extend(styles::specs());
    v.extend(shapes::specs());
    v.extend(tools::specs());
    v.extend(clone_source::specs());
    v.extend(curves::specs());
    v
}

/// Run another command's implementation from inside a preset command (checks `enabled`, but
/// doesn't journal it: the outer command is what an action replays).
pub(crate) fn call(s: &mut Session, id: &str, p: Value) -> Result<Value> {
    let spec = crate::registry::spec(id)?;
    (spec.enabled)(s).map_err(|why| EngineError::Disabled(id.to_string(), why))?;
    // A nested command answers to the session's authorization hook like a direct call.
    if let Some(gate) = s.authorize {
        gate(id, &p)?;
    }
    (spec.run)(s, &p)
}
