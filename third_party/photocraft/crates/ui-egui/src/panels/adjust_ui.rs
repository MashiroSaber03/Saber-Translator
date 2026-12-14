//! Properties-panel editor for the Color Lookup adjustment layer.
//!
//! It commits through `layer.setAdjustment` (which merges the params into the current values) on
//! every change, since its table isn't in the params. The other kinds, Selective Color included,
//! are edited by `adjust_editors`.

use std::path::PathBuf;

use craft::behavior::EditEvent;
// PLAN: `craft::cms` needs the umbrella's `cms` feature in crates/ui-egui/Cargo.toml (not in this set).
use craft::cms::lutfile::{LutError, LutFile, write_cube};
use craft::color_ui::ui::{LutChoice, LutPicker};
use craft::host::{PickRequest, Picked};
use craft::ui::choice::{Checkbox, Radio, RadioGroup};
use craft::ui::contract::{Bind, Entry, Props as _, Show, ShowContainer};
use craft::ui::pickers::Select;
use photocraft_doc::{Adjustment, LayerId};
use serde_json::{Value, json};

use crate::PhotocraftApp;

/// The choice a built-in look id stands for; `none` is no LUT.
fn builtin_choice(id: &str) -> LutChoice {
    photocraft_engine::adjust_cmds::LOOKS.iter().find(|(known, _)| *known == id).map_or(LutChoice::None, |(known, _)| LutChoice::Builtin(known))
}

/// The picker's choice for a Color Lookup layer: none, a built-in look by its title, else the LUT the layer
/// holds (the picker shows it as its folder row when the folder has a file of that name).
fn choice_of(adj: &Adjustment) -> LutChoice {
    let Adjustment::ColorLookup { name, lut, size, .. } = adj else { return LutChoice::None };
    if lut.is_none() {
        return LutChoice::None;
    }
    match photocraft_engine::adjust_cmds::LOOKS.iter().find(|(_, title)| title == name) {
        Some((id, _)) => LutChoice::Builtin(id),
        None => LutChoice::loaded(name.clone(), *size as usize),
    }
}

/// `layer.setAdjustment` params for a picked choice: a folder file is read and embedded like Load 3D LUT…
/// does. `None` for the LUT the layer already holds, which is no pick.
fn params_of(choice: &LutChoice) -> Option<Value> {
    match choice {
        LutChoice::None => Some(json!({"lut": "none"})),
        LutChoice::Builtin(id) => Some(json!({"lut": id})),
        LutChoice::Folder(path) => Some(json!({"file": path.to_string_lossy()})),
        _ => None,
    }
}

/// The built-in look a wheel or arrow step proposes, for the live preview; the picker steps over those only.
fn preview_id(choice: &LutChoice) -> Option<&str> {
    match choice {
        LutChoice::None => Some("none"),
        LutChoice::Builtin(id) => Some(id),
        _ => None,
    }
}

/// Runs `params` on the layer and ends the preview. Errors (an unreadable LUT file) land in the status bar.
fn set_adjustment(app: &mut PhotocraftApp, layer: LayerId, mut params: Value) {
    params["layer"] = json!(layer.0);
    if let Err(e) = app.run("layer.setAdjustment", params) {
        app.ui.status = e;
        app.ui.status_error = true;
    }
    app.live_adjust = None;
}

/// Embeds the LUT Load 3D LUT… read in `layer`, or reports why it could not be read and changes nothing.
fn apply_loaded(app: &mut PhotocraftApp, layer: LayerId, loaded: Result<LutFile, LutError>) {
    match loaded {
        Ok(lut) => {
            set_adjustment(app, layer, json!({"fileName": format!("{}.cube", lut.title), "data": write_cube(&lut)}));
        }
        Err(e) => {
            app.ui.status = e.0;
            app.ui.status_error = true;
        }
    }
}

/// The lookup the panel's radio rows choose between, as the reference application lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Lookup {
    Lut,
    Abstract,
    DeviceLink,
}

/// The row of the profile kind `kind`: its radio's label, its dropdown's name and face, and the class the file must have.
fn profile_row(kind: Lookup) -> (&'static str, &'static str, &'static str, craft::cms::ProfileClass) {
    match kind {
        Lookup::Abstract => (tl!("Abstract"), tl!("Abstract Profile"), tl!("Load Abstract Profile…"), craft::cms::ProfileClass::Abstract),
        _ => (tl!("Device Link"), tl!("Device Link Profile"), tl!("Load DeviceLink Profile…"), craft::cms::ProfileClass::DeviceLink),
    }
}

/// What a picked ICC profile file means for the row of `kind`: the wrong kind of profile is refused, and the right
/// kind is reported as not applied yet (applying abstract and device link profiles is #14428), so the layer keeps its
/// LUT either way and the status bar says why.
fn profile_answer(kind: Lookup, name: &str, bytes: &[u8]) -> String {
    let (_, _, _, class) = profile_row(kind);
    match craft::cms::Profile::parse(bytes) {
        Ok(profile) if profile.class == class => {
            let template = match kind {
                Lookup::Abstract => tl!("Applying abstract profiles is not supported yet: {name} was not applied, the layer keeps its LUT."),
                _ => tl!("Applying device link profiles is not supported yet: {name} was not applied, the layer keeps its LUT."),
            };
            crate::i18n::fmt(template, &[("name", name)])
        }
        Ok(_) => {
            let template = match kind {
                Lookup::Abstract => tl!("{name} is not an abstract profile."),
                _ => tl!("{name} is not a device link profile."),
            };
            crate::i18n::fmt(template, &[("name", name)])
        }
        Err(e) => crate::i18n::fmt(tl!("{name} could not be read as an ICC profile: {error}"), &[("name", name), ("error", &e.to_string())]),
    }
}

/// Asks for an ICC profile for the row of `kind` (its radio or its dropdown's Load entry, as the reference application
/// opens the Load dialog from both) and reports what it means in the status bar.
fn ask_profile(app: &mut PhotocraftApp, kind: Lookup) {
    let request = PickRequest::open("iccProfile").title(tl!("Load")).filter(tl!("ICC Profile"), &["icc", "icm"]);
    let asked = app.ask_file(request, move |app, picked| {
        let (name, bytes) = match picked {
            Picked::Paths(paths) => {
                let Some(path) = paths.into_iter().next() else { return Ok(Value::Null) };
                let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
                let bytes = std::fs::read(&path).map_err(|e| format!("{name}: {e}"))?;
                (name, bytes)
            }
            Picked::Contents(files) => {
                let Some(file) = files.into_iter().next() else { return Ok(Value::Null) };
                file
            }
            Picked::Saved { .. } => return Err(crate::file_dialog::UNEXPECTED.into()),
            Picked::Unavailable(error) | Picked::Failed(error) => return Err(error),
            _ => return Ok(Value::Null),
        };
        app.ui.status = profile_answer(kind, &name, &bytes);
        app.ui.status_error = true;
        Ok(Value::Null)
    });
    if let Err(e) = asked {
        app.ui.status = e;
        app.ui.status_error = true;
    }
}

/// A Data Order or Table Order radio pair over the kept `.cube`'s order, `bgr` being the BGR choice.
fn order_pair(app: &mut PhotocraftApp, ui: &mut egui::Ui, id: LayerId, key: &str, label: &'static str, bgr: bool) {
    let pair = RadioGroup::new(label, Bind::given(bgr)).show(ui, |ui, _| {
        ui.horizontal(|ui| {
            Radio::new(false).label(tl!("RGB")).show(ui);
            Radio::new(true).label(tl!("BGR")).show(ui);
        });
    });
    if let Some(bgr) = pair.output.events.committed().copied() {
        set_adjustment(app, id, json!({ key: if bgr { "bgr" } else { "rgb" } }));
    }
}

/// The Color Lookup layer's controls, as the reference application lays them out: three radio rows, 3DLUT File,
/// Abstract and Device Link, each with its dropdown; the Dither checkbox; and Data Order and Table Order while a `.cube`
/// is the LUT. There is no interpolation choice: a new layer interpolates tetrahedrally, as the dialog does (#18364);
/// an agent can still set `interpolation` through `layer.setAdjustment`. The profile rows load a profile and say that
/// applying it is not supported yet: the layer always holds a LUT, so its radio stays on 3DLUT File.
pub fn color_lookup_editor(app: &mut PhotocraftApp, ui: &mut egui::Ui, id: LayerId, adj: &Adjustment) {
    let Adjustment::ColorLookup { dither, source, .. } = adj else { return };
    let mut shown = choice_of(adj);
    if let Some((layer, params)) = &app.live_adjust
        && *layer == id
        && let Some(preview) = params.get("lut").and_then(Value::as_str)
    {
        shown = builtin_choice(preview);
    }
    let folder = Some(app.session.prefs().file_handling.lut_folder.clone()).filter(|f| !f.is_empty()).map(PathBuf::from);
    let mut picked = None;
    let mut asked = None;
    let rows = RadioGroup::new(tl!("Lookup"), Bind::given(Lookup::Lut)).show(ui, |ui, _| {
        egui::Grid::new(("colorLookupRows", id.0)).num_columns(2).show(ui, |ui| {
            Radio::new(Lookup::Lut).label(tl!("3DLUT File")).show(ui);
            let mut picker = LutPicker::new(Bind::given(shown.clone()));
            if let Some(folder) = &folder {
                picker = picker.folder(folder.clone());
            }
            picked = Some(picker.show(ui));
            ui.end_row();
            for kind in [Lookup::Abstract, Lookup::DeviceLink] {
                let (label, name, load, _) = profile_row(kind);
                Radio::new(kind).label(label).show(ui);
                // One entry, Load …; the face reads the same while nothing is loaded, as no profile ever is.
                let entries = [Entry::new(true, load)];
                let out = Select::new(name, Bind::given(false), &entries).unlisted_label(load).show(ui);
                if out.events.committed().is_some() {
                    asked = Some(kind);
                }
                ui.end_row();
            }
        });
    });
    if let Some(kind) = rows.output.events.committed().copied().filter(|kind| *kind != Lookup::Lut) {
        asked = Some(kind);
    }
    if let Some(out) = picked {
        for event in &out.edit.events {
            match event {
                EditEvent::Update { value, .. } => {
                    if let Some(look) = preview_id(value) {
                        app.live_adjust = Some((id, json!({"lut": look})));
                    }
                }
                EditEvent::Commit { after, .. } | EditEvent::Set { after, .. } => {
                    if let Some(params) = params_of(after) {
                        set_adjustment(app, id, params);
                    }
                }
                EditEvent::Cancel { .. } => app.live_adjust = None,
                _ => {}
            }
        }
        if let Some(loaded) = out.loaded {
            apply_loaded(app, id, loaded);
        }
    }
    if let Some(kind) = asked {
        ask_profile(app, kind);
    }
    let dithered = Checkbox::new(Bind::given(*dither)).label(tl!("Dither")).show(ui);
    if let Some(on) = dithered.events.committed().copied() {
        set_adjustment(app, id, json!({"dither": on}));
    }
    // Data Order and Table Order apply to a 3D `.cube` only (the engine leaves a 1D one as it is), so they show while
    // one is the LUT.
    if let Some(src) =
        source.as_ref().filter(|src| src.format == photocraft_doc::adjust::LutFormat::Cube && photocraft_engine::adjust_cmds::is_3d_cube(&src.bytes))
    {
        order_pair(app, ui, id, "dataOrder", tl!("Data Order"), src.data_order_bgr);
        order_pair(app, ui, id, "tableOrder", tl!("Table Order"), !src.table_order_rgb);
    }
}

#[cfg(test)]
mod lookup_picker_tests {
    use super::*;

    const CUBE: &str = "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";

    fn color_lookup_layer(app: &mut PhotocraftApp) -> LayerId {
        app.run("file.new", json!({"width": 16, "height": 12})).unwrap();
        LayerId(app.run("layer.newAdjustmentLayer.colorLookup", json!({})).unwrap()["layer"].as_u64().unwrap())
    }

    fn adjustment(app: &PhotocraftApp, layer: LayerId) -> Adjustment {
        match &app.session.active().unwrap().doc.layer(layer).unwrap().content {
            photocraft_doc::LayerContent::Adjustment(adj) => adj.clone(),
            other => panic!("not an adjustment: {}", other.kind_name()),
        }
    }

    #[test]
    fn chosen_lut_is_embedded_into_the_requested_adjustment_layer() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let layer = color_lookup_layer(&mut app);
        let mut lut = craft::cms::lutfile::parse("custom.cube", CUBE.as_bytes()).unwrap();
        lut.title = "custom".into();
        apply_loaded(&mut app, layer, Ok(lut));
        let adj = adjustment(&app, layer);
        assert!(matches!(&adj, Adjustment::ColorLookup { name, lut: Some(_), size: 2, .. } if name.contains("custom")), "{adj:?}");
    }

    /// #6558: a LUT folder file is picked by its path and embedded; the layer then holds a LUT named after the file.
    #[test]
    fn lut_folder_files_are_offered_and_embedded() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("film.cube");
        std::fs::write(&path, CUBE).unwrap();
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let layer = color_lookup_layer(&mut app);
        assert_eq!(choice_of(&adjustment(&app, layer)), LutChoice::None);
        assert_eq!(params_of(&LutChoice::None), Some(json!({"lut": "none"})));
        assert_eq!(params_of(&LutChoice::loaded("x", 2)), None, "the held LUT is no pick");
        let (id, label) = photocraft_engine::adjust_cmds::LOOKS[0];
        set_adjustment(&mut app, layer, params_of(&LutChoice::Builtin(id)).unwrap());
        assert_eq!(choice_of(&adjustment(&app, layer)), LutChoice::Builtin(id), "{label}");
        let pick = LutChoice::Folder(path.clone());
        assert_eq!(params_of(&pick), Some(json!({"file": path.to_str().unwrap()})));
        set_adjustment(&mut app, layer, params_of(&pick).unwrap());
        assert_eq!(choice_of(&adjustment(&app, layer)), LutChoice::loaded("film.cube", 2));
    }

    #[test]
    fn invalid_lut_does_not_modify_the_existing_adjustment() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let layer = color_lookup_layer(&mut app);
        let before = adjustment(&app, layer);
        apply_loaded(&mut app, layer, Err(LutError("broken.cube: invalid LUT".into())));
        assert_eq!(adjustment(&app, layer), before);
        assert!(app.ui.status_error && app.ui.status.contains("broken.cube"));
    }
}
