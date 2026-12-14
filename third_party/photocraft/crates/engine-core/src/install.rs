//! This crate's command tables, slots and hooks, and the install that puts them in place for a
//! process that uses core alone (core's own tests). Until the engine crates are all cut out of
//! this one it holds the commands of the crates still inside it; `photocraft_engine::install()`
//! installs these with every other engine crate's.

use std::sync::OnceLock;

use crate::preset_store::PresetStoreExt;
use crate::presets::PresetsExt;
use crate::registry::{self, Install, Table};
use crate::smartselect_cmds::{SmartSelectExt, SubjectCache};
use crate::{Result, Session};

/// This crate's command tables with their names. The app's registry order comes from
/// `crates/engine/src/install/command_ids.txt`; here they stay in that order, so core alone lists
/// its commands as the app does. The `table` fragments are grouped by the crate that will own
/// them; a menu split between owners has one fragment per contiguous run.
const TABLES: &[Table] = &[
    ("store::file_menu", crate::cmd::table::store::file_menu::specs),
    ("core::file_menu", crate::cmd::table::core::file_menu::specs),
    ("core::edit_menu", crate::cmd::table::core::edit_menu::specs),
    ("model::edit_menu", crate::cmd::table::model::edit_menu::specs),
    ("core::select_menu", crate::cmd::table::core::select_menu::specs),
    ("model::layer_menu", crate::cmd::table::model::layer_menu::specs_before_gradient),
    ("store::layer_menu", crate::cmd::table::store::layer_menu::specs),
    ("model::layer_menu", crate::cmd::table::model::layer_menu::specs_after_gradient),
    ("model::image_menu", crate::cmd::table::model::image_menu::specs),
    ("image::image_menu", crate::cmd::table::image::image_menu::specs),
    ("core::tools", crate::cmd::table::core::tools::specs),
    ("core::queries", crate::cmd::table::core::queries::specs),
    ("image::adjustments", crate::cmd::table::image::adjustments::specs),
    ("layer_style", crate::layer_style::specs),
    ("contour_lib_cmds", crate::contour_lib_cmds::specs),
    ("layer_list_cmds", crate::layer_list_cmds::specs),
    ("filters", crate::filters::specs),
    ("filters_ext", crate::filters_ext::specs),
    ("color_to_alpha_cmds", crate::color_to_alpha_cmds::specs),
    ("gallery_cmds", crate::gallery_cmds::specs),
    ("gradient_fill_cmds", crate::gradient_fill_cmds::specs),
    ("solid_fill_cmds", crate::solid_fill_cmds::specs),
    ("pattern_fill_cmds", crate::pattern_fill_cmds::specs),
    ("type_cmds", crate::type_cmds::specs),
    ("transform_cmds", crate::transform_cmds::specs),
    ("float_cmds", crate::float_cmds::specs),
    ("vector_cmds", crate::vector_cmds::specs),
    ("smartselect_cmds", crate::smartselect_cmds::specs),
    ("cutout_cmds", crate::cutout_cmds::specs),
    ("symmetry_cmds", crate::symmetry_cmds::specs),
    ("edit_cmds", crate::edit_cmds::specs),
    ("color_cmds", crate::color_cmds::specs),
    ("brush_preset_cmds", crate::brush_preset_cmds::specs),
    ("preset_import_cmds", crate::preset_import_cmds::specs),
    ("style_asl_cmds", crate::style_asl_cmds::specs),
    ("atn_cmds", crate::atn_cmds::specs),
    ("actions_edit_cmds", crate::actions_edit_cmds::specs),
    ("swatch_cmds", crate::swatch_cmds::specs),
    ("image_cmds", crate::image_cmds::specs),
    ("perspective_crop_cmds", crate::perspective_crop_cmds::specs),
    ("selection_cmds", crate::selection_cmds::specs),
    ("magnetic_cmds", crate::magnetic_cmds::specs),
    ("select_extra_cmds", crate::select_extra_cmds::specs),
    ("extra_cmds", crate::extra_cmds::specs),
    ("background_cmds", crate::background_cmds::specs),
    ("file_cmds", crate::file_cmds::specs),
    ("exr_cmds", crate::exr_cmds::specs),
    ("type_extra_cmds", crate::type_extra_cmds::specs),
    ("type_spell_cmds", crate::type_spell_cmds::specs),
    ("smart_cmds", crate::smart_cmds::specs),
    ("layer_multi_cmds", crate::layer_multi_cmds::specs),
    ("layer_copy_cmds", crate::layer_copy_cmds::specs),
    ("prefs", crate::prefs::specs),
    ("edit_menu_cmds", crate::edit_menu_cmds::specs),
    ("sample_cmds", crate::sample_cmds::specs),
    ("photo_cmds", crate::photo_cmds::specs),
    ("lens_cmds", crate::lens_cmds::specs),
    ("vp_cmds", crate::vp_cmds::specs),
    ("channel_cmds", crate::channel_cmds::specs),
    ("adjust_cmds", crate::adjust_cmds::specs),
    ("layer_menu_cmds", crate::layer_menu_cmds::specs),
    ("layer_label_cmds", crate::layer_label_cmds::specs),
    ("mode_cmds", crate::mode_cmds::specs),
    ("multichannel_cmds", crate::multichannel_cmds::specs),
    ("pattern_cmds", crate::pattern_cmds::specs),
    ("warp_cmds", crate::warp_cmds::specs),
    ("artboard_cmds", crate::artboard_cmds::specs),
    ("distort_cmds", crate::distort_cmds::specs),
    ("analysis_cmds", crate::analysis_cmds::specs),
    ("font_library_cmds", crate::font_library_cmds::specs),
    ("history_cmds", crate::history_cmds::specs),
    ("history_options_cmds", crate::history_options_cmds::specs),
    ("history_menu_cmds", crate::history_menu_cmds::specs),
    ("history_source_cmds", crate::history_source_cmds::specs),
    ("history_select_cmds", crate::history_select_cmds::specs),
    ("proof_sim", crate::proof_sim::specs),
    ("presets", crate::presets::specs),
    ("document_preset_cmds", crate::document_preset_cmds::specs),
    ("export_preset_cmds", crate::export_preset_cmds::specs),
    ("render_cmds", crate::render_cmds::specs),
    ("slice_cmds", crate::slice_cmds::specs),
    ("web_cmds", crate::web_cmds::specs),
    ("automate_cmds", crate::automate_cmds::specs),
    ("print_cmds", crate::print_cmds::specs),
    ("installed_profiles", crate::installed_profiles::specs),
    ("layer_nav_cmds", crate::layer_nav_cmds::specs),
    ("frame_cmds", crate::frame_cmds::specs),
    ("migrate_cmds", crate::migrate_cmds::specs),
    ("timeline_cmds", crate::timeline_cmds::specs),
    ("video_cmds", crate::video_cmds::specs),
    ("jobs", crate::jobs::specs),
    ("wia_cmds", crate::wia_cmds::specs),
    ("variables_cmds", crate::variables_cmds::specs),
    ("plugin_cmds", crate::plugin_cmds::specs),
    ("group_view_cmds", crate::group_view_cmds::specs),
    ("fx_view_cmds", crate::fx_view_cmds::specs),
    ("fx_visibility_cmds", crate::fx_visibility_cmds::specs),
    ("mask_view_cmds", crate::mask_view_cmds::specs),
    ("layer_mask_props_cmds", crate::layer_mask_props_cmds::specs),
    ("actions_cmds", crate::actions_cmds::specs),
];

/// This crate's command tables, in registry order.
pub fn command_tables() -> &'static [Table] {
    TABLES
}

/// Install this crate's commands for the process. Later calls return the first call's result.
pub fn install() -> Result<()> {
    static INSTALLED: OnceLock<Result<()>> = OnceLock::new();
    INSTALLED
        .get_or_init(|| {
            let mut install = Install::default();
            install.commands.extend_from_slice(TABLES);
            register(&mut install);
            registry::install(install)
        })
        .clone()
}

/// This crate's session slots and pipeline hooks, grouped by the crate that will own them. Until the engine crates are
/// all cut out of this one, it holds their hooks. A stage runs its hooks in the order written
/// here: store comes last so that `sync_preset_store` runs after the other after-command hooks.
pub fn register(install: &mut Install) {
    install.incomplete.push(crate::param_check::INCOMPLETE);
    // Session slots, by owner crate. model:
    install.slot::<crate::color_cmds::ColorState>();
    // image
    install.slot::<SubjectCache>();
    install.slot::<crate::smartselect_cmds::ObjectFinderCache>();
    // files
    install.slot::<crate::actions_cmds::ActionState>();
    install.slot::<Option<crate::print_cmds::Spooler>>();
    install.slot::<Option<crate::print_cmds::PrinterSource>>();
    // store
    install.slot::<craft_tracked::Tracked<crate::presets::PresetState>>();
    install.slot::<Option<crate::preset_store::PresetStore>>();

    let hooks = &mut install.hooks;

    // model
    hooks.after_command.push(crate::mask_view_cmds::after_command);
    hooks.recorded_steps.push(("layer.duplicate", |s, id, p, pre_selected| {
        Some(crate::artboard_cmds::recorded_duplicate(s, crate::layer_multi_cmds::recorded_step(s, id, p.clone(), pre_selected)))
    }));
    hooks.recorded_step = Some(crate::layer_multi_cmds::recorded_step);
    hooks.before_command.push(crate::float_cmds::before_dispatch);
    hooks.admit.push(crate::channel_cmds::admit_quick_mask);
    hooks.recorded_steps.push(("edit.checkSpelling", |_, _, p, _| crate::type_spell_cmds::records(p).then(|| crate::type_spell_cmds::recorded_step(p))));
    hooks.prefs_applied.push(|s| crate::transform_cmds::set_budget(u64::from(s.prefs().performance.effective_memory_usage_mb()) << 20));
    // An edited Edit Contents document updates its parent as it closes.
    hooks.document_closing.push(crate::smart_cmds::on_close);

    // image
    hooks.redirect.push(crate::filters::repeat_last_filter);
    hooks.check_params.push(|_, id, p| crate::filters::validate_params(id, p));
    hooks.run_params.push(crate::filters_ext::journal_shape_path);
    hooks.run_params.push(crate::print_cmds::journal_params);
    hooks.after_edit.push(crate::edit_menu_cmds::after_command);
    hooks.prefs_applied.push(|s| crate::plugin_cmds::sync_prefs(s));
    hooks.document_closing.push(|s, index| {
        if let Some(id) = s.docs.get(index).map(|d| d.doc.id) {
            s.slot_or_default_mut::<SubjectCache>().forget_doc(id);
            s.object_finder_mut().forget_doc(id);
        }
    });
    // Select Subject's and Object Finder's results are keyed by pixels: free them early.
    hooks.pixels_edited.push(|s| {
        *s.slot_or_default_mut::<SubjectCache>() = Default::default();
        *s.object_finder_mut() = Default::default();
    });

    // files
    hooks.request_params.push(crate::file_cmds::batch_open_params);
    hooks.check_params.push(crate::color_cmds::check_export_working_profile);
    hooks.after_command.push(|s, id, _| crate::automate_cmds::after_command(s, id));
    hooks.step_recorded.push(crate::actions_cmds::note_step_origin);
    hooks.flush_recording.push(crate::actions_cmds::flush_recording);

    // store
    hooks.check_params.push(|s, id, p| if id == "file.new" { crate::document_preset_cmds::validate_new_params(s, p) } else { Ok(()) });
    hooks.after_command.push(|s, _, _| s.sync_preset_store());
    // Clone sources set in a closing document keep their point but stop reading it, and keep its
    // id from a document opened later.
    hooks.document_closing.push(|s, index| {
        if let Some(id) = s.docs.get(index).map(|d| d.doc.id) {
            s.presets_mut().clone.forget_doc(id);
        }
    });
    hooks.doc_id_reserved.push(|s, id| s.presets().clone.slots.iter().any(|slot| slot.document == Some(id)));
}

/// A session with this crate's commands installed: what this crate's tests start from.
pub fn session() -> Session {
    // A conflicting install reports itself at the session's first command.
    let _ = install();
    Session::new()
}
