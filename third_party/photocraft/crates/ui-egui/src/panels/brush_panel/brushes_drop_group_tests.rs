//! A brush dropped on a group in the Brushes panel goes first in that group, in the grid as in the list (#17658).

use crate::app::framework::BuildApp;
use craft::ui::patterns::presets::PresetView;
use egui::{Modifiers, Pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};

use super::*;

fn kit(name: &str, group: &str) -> paint::BrushPreset {
    paint::BrushPreset { name: name.into(), brush: Default::default(), builtin: false, group: group.into(), folder: Vec::new(), captures: Default::default() }
}

/// The Brushes panel in `view` over Alpha: A1 A2 A3 and Beta: B1 B2.
fn panel(view: PresetView) -> Harness<'static, Box<PhotocraftApp>> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    *app.session.tools.presets = std::sync::Arc::new(vec![kit("A1", "Alpha"), kit("A2", "Alpha"), kit("A3", "Alpha"), kit("B1", "Beta"), kit("B2", "Beta")]);
    app.ui.brushes_panel.view = view;
    // Frames 1/60 s apart, as on screen: the live region keeps an announcement for a quarter second.
    let mut h = Harness::builder().with_context(app.ctx().clone()).with_size(vec2(400.0, 700.0)).with_step_dt(1.0 / 60.0).build_app(
        move |ui, app: &mut PhotocraftApp| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            (crate::panels::registry::entry("brushes").expect("the Brushes panel").body)(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, crate::theme::AppTheme::pro());
    h.run_steps(4);
    h
}

/// The presets of `group`, in panel order.
fn group(h: &Harness<'_, Box<PhotocraftApp>>, group: &str) -> Vec<String> {
    let presets = h.state().session.tools.presets.as_slice();
    photocraft_engine::brush_key_cmds::panel_layout(presets)
        .into_iter()
        .filter_map(|i| presets.get(i))
        .filter(|p| p.group == group)
        .map(|p| p.name.clone())
        .collect()
}

fn rect_of(h: &Harness<'_, Box<PhotocraftApp>>, label: &str) -> egui::Rect {
    h.query_all(egui_kittest::kittest::by().label(label)).next().unwrap_or_else(|| panic!("the `{label}` row")).rect()
}

fn moves(h: &Harness<'_, Box<PhotocraftApp>>) -> usize {
    h.state().session.journal.iter().filter(|(id, _)| id == "brush.presets.move").count()
}

/// A press at `from`, a drag in steps to `to` with `mods` held, and the release there. Gives what the live region said
/// in the frames after the release.
fn drag(h: &mut Harness<'_, Box<PhotocraftApp>>, from: Pos2, to: Pos2, mods: Modifiers) -> String {
    h.hover_at(from);
    h.run_steps(2);
    h.drag_at(from);
    h.run_steps(2);
    for k in 1..=4 {
        h.hover_at(from + (to - from) * (k as f32 / 4.0));
        h.run_steps(2);
    }
    h.event(egui::Event::ModifiersChanged(mods));
    h.hover_at(to);
    h.run_steps(2);
    h.drop_at(to);
    let said = listen(h);
    h.event(egui::Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
    said
}

/// What the live region says over the next few frames.
fn listen(h: &mut Harness<'_, Box<PhotocraftApp>>) -> String {
    let mut said = String::new();
    for _ in 0..4 {
        h.run_steps(1);
        said.push_str(&spoken(h));
    }
    said
}

/// What the panel's live region says.
fn spoken(h: &Harness<'_, Box<PhotocraftApp>>) -> String {
    h.query_all_by_role(egui::accesskit::Role::Status).filter_map(|n| n.accesskit_node().label()).collect::<Vec<_>>().join(" ")
}

#[test]
fn a_tile_dropped_on_a_grid_group_header_goes_first_in_that_group() {
    for (mods, how) in [(Modifiers::NONE, "plain"), (Modifiers::ALT, "with Alt")] {
        let mut h = panel(PresetView::Grid);
        let (a3, beta) = (rect_of(&h, "A3, 20 px").center(), rect_of(&h, "Beta, 2 presets").center());
        let before = moves(&h);
        let said = drag(&mut h, a3, beta, mods);
        assert_eq!(group(&h, "Beta").first().map(String::as_str), Some("A3"), "{how}: A3 leads Beta");
        assert!(!group(&h, "Alpha").contains(&"A3".to_string()), "{how}: A3 left Alpha");
        assert_eq!(h.state().session.tools.presets.len(), 5, "{how}: a move, not a copy");
        assert_eq!(moves(&h), before + 1, "{how}: one move");
        assert!(said.contains("A3") && said.contains("Beta"), "{how}: the move is announced: {said:?}");
    }
}

#[test]
fn a_tile_dropped_on_a_tile_in_the_grid_goes_before_it() {
    let mut h = panel(PresetView::Grid);
    let a1 = rect_of(&h, "A1, 20 px");
    let b2 = rect_of(&h, "B2, 20 px").center();
    drag(&mut h, b2, Pos2::new(a1.left() + 4.0, a1.center().y), Modifiers::NONE);
    let alpha = group(&h, "Alpha");
    let at = |name: &str| alpha.iter().position(|n| n == name);
    assert!(at("B2").is_some_and(|b2| at("A1").is_some_and(|a1| b2 < a1)), "B2 lands before A1 in Alpha: {alpha:?}");
}

#[test]
fn a_row_dropped_on_a_list_group_row_still_goes_first_in_that_group() {
    let mut h = panel(PresetView::List);
    let (a3, beta) = (rect_of(&h, "A3, 20 px").center(), rect_of(&h, "Beta, 2 presets").center());
    drag(&mut h, a3, beta, Modifiers::NONE);
    assert_eq!(group(&h, "Beta").first().map(String::as_str), Some("A3"));
}

fn nested(name: &str, group: &str, folder: &[&str]) -> paint::BrushPreset {
    paint::BrushPreset { folder: folder.iter().map(|s| s.to_string()).collect(), ..kit(name, group) }
}

/// The resolver of every preset drop, grid and list, run through the engine command: the moved preset ends up in the
/// folder the drop names, right before the preset it was dropped before (#17658). A list drop in a top-level gap moves
/// nothing, as before.
#[test]
fn a_dropped_preset_lands_where_the_row_before_the_drop_says() {
    use super::brushes::{BrushKey, drop_place};
    let f = |group: &str, path: &[&str]| BrushKey::Folder { group: group.into(), folder: path.iter().map(|s| s.to_string()).collect() };
    let p = |name: &str| BrushKey::Preset(name.into());
    let flat = || vec![kit("A1", "Alpha"), kit("A2", "Alpha"), kit("A3", "Alpha"), kit("B1", "Beta"), kit("B2", "Beta")];
    let flat_rows = || vec![f("Alpha", &[]), p("A1"), p("A2"), p("A3"), f("Beta", &[]), p("B1"), p("B2")];
    // Alpha: F/F1 then A1 at its top level.
    let folder_first = || vec![nested("F1", "Alpha", &["F"]), kit("A1", "Alpha"), kit("B2", "Beta")];
    let folder_first_rows = || vec![f("Alpha", &[]), f("Alpha", &["F"]), p("F1"), p("A1"), f("Beta", &[]), p("B2")];
    // Alpha: S0 at its top level, then Ink/I1 and Ink/I2.
    let ink = || vec![kit("S0", "Alpha"), nested("I1", "Alpha", &["Ink"]), nested("I2", "Alpha", &["Ink"]), kit("B2", "Beta")];
    let ink_rows = || vec![f("Alpha", &[]), p("S0"), f("Alpha", &["Ink"]), p("I1"), p("I2"), f("Beta", &[]), p("B2")];
    // One "My Brushes" header over U0, saved without a group, and M1, saved in "My Brushes".
    let mixed = || vec![kit("U0", ""), kit("M1", "My Brushes"), kit("B2", "Beta")];
    let mixed_rows = || vec![f("", &[]), p("U0"), p("M1"), f("Beta", &[]), p("B2")];
    // The same header with folder F, saved without a group, around M1 in the engine's order: the panel shows F where
    // F1 is, so M1 is the last row of the top level although F2 is stored after it.
    let mixed_folder = || vec![kit("U0", ""), nested("F1", "", &["F"]), kit("M1", "My Brushes"), nested("F2", "", &["F"]), kit("B2", "Beta")];
    let mixed_folder_rows = || vec![f("", &[]), p("U0"), f("", &["F"]), p("F1"), p("F2"), p("M1"), f("Beta", &[]), p("B2")];
    // (case, its view first, presets, rows, moved, the row the drop is before (None: the end), the list's parent,
    //  closed groups, the folder it lands in and the preset after it in panel order (None: no move))
    type Case = (
        &'static str,
        Vec<paint::BrushPreset>,
        Vec<BrushKey>,
        &'static str,
        Option<BrushKey>,
        Option<BrushKey>,
        Vec<BrushKey>,
        Option<(BrushKey, Option<&'static str>)>,
    );
    let table: Vec<Case> = vec![
        ("grid: on an open group header", flat(), flat_rows(), "A3", Some(p("B1")), None, vec![], Some((f("Beta", &[]), Some("B1")))),
        ("grid: on a closed group header", flat(), flat_rows(), "A3", None, None, vec![f("Beta", &[])], Some((f("Beta", &[]), Some("B1")))),
        ("grid: between two tiles", flat(), flat_rows(), "B2", Some(p("A2")), None, vec![], Some((f("Alpha", &[]), Some("A2")))),
        (
            "grid: on a top-level tile after a folder",
            folder_first(),
            folder_first_rows(),
            "B2",
            Some(p("A1")),
            None,
            vec![],
            Some((f("Alpha", &[]), Some("A1"))),
        ),
        ("grid: between tiles of a nested folder", ink(), ink_rows(), "B2", Some(p("I2")), None, vec![], Some((f("Alpha", &["Ink"]), Some("I2")))),
        ("list: on a group row", flat(), flat_rows(), "A3", Some(p("B1")), Some(f("Beta", &[])), vec![], Some((f("Beta", &[]), Some("B1")))),
        ("list: in a top-level gap", flat(), flat_rows(), "B2", Some(f("Beta", &[])), None, vec![], None),
        (
            "list: between rows of a nested folder",
            ink(),
            ink_rows(),
            "B2",
            Some(p("I2")),
            Some(f("Alpha", &["Ink"])),
            vec![],
            Some((f("Alpha", &["Ink"]), Some("I2"))),
        ),
        (
            "list: after a closed folder, in its group",
            ink(),
            ink_rows(),
            "B2",
            Some(f("Beta", &[])),
            Some(f("Alpha", &[])),
            vec![f("Alpha", &["Ink"])],
            Some((f("Alpha", &[]), None)),
        ),
        (
            "grid: before a preset of the other stored group under one header",
            mixed(),
            mixed_rows(),
            "B2",
            Some(p("M1")),
            None,
            vec![],
            Some((f("My Brushes", &[]), Some("M1"))),
        ),
        (
            "list: before a preset of the other stored group under one header",
            mixed(),
            mixed_rows(),
            "B2",
            Some(p("M1")),
            Some(f("", &[])),
            vec![],
            Some((f("My Brushes", &[]), Some("M1"))),
        ),
        (
            "grid: after the last preset of the other stored group under one header",
            mixed(),
            mixed_rows(),
            "B2",
            Some(f("Beta", &[])),
            None,
            vec![],
            Some((f("My Brushes", &[]), None)),
        ),
        (
            "list: after the last preset of the other stored group under one header",
            mixed(),
            mixed_rows(),
            "B2",
            Some(f("Beta", &[])),
            Some(f("", &[])),
            vec![],
            Some((f("My Brushes", &[]), None)),
        ),
        (
            "grid: after the top level's last row, with a folder stored around it",
            mixed_folder(),
            mixed_folder_rows(),
            "F1",
            Some(f("Beta", &[])),
            None,
            vec![],
            Some((f("", &[]), Some("B2"))),
        ),
        (
            "list: after the top level's last row, with a folder stored around it",
            mixed_folder(),
            mixed_folder_rows(),
            "F1",
            Some(f("Beta", &[])),
            Some(f("", &[])),
            vec![],
            Some((f("", &[]), Some("B2"))),
        ),
    ];
    let mut wrong = Vec::new();
    for (case, presets, rows, moved, before, parent, closed, lands) in table {
        let remaining: Vec<&BrushKey> = rows.iter().filter(|k| **k != p(moved)).collect();
        let to = before.as_ref().map_or(remaining.len(), |b| remaining.iter().position(|k| *k == b).expect("the row after the drop"));
        let place = drop_place(&presets, moved, &remaining, to, parent.as_ref(), case.starts_with("grid"), &closed);
        let (place, (lands_in, followed_by)) = match (place, lands) {
            (None, None) => continue,
            (Some(place), Some(lands)) => (place, lands),
            (place, lands) => {
                wrong.push(format!("{case}: {place:?}, not {lands:?}"));
                continue;
            }
        };
        let (dest, index) = place;
        let BrushKey::Folder { group, folder } = &dest else { panic!("{case}: {dest:?}") };
        let mut s = photocraft_engine::Session::new();
        *s.tools.presets = std::sync::Arc::new(presets);
        let mut params = serde_json::json!({ "name": moved, "group": group, "folder": folder });
        if let Some(index) = index {
            params["index"] = serde_json::json!(index);
        }
        s.execute("brush.presets.move", params).unwrap_or_else(|e| panic!("{case}: {e}"));
        let presets = s.tools.presets.as_slice();
        let order: Vec<&paint::BrushPreset> = photocraft_engine::brush_key_cmds::panel_layout(presets).into_iter().filter_map(|i| presets.get(i)).collect();
        let at = order.iter().position(|q| q.name == moved).expect("the moved preset");
        let landed = (BrushKey::Folder { group: order[at].group.clone(), folder: order[at].folder.clone() }, order.get(at + 1).map(|q| q.name.as_str()));
        if landed != (lands_in.clone(), followed_by) {
            wrong.push(format!("{case}: landed in {:?} before {:?}, not in {lands_in:?} before {followed_by:?}", landed.0, landed.1));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_stacking_key_past_a_grid_group_header_moves_like_the_drop() {
    let mut h = panel(PresetView::Grid);
    let a3 = rect_of(&h, "A3, 20 px").center();
    h.hover_at(a3);
    h.run_steps(1);
    h.drag_at(a3);
    h.run_steps(1);
    h.drop_at(a3);
    h.run_steps(3);
    let before = moves(&h);
    // Cmd+[ sends the item one place toward the end of a grid: past Beta's header, to the start of Beta.
    h.key_press_modifiers(Modifiers::COMMAND, egui::Key::OpenBracket);
    let said = listen(&mut h);
    assert_eq!(group(&h, "Beta").first().map(String::as_str), Some("A3"), "{:?}", group(&h, "Beta"));
    assert_eq!(moves(&h), before + 1);
    assert!(said.contains("A3") && said.contains("Beta"), "the move is announced: {said:?}");
}
