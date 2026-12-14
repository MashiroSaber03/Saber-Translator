//! Select Data Points draws each named checkbox under its group heading (#16345, #17404).

use egui::accesskit::{Role, Toggled};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::analysis_cmds;
use serde_json::{Value, json};

use crate::PhotocraftApp;

type H = Harness<'static, Box<PhotocraftApp>>;

fn open_dialog(data_points: Value) -> H {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
    app.run("image.analysis.selectDataPoints", data_points).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1440.0, 900.0)).with_max_steps(64).with_context(app.ctx().clone()).build_ui_state(
        |ui, app: &mut Box<PhotocraftApp>| {
            if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                return;
            }
            crate::dialogs::run(app, ui);
        },
        app,
    );
    PhotocraftApp::setup_context(&h.ctx, Default::default());
    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, "image.analysis.selectDataPoints", json!({})).unwrap();
    h.run_steps(6);
    h
}

/// The shown name of data point `column`, as the engine lists it.
fn name(column: &str) -> &str {
    analysis_cmds::COLUMNS.iter().find(|c| c.0 == column).map_or(column, |c| c.1)
}

/// A check box of the dialog: where it is, its name, and where the text that names it is drawn.
struct Shown {
    rect: egui::Rect,
    name: String,
    text: Option<egui::Rect>,
}

fn rect(r: egui::accesskit::Rect) -> egui::Rect {
    egui::Rect::from_min_max(egui::pos2(r.x0 as f32, r.y0 as f32), egui::pos2(r.x1 as f32, r.y1 as f32))
}

/// Whether `r` is shown in the scrolling `pane`: a node scrolled out of its view reports bounds of no area on the
/// view's edge.
fn shown_in(pane: egui::Rect, r: egui::Rect) -> bool {
    r.height() > 0.0 && pane.contains(r.center())
}

fn scroll_to(h: &mut H, label: &str) {
    let pane = h.get_by_role_and_label(Role::Group, "Data Points").rect();
    h.hover_at(pane.center());
    for _ in 0..24 {
        if h.query_all_by_label(label).max_by(|a, b| a.rect().top().total_cmp(&b.rect().top())).is_some_and(|node| shown_in(pane, node.rect())) {
            return;
        }
        h.event(egui::Event::MouseWheel {
            source: egui::MouseWheelSource::Unknown,
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, -1.0),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::NONE,
        });
        h.run_steps(2);
    }
    panic!("{label} did not scroll into the list");
}

#[test]
fn every_check_box_draws_its_name_under_the_correct_group_heading() {
    let mut h = open_dialog(json!({}));
    let pane = h.get_by_role_and_label(Role::Group, "Data Points").rect();
    let mut boxes: Vec<Shown> = h
        .query_all_by_role(Role::CheckBox)
        .map(|b| {
            let node = b.accesskit_node();
            let name = node.label().unwrap_or_default();
            let text =
                node.labelled_by().find(|l| l.role() == Role::Label && l.value().as_deref() == Some(name.as_str())).and_then(|l| l.bounding_box()).map(rect);
            Shown { rect: b.rect(), name, text }
        })
        .collect();
    boxes.sort_by(|a, b| a.rect.top().total_cmp(&b.rect.top()));
    let names = boxes.iter().map(|b| b.name.as_str()).collect::<Vec<_>>();
    let expected = analysis_cmds::DATA_POINT_GROUPS.into_iter().flatten().map(|key| name(key)).collect::<Vec<_>>();
    assert_eq!(names, expected, "every data point has a named box in list order");

    // At the top and bottom of the scroll area, each visible name is drawn beside its box.
    for b in boxes.iter().filter(|b| shown_in(pane, b.rect)) {
        let text = b.text.unwrap_or_else(|| panic!("{:?} draws no name", b.name));
        assert!(text.left() >= b.rect.right() - 0.5 && text.top() < b.rect.bottom() && text.bottom() > b.rect.top());
    }
    let mut remaining = boxes.as_slice();
    for (title, group) in ["Common", "Selections", "Ruler Tool", "Count Tool"].into_iter().zip(analysis_cmds::DATA_POINT_GROUPS) {
        let (boxes, rest) = remaining.split_at(group.len());
        let first = boxes[0].rect;
        let heading = h.query_all_by_label(title).find(|n| n.accesskit_node().role() != Role::CheckBox).expect("group heading").rect();
        assert!(heading.bottom() <= first.top() + 0.5, "{title}: the heading is above its checkboxes");
        remaining = rest;
    }
    assert!(!shown_in(pane, boxes.last().unwrap().rect), "the last group needs scrolling");
    scroll_to(&mut h, "Count");
    let box_at_bottom = h.query_all_by_role_and_label(Role::CheckBox, "Count").max_by(|a, b| a.rect().top().total_cmp(&b.rect().top())).unwrap();
    assert!(shown_in(pane, box_at_bottom.rect()), "the last Count can be reached");
    let node = box_at_bottom.accesskit_node();
    let label = node.labelled_by().find(|label| label.role() == Role::Label && label.value().as_deref() == Some("Count")).and_then(|node| node.bounding_box());
    assert!(label.is_some(), "the last Count draws its name");
}

#[test]
fn changing_count_in_either_end_of_the_list_updates_all_three_checkboxes() {
    let mut h = open_dialog(json!({}));
    let states = |h: &H| h.query_all_by_role_and_label(Role::CheckBox, "Count").map(|n| n.accesskit_node().toggled()).collect::<Vec<_>>();
    assert_eq!(states(&h), [Some(Toggled::True); 3]);
    h.query_all_by_role_and_label(Role::CheckBox, "Count").min_by(|a, b| a.rect().top().total_cmp(&b.rect().top())).unwrap().click();
    h.run_steps(4);
    assert_eq!(states(&h), [Some(Toggled::False); 3]);

    scroll_to(&mut h, "Count");
    h.query_all_by_role_and_label(Role::CheckBox, "Count").max_by(|a, b| a.rect().top().total_cmp(&b.rect().top())).unwrap().click();
    h.run_steps(4);
    assert_eq!(states(&h), [Some(Toggled::True); 3]);
}

#[test]
fn select_data_points_disables_ok_and_enter_until_a_point_is_checked() {
    let mut h = open_dialog(json!({"selection": [], "ruler": ["length"], "count": []}));
    assert!(!h.get_by_role_and_label(Role::Button, "OK").accesskit_node().is_disabled());

    scroll_to(&mut h, "Angle");
    h.get_by_role_and_label(Role::CheckBox, "Length").click();
    h.run_steps(4);
    assert!(h.get_by_role_and_label(Role::Button, "OK").accesskit_node().is_disabled(), "no points are checked");
    h.key_press(egui::Key::Enter);
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::CheckBox, "Length").is_some(), "Enter leaves the dialog open");
    assert_eq!(h.state().session.analysis.data_points.of("ruler"), ["length"]);

    h.get_by_role_and_label(Role::CheckBox, "Angle").click();
    h.run_steps(4);
    assert!(!h.get_by_role_and_label(Role::Button, "OK").accesskit_node().is_disabled());
    h.get_by_role_and_label(Role::Button, "OK").click();
    h.run_steps(4);
    assert!(h.query_by_role_and_label(Role::CheckBox, "Angle").is_none(), "OK closes the dialog");
    assert_eq!(h.state().session.analysis.data_points.of("ruler"), ["angle"]);
}
