//! The Layer Comps viewport follows the dock group height and leaves its footer outside the list (#19469).

use craft::behavior::dock::Action;
use egui::{Event, MouseWheelSource, MouseWheelUnit, Rect, TouchPhase, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

use crate::PhotocraftApp;

const PANEL: &str = "layerComps";
const CREATE: &str = "Create new layer comp";

type H = Harness<'static, Box<PhotocraftApp>>;

fn harness() -> H {
    let mut h = Harness::builder().with_size(vec2(1600.0, 1140.0)).with_max_steps(64).build_eframe(|cc| {
        PhotocraftApp::setup_context(&cc.egui_ctx, Default::default());
        let mut app = PhotocraftApp::with_context(cc.egui_ctx.clone(), photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 24})).unwrap();
        for index in 1..=40 {
            app.run("layerComp.new", json!({"name": format!("Height test comp {index:02}")})).unwrap();
        }
        crate::panel_docking::apply(&mut app, vec![Action::set_iconic(PANEL.to_owned(), false), Action::resize_column(PANEL.to_owned(), 380.0)]).unwrap();
        crate::panel_docking::show_panel(&mut app, PANEL, Some(true)).unwrap();
        app
    });
    h.run_steps(6);
    h
}

fn resize(h: &mut H, height: f32) {
    crate::panel_docking::apply(h.state_mut(), vec![Action::resize_group(PANEL.to_owned(), Some(height))]).unwrap();
    h.run_steps(6);
}

fn row(h: &H, index: usize) -> Option<Rect> {
    h.query_all_by_label(&format!("Height test comp {index:02}")).next().map(|node| node.rect())
}

#[test]
fn a_taller_layer_comps_panel_shows_more_rows_and_scrolls_without_moving_its_footer() {
    let mut h = harness();
    resize(&mut h, 210.0);
    let short_footer = h.get_by_label(CREATE).rect();
    assert!(row(&h, 1).is_some_and(|row| row.bottom() <= short_footer.top()), "the first comp is visible");
    assert!(row(&h, 16).is_none_or(|row| row.bottom() > short_footer.top()), "the sixteenth comp needs a taller panel");

    resize(&mut h, 630.0);
    let tall_footer = h.get_by_label(CREATE).rect();
    let first = row(&h, 1).expect("the list still starts at the first comp");
    assert!(tall_footer.top() > short_footer.top(), "the group grew");
    assert!(row(&h, 16).is_some_and(|row| row.bottom() <= tall_footer.top()), "the taller panel uses the new space for more than twelve rows");

    h.hover_at(first.center());
    h.run_steps(2);
    for _ in 0..10 {
        h.event(Event::MouseWheel {
            source: MouseWheelSource::Unknown,
            unit: MouseWheelUnit::Line,
            delta: vec2(0.0, -1.0),
            phase: TouchPhase::Move,
            modifiers: Default::default(),
        });
        h.run_steps(1);
    }
    assert_ne!(row(&h, 1), Some(first), "the list can still scroll");
    assert_eq!(h.get_by_label(CREATE).rect(), tall_footer, "the footer stays reachable and does not scroll");
}
