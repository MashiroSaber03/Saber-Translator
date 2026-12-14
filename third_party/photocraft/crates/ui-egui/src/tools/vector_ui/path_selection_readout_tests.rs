use std::sync::Arc;

use craft::i18n::Format;
use craft::ui::canvas::ToolHostResponse;
use craft::ui::runtime::env::{Env, PointSize, UnitKind, Units, Words};
use egui::Modifiers;
use photocraft_doc::{LayerContent, Path};
use photocraft_geom::Affine;
use serde_json::json;

use super::path_ops::path_selection_readout;
use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, testing, tool_event_response};
use crate::state::Tool;

const SAVED: &str = "Saved";

fn app() -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.session.execute("file.new", json!({"width": 200, "height": 200})).unwrap();
    app.sync_views();
    app.ui.tool = Tool::PathSelection;
    app.ui.extras.snap = false;
    app
}

fn event(app: &mut PhotocraftApp, event: ToolEvent) -> ToolHostResponse {
    tool_event_response(app, event, Modifiers::NONE)
}

fn drag_to(app: &mut PhotocraftApp, [x, y]: [f64; 2]) -> ToolHostResponse {
    event(app, ToolEvent::Move { x, y, pressure: 1.0 })
}

fn path(app: &PhotocraftApp, saved: bool) -> &Path {
    let st = app.session.active().unwrap();
    if saved {
        return &st.doc.paths.iter().find(|path| path.name == SAVED).unwrap().path;
    }
    let LayerContent::Shape(shape) = &st.doc.layer(st.active_layer.unwrap()).unwrap().content else { panic!("expected a shape layer") };
    &shape.path
}

#[test]
fn path_selection_readout_matches_the_shape_and_saved_path_release() {
    for (saved, end, offset, arrows) in [(false, [90.4, 34.8], [50.0, -5.0], ["→", "↑"]), (true, [90.4, 40.2], [50.0, 0.0], ["→", "↓"])] {
        let mut app = app();
        if saved {
            app.run("path.set", json!({"name": SAVED, "path": {"subpaths": [{"closed": true, "knots": [[40,20],[80,20],[80,60],[40,60]]}]}})).unwrap();
            app.ui.selected_path = Some(SAVED.into());
        } else {
            app.run("shape.create", json!({"kind": "rect", "rect": [20, 20, 60, 60], "fill": "#ff0000"})).unwrap();
        }
        let original = path(&app, saved).clone();
        let revision = app.session.active().unwrap().revision;
        assert!(event(&mut app, ToolEvent::Down { x: 40.0, y: 40.0, pressure: 1.0 }).readout.is_none());
        assert!(drag_to(&mut app, [40.2, 40.0]).readout.is_none());
        let readout = drag_to(&mut app, end).readout.expect("the moved path requests a readout");
        assert!(readout.at.distance(testing::to_screen(&app, end)) < 1.0);
        let units = Env::of_root(app.ctx()).units();
        let expected = arrows.into_iter().zip(offset.map(|v: f64| units.text(UnitKind::Pixels, v.abs(), 1..=1))).collect::<Vec<_>>();
        let rows = readout.rows.iter().map(|(label, value)| (label.as_str(), value.clone())).collect::<Vec<_>>();
        assert_eq!(rows, expected);
        assert_eq!(path(&app, saved), &original);
        assert_eq!(app.session.active().unwrap().revision, revision);
        assert!(event(&mut app, ToolEvent::Up { x: end[0], y: end[1] }).readout.is_none());
        assert_eq!(path(&app, saved), &original.transform(&Affine::translate(offset[0], offset[1])));
        assert!(drag_to(&mut app, end).readout.is_none());
    }
}

#[test]
fn path_selection_readout_uses_the_region_decimal_with_english_unit_words() {
    let env = Env::of_root(&egui::Context::default());
    let german = Units::new(Arc::new(Format::from_tag("de")), env.words(), Arc::new(Words::english()), PointSize::PostScript);
    let rows = path_selection_readout(&german, [50.0, -5.0]);
    assert_eq!(rows[0].1, "50,0 px");
    assert_eq!(rows[1].1, "5,0 px");
    assert_eq!(path_selection_readout(&german, [50.0, 0.0])[1].1, "0,0 px");
}

#[test]
fn path_selection_shows_no_readout_without_a_target_or_after_the_owner_changes() {
    let mut app = app();
    let _ = event(&mut app, ToolEvent::Down { x: 40.0, y: 40.0, pressure: 1.0 });
    assert!(drag_to(&mut app, [65.0, 60.0]).readout.is_none());
    let _ = event(&mut app, ToolEvent::Up { x: 65.0, y: 60.0 });

    app.run("shape.create", json!({"kind": "rect", "rect": [20, 20, 60, 60], "fill": "#ff0000"})).unwrap();
    let original = path(&app, false).clone();
    let _ = event(&mut app, ToolEvent::Down { x: 40.0, y: 40.0, pressure: 1.0 });
    assert!(drag_to(&mut app, [65.0, 60.0]).readout.is_some());
    app.session.execute("path.set", json!({"name": SAVED, "path": {"subpaths": [{"closed": true, "knots": [[0,0],[10,0],[10,10],[0,10]]}]}})).unwrap();
    assert!(drag_to(&mut app, [70.0, 63.0]).readout.is_none_or(|readout| readout.rows.is_empty()));
    assert!(event(&mut app, ToolEvent::Up { x: 70.0, y: 63.0 }).readout.is_none());
    assert_eq!(path(&app, false), &original);
}
