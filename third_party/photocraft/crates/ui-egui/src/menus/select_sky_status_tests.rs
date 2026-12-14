use craft::ui::runtime::commands::{CommandRef, FirePhase, FireSource, Fired};
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;

#[test]
fn select_sky_menu_explains_an_empty_result_and_clears_it_after_success() {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.background_jobs = true;
    app.run("file.new", json!({"width": 96, "height": 80})).unwrap();
    app.session.execute("edit.fill", json!({"color": "#504020"})).unwrap();
    app.session.execute("select.rect", json!({"x": 10, "y": 60, "width": 12, "height": 10})).unwrap();
    let ctx = app.ctx().clone();
    let click = |app: &mut PhotocraftApp| {
        let item = Fired::new(CommandRef::new("select.sky"), FireSource::Menu, FirePhase::Press, 0.0);
        crate::shortcut_dispatch::run_fired(app, &ctx, &[item]);
    };
    let st = app.session.active().unwrap();
    let (old_selection, old_history) = (st.doc.selection.clone(), st.history.past_len());

    click(&mut app);
    assert_eq!(app.ui.status, tl!("No sky was detected"));
    assert!(!app.ui.status_error);
    assert!(!app.dialog_open());
    let st = app.session.active().unwrap();
    assert_eq!(st.doc.selection, old_selection);
    assert_eq!(st.history.past_len(), old_history);

    app.session
        .edit("Paint sky", |doc, active| {
            let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
            let blue = photocraft_raster::from_rgba(&surface.format(), [0.30, 0.65, 0.95, 1.0]);
            surface.fill_rect(Rect::new(0, 0, 96, 46), &blue);
            Ok(())
        })
        .unwrap();
    let before_sky = app.session.active().unwrap().history.past_len();
    click(&mut app);
    let st = app.session.active().unwrap();
    let sky = st.doc.selection.as_ref().unwrap();
    assert!(sky.sample_channel(24, 12, 0) > 0.9);
    assert!(sky.sample_channel(15, 65, 0) < 0.1);
    assert_eq!(st.history.past_len(), before_sky + 1);
    assert!(app.ui.status.is_empty());
    app.session.undo();
    assert_eq!(app.session.active().unwrap().doc.selection, old_selection);
}
