use super::*;

fn setup() -> (Box<PhotocraftApp>, LayerId, LayerId) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 32, "height": 32})).unwrap();
    let mut layer = || LayerId(app.run("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
    let lower = layer();
    let upper = layer();
    (app, lower, upper)
}

fn commit(app: &mut PhotocraftApp, fill: bool, before: f64, after: f64) {
    let event = EditEvent::set(Mixed::Same(before), after, (if fill { "Fill" } else { "Opacity" }).into(), None);
    let edit = if fill { LayerPropertyEdit::Fill(event) } else { LayerPropertyEdit::Opacity(event) };
    let ctx = app.ctx().clone();
    apply_layers_events(app, &ctx, vec![LayersEvent::Properties(edit)]);
}

fn steps(app: &PhotocraftApp) -> usize {
    app.session.active().unwrap().history.past_len()
}

fn value(app: &PhotocraftApp, id: LayerId, fill: bool) -> f32 {
    let layer = app.session.active().unwrap().doc.layer(id).unwrap();
    if fill { layer.fill_opacity } else { layer.opacity }
}

#[test]
fn consecutive_opacity_or_fill_commits_undo_and_redo_together() {
    for (fill, label) in [(false, "Master Opacity Change"), (true, "Fill Opacity Change")] {
        let (mut app, _, upper) = setup();
        let before = steps(&app);
        commit(&mut app, fill, 100.0, 75.0);
        commit(&mut app, fill, 75.0, 50.0);
        commit(&mut app, fill, 50.0, 25.0);
        assert_eq!(steps(&app), before + 1);
        assert_eq!(app.session.active().unwrap().history.undo_label(), Some(label));
        assert_eq!(value(&app, upper, fill), 0.25);

        app.run("edit.undo", json!({})).unwrap();
        assert_eq!(value(&app, upper, fill), 1.0);
        app.run("edit.redo", json!({})).unwrap();
        assert_eq!(value(&app, upper, fill), 0.25);

        commit(&mut app, fill, 25.0, 50.0);
        assert_eq!(steps(&app), before + 2, "redo ends the sequence");
    }
}

#[test]
fn consecutive_commits_separate_different_layers_properties_and_commands() {
    let (mut app, lower, upper) = setup();
    let before = steps(&app);
    commit(&mut app, false, 100.0, 75.0);
    app.run("layer.select", json!({"layer": lower.0})).unwrap();
    commit(&mut app, false, 100.0, 50.0);
    assert_eq!(steps(&app), before + 2);
    assert_eq!(value(&app, upper, false), 0.75);
    assert_eq!(value(&app, lower, false), 0.50);

    commit(&mut app, true, 100.0, 75.0);
    commit(&mut app, false, 50.0, 25.0);
    assert_eq!(steps(&app), before + 4);

    app.run("layer.setProps", json!({"name": "Renamed"})).unwrap();
    commit(&mut app, false, 25.0, 50.0);
    assert_eq!(steps(&app), before + 6);
    app.run("edit.undo", json!({})).unwrap();
    assert_eq!(value(&app, lower, false), 0.25);
}

#[test]
fn selecting_away_and_back_ends_the_sequence_without_a_history_step() {
    let (mut app, lower, upper) = setup();
    let before = steps(&app);
    commit(&mut app, false, 100.0, 75.0);
    for layer in [lower, upper] {
        app.run("layer.select", json!({"layer": layer.0})).unwrap();
    }
    assert_eq!(steps(&app), before + 1);
    commit(&mut app, false, 75.0, 50.0);
    assert_eq!(steps(&app), before + 2);
}

#[test]
fn reselecting_the_active_layer_ends_the_sequence_without_a_history_step() {
    for fill in [false, true] {
        let (mut app, _, upper) = setup();
        let before = steps(&app);
        commit(&mut app, fill, 100.0, 75.0);
        app.run("layer.select", json!({"layer": upper.0})).unwrap();
        assert_eq!(steps(&app), before + 1);

        commit(&mut app, fill, 75.0, 50.0);
        commit(&mut app, fill, 50.0, 25.0);
        assert_eq!(steps(&app), before + 2);
        app.run("edit.undo", json!({})).unwrap();
        assert_eq!(value(&app, upper, fill), 0.75);
    }
}

#[test]
fn a_direct_reselection_of_the_active_layer_ends_the_sequence() {
    // A tool (the Type tool's click) selects through the session, not the `layer.select` command:
    // no journal entry and no active-layer change, only the document revision moves.
    let (mut app, _, upper) = setup();
    let before = steps(&app);
    commit(&mut app, false, 100.0, 75.0);
    app.session.select_layer(upper).unwrap();
    commit(&mut app, false, 75.0, 50.0);
    assert_eq!(steps(&app), before + 2);
    app.run("edit.undo", json!({})).unwrap();
    assert_eq!(value(&app, upper, false), 0.75);
}
