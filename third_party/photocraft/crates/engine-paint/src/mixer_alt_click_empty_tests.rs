//! #11955: a Mixer Brush Alt+click on a fully transparent area empties the brush load instead of
//! refusing and keeping the old load. Automatic Load after each stroke on (the measured case).
use crate::Session;
use serde_json::json;

const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const RED: [f32; 4] = [220.0 / 255.0, 30.0 / 255.0, 30.0 / 255.0, 1.0];

/// A white Background, an empty pixel layer "Paint" on top (active), foreground black, Sample All
/// Layers off and Load after each stroke on.
fn session() -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width":96,"height":64,"background":"#ffffff"})).unwrap();
    s.execute("layer.new.layer", json!({"name":"Paint"})).unwrap();
    s.tools.foreground = BLACK;
    s.execute("tools.setBrush", json!({"brush":{"mixer":{"loadAfterStroke":true,"sampleAllLayers":false}}})).unwrap();
    s.execute("brush.mixer.load", json!({})).unwrap();
    s
}

/// The highest alpha on the active layer.
fn max_alpha(s: &Session) -> f32 {
    let st = s.active().unwrap();
    let surface = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    let mut most = 0.0f32;
    for y in 0..64 {
        for x in 0..96 {
            most = most.max(surface.rgba(x, y)[3]);
        }
    }
    most
}

fn stroke(s: &mut Session, y: f64) {
    s.execute("paint.mixerBrush", json!({"points":[[10.0,y],[86.0,y]],"size":10,"wet":0,"load":100,"mix":0,"flow":100})).unwrap();
}

/// The Alt+click returns Ok, empties the reservoir like Clean Brush does, and leaves the document
/// and its history alone.
#[test]
fn empty_alt_click_empties_the_load_without_an_error() {
    let mut s = session();
    assert_eq!(s.tools.mixer.reservoir, Some(BLACK));
    let doc = s.active().unwrap().doc.clone();
    let history = s.active().unwrap().history.past_len();
    s.execute("brush.mixer.sample", json!({"points":[[48,32]],"size":20})).unwrap();
    let mixer = &s.tools.mixer;
    assert_eq!((mixer.reservoir, mixer.amount, mixer.pickup, mixer.sampled_over), (None, 0.0, None, None));
    assert_eq!(mixer.next_load(BLACK), None, "the next stroke starts with an empty brush");
    assert!(std::sync::Arc::ptr_eq(&s.active().unwrap().doc, &doc));
    assert_eq!(s.active().unwrap().history.past_len(), history);
}

/// The next stroke, and the one after the automatic reload, paint nothing on the empty layer; a new
/// foreground colour or Load Brush makes strokes paint again.
#[test]
fn strokes_after_an_empty_alt_click_paint_nothing_until_a_new_load() {
    let mut s = session();
    s.execute("brush.mixer.sample", json!({"points":[[48,32]],"size":20})).unwrap();
    stroke(&mut s, 16.0);
    assert_eq!(max_alpha(&s), 0.0, "the first stroke after the empty Alt+click paints nothing");
    stroke(&mut s, 32.0);
    assert_eq!(max_alpha(&s), 0.0, "Load after each stroke reloads the empty sample");

    s.tools.foreground = RED;
    stroke(&mut s, 48.0);
    let st = s.active().unwrap();
    let px = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(48, 48);
    assert!(px[3] > 0.99 && (px[0] - RED[0]).abs() < 0.01, "a new foreground colour paints again: {px:?}");

    let mut s = session();
    s.execute("brush.mixer.sample", json!({"points":[[48,32]],"size":20})).unwrap();
    s.execute("brush.mixer.load", json!({})).unwrap();
    stroke(&mut s, 16.0);
    assert!(max_alpha(&s) > 0.99, "Load Brush paints the foreground again");
}

/// An Alt+click on an opaque area still loads that colour, as before.
#[test]
fn opaque_alt_click_still_loads_the_sampled_colour() {
    let mut s = session();
    s.edit("red", |doc, id| {
        let (surface, _) = crate::channel_cmds::target_surface(doc, *id, &json!({}))?;
        surface.fill_rect(photocraft_geom::Rect::new(0, 0, 48, 64), &RED);
        Ok(())
    })
    .unwrap();
    s.execute("brush.mixer.sample", json!({"points":[[20,32]],"size":20})).unwrap();
    let loaded = s.tools.mixer.reservoir.unwrap();
    assert!((0..3).all(|k| (loaded[k] - RED[k]).abs() < 1e-3), "{loaded:?}");
    stroke(&mut s, 8.0);
    let st = s.active().unwrap();
    let px = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(70, 8);
    assert!(px[3] > 0.99 && (px[0] - RED[0]).abs() < 0.01, "the sampled red paints: {px:?}");
}
