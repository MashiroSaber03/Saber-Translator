//! #17431: the Random Fill script of Edit › Fill › Pattern scatters the pattern tile at random places, sizes (between
//! the two scale factors, in either order) and, with Rotate pattern on, angles. Without a path the tiles spread over the
//! whole area (about 73 % covered at the factory values); with a selected path (`path`) they stay within Max distance
//! from path of it. Like every script it fills the active layer inside the selection with Fill's Mode and Opacity, as
//! one history state.

use serde_json::{Value, json};

use crate::Session;

/// The probe tile: 40 x 30, left half red, right half blue, the bottom-right 20 x 15 quarter green.
fn define_probe(s: &mut Session, mode: &str, depth: u32) {
    s.execute("file.new", json!({"width": 40, "height": 30, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    for (rect, color) in [([0, 0, 20, 30], "#ff0000"), ([20, 0, 20, 15], "#0000ff"), ([20, 15, 20, 15], "#00ff00")] {
        s.execute("select.rect", json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]})).unwrap();
        s.execute("edit.fill", json!({"contents": "color", "color": color})).unwrap();
    }
    s.execute("edit.definePattern", json!({"name": "probe", "rect": [0, 0, 40, 30]})).unwrap();
}

/// A 600 x 400 white document of `mode` / `depth` with an empty pixel layer on top (active), the probe defined and the
/// saved path "Line", an open straight segment from (50, 200) to (550, 200).
fn session_in(mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    define_probe(&mut s, mode, depth);
    s.execute("file.new", json!({"width": 600, "height": 400, "mode": mode, "depth": depth, "background": "white"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.execute("path.set", json!({"name": "Line", "path": {"subpaths": [{"closed": false, "knots": [[50, 200], [550, 200]]}]}})).unwrap();
    s
}

fn session() -> Session {
    session_in("rgb", 8)
}

/// Random Fill with the factory values and `extra` on top.
fn random(extra: Value) -> Value {
    let mut p = json!({"contents": "pattern", "pattern": "probe", "script": "randomFill"});
    for (k, v) in extra.as_object().into_iter().flatten() {
        p[k] = v.clone();
    }
    p
}

fn pixel(s: &Session, x: i32, y: i32) -> [f32; 4] {
    let st = s.active().unwrap();
    st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap().rgba(x, y)
}

/// Every painted pixel of the 600 x 400 canvas.
fn painted(s: &Session) -> Vec<(i32, i32)> {
    (0..400).flat_map(|y| (0..600).map(move |x| (x, y))).filter(|&(x, y)| pixel(s, x, y)[3] > 0.0).collect()
}

/// The share of the canvas that is painted.
fn coverage(s: &Session) -> f64 {
    painted(s).len() as f64 / (600.0 * 400.0)
}

/// How far the centre of pixel (x, y) lies from the "Line" segment.
fn from_line((x, y): (i32, i32)) -> f64 {
    let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
    let nx = px.clamp(50.0, 550.0);
    (px - nx).hypot(py - 200.0)
}

fn undo_label(s: &Session) -> Option<String> {
    s.active().unwrap().history.undo_label().map(str::to_string)
}

#[test]
fn without_a_path_the_tiles_cover_about_three_quarters_of_the_canvas() {
    for seed in [1, 2, 3, 17, 4242] {
        let mut s = session();
        let r = s.execute("edit.fill", random(json!({"seed": seed}))).unwrap();
        assert_eq!(r["script"], "randomFill");
        let c = coverage(&s);
        assert!((0.60..=0.85).contains(&c), "seed {seed}: {:.1} % covered", c * 100.0);
        // Spread over the whole canvas, edges included.
        for corner in [(2, 2), (597, 2), (2, 397), (597, 397)] {
            let near = (corner.0 - 60..corner.0 + 60)
                .any(|x| (corner.1 - 60..corner.1 + 60).any(|y| (0..600).contains(&x) && (0..400).contains(&y) && pixel(&s, x, y)[3] > 0.0));
            assert!(near, "seed {seed}: tiles near {corner:?}");
        }
    }
}

#[test]
fn density_sets_how_thickly_the_tiles_lie() {
    let cover = |density: f64| {
        let mut s = session();
        s.execute("edit.fill", random(json!({"density": density}))).unwrap();
        coverage(&s)
    };
    let (thin, factory, thick) = (cover(0.1), cover(2.0), cover(10.0));
    assert!(thin < factory && factory < thick, "{thin} < {factory} < {thick}");
    assert!(thin > 0.0, "the thinnest density still places tiles on a 600 x 400 canvas");
}

#[test]
fn with_a_selected_path_every_tile_stays_within_max_distance_of_it() {
    // A tile reaches at most half its diagonal (at the largest scale) past its centre.
    let half_diagonal = 0.5 * 40f64.hypot(30.0);
    for (distance, seed) in [(20.0, 1), (20.0, 9), (0.0, 1), (100.0, 5)] {
        let mut s = session();
        s.execute("edit.fill", random(json!({"path": "Line", "maxDistanceFromPath": distance, "seed": seed}))).unwrap();
        let px = painted(&s);
        assert!(!px.is_empty(), "d {distance}: painted");
        let far = px.iter().map(|&p| from_line(p)).fold(0.0, f64::max);
        assert!(far <= distance + half_diagonal + 1.0, "d {distance} seed {seed}: a pixel {far:.1} px from the path");
        // Tiles along the whole path, start to end.
        assert!(px.iter().any(|p| p.0 < 120) && px.iter().any(|p| p.0 > 480), "d {distance}: along the whole path");
    }
    // A larger Max distance spreads the tiles further from the path.
    let reach = |distance: f64| {
        let mut s = session();
        s.execute("edit.fill", random(json!({"path": "Line", "maxDistanceFromPath": distance}))).unwrap();
        painted(&s).iter().map(|&p| from_line(p)).fold(0.0, f64::max)
    };
    assert!(reach(100.0) > reach(20.0) + 40.0);
}

#[test]
fn the_work_path_and_a_shape_path_can_be_the_selected_path() {
    let mut s = session();
    s.execute("path.set", json!({"path": {"subpaths": [{"closed": false, "knots": [[300, 20], [300, 380]]}]}})).unwrap();
    s.execute("edit.fill", random(json!({"path": "work", "maxDistanceFromPath": 0}))).unwrap();
    let px = painted(&s);
    assert!(!px.is_empty());
    assert!(px.iter().all(|p| (f64::from(p.0) + 0.5 - 300.0).abs() <= 26.0), "the tiles follow the vertical work path");
}

#[test]
fn rotate_pattern_off_keeps_the_tiles_upright() {
    // Centred on the line at y 200, an upright 40 x 30 tile reaches 15 px up and down; a turned one up to 25.
    let reach = |rotate: bool| {
        let mut s = session();
        let p = json!({"path": "Line", "maxDistanceFromPath": 0, "minimumScaleFactor": 1, "maximumScaleFactor": 1, "rotatePattern": rotate});
        s.execute("edit.fill", random(p)).unwrap();
        painted(&s).iter().map(|&(_, y)| (f64::from(y) + 0.5 - 200.0).abs()).fold(0.0, f64::max)
    };
    assert!(reach(false) <= 16.0, "upright: {}", reach(false));
    assert!(reach(true) > 17.0, "turned: {}", reach(true));
}

#[test]
fn the_scale_factors_size_the_tiles_and_work_in_either_order() {
    // Upright tiles on the line: their height shows their scale.
    let reach = |min: f64, max: f64| {
        let mut s = session();
        let p = json!({"path": "Line", "maxDistanceFromPath": 0, "minimumScaleFactor": min, "maximumScaleFactor": max, "rotatePattern": false});
        s.execute("edit.fill", random(p)).unwrap();
        painted(&s).iter().map(|&(_, y)| (f64::from(y) + 0.5 - 200.0).abs()).fold(0.0, f64::max)
    };
    assert!(reach(0.5, 0.5) <= 8.5, "half size: {}", reach(0.5, 0.5));
    assert!(reach(2.0, 2.0) > 25.0, "double size: {}", reach(2.0, 2.0));
    // A minimum above the maximum is the same range the other way round.
    let fill = |min: f64, max: f64| {
        let mut s = session();
        s.execute("edit.fill", random(json!({"minimumScaleFactor": min, "maximumScaleFactor": max, "seed": 7}))).unwrap();
        painted(&s)
    };
    assert_eq!(fill(1.0, 0.5), fill(0.5, 1.0));
}

#[test]
fn the_fill_stays_in_the_selection_with_mode_and_opacity_as_one_history_state() {
    let mut s = session();
    s.execute("select.rect", json!({"x": 100, "y": 100, "width": 200, "height": 150})).unwrap();
    s.execute("edit.fill", random(json!({"opacity": 50, "density": 10}))).unwrap();
    let px = painted(&s);
    assert!(!px.is_empty());
    assert!(px.iter().all(|&(x, y)| (100..300).contains(&x) && (100..250).contains(&y)), "inside the selection");
    assert!(px.iter().all(|&(x, y)| pixel(&s, x, y)[3] <= 0.51), "at half opacity");
    assert_eq!(undo_label(&s).as_deref(), Some("Fill"));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(painted(&s).is_empty(), "one history state");
    // The Mode applies too: Difference over white turns the red half of a tile cyan.
    let mut s = session();
    s.execute("edit.fill", json!({"contents": "color", "color": "#ffffff"})).unwrap();
    s.execute("edit.fill", random(json!({"mode": "difference", "colorRandomness": 0, "brightnessRandomness": 0}))).unwrap();
    let cyan = painted(&s).into_iter().any(|(x, y)| {
        let p = pixel(&s, x, y);
        p[0] < 0.05 && p[1] > 0.95 && p[2] > 0.95
    });
    assert!(cyan, "Difference over white");
}

#[test]
fn bad_values_are_errors_and_extreme_ones_never_panic() {
    let mut s = session();
    let before = undo_label(&s);
    for bad in [
        json!({"rotatePattern": 1}),
        json!({"rotatePattern": "yes"}),
        json!({"density": "thick"}),
        json!({"path": 3}),
        json!({"path": "No such path"}),
        json!({"maximumScaleFactor": [2]}),
    ] {
        assert!(s.execute("edit.fill", random(bad.clone())).is_err(), "{bad}");
    }
    assert_eq!(undo_label(&s), before, "nothing was filled");
    // Limits and past them: clamped, never a panic or a hang.
    for extreme in [
        json!({"density": 0.1}),
        json!({"density": 10, "minimumScaleFactor": 0.1, "maximumScaleFactor": 0.1}),
        json!({"density": 1e12, "minimumScaleFactor": -5, "maximumScaleFactor": 1e9}),
        json!({"density": -3}),
        json!({"minimumScaleFactor": 3, "maximumScaleFactor": 0.1}),
        json!({"path": "Line", "maxDistanceFromPath": 1e9, "seed": u64::MAX}),
        json!({"path": "Line", "maxDistanceFromPath": -1}),
    ] {
        s.execute("edit.fill", random(extreme.clone())).unwrap_or_else(|e| panic!("{extreme}: {e}"));
    }
    // A huge density is the 10 limit.
    let fill = |density: f64| {
        let mut s = session();
        s.execute("edit.fill", random(json!({"density": density}))).unwrap();
        painted(&s)
    };
    assert_eq!(fill(1e12), fill(10.0));
    // A path without length (one point, or none) places no tiles but still fills without error.
    let mut s = session();
    s.execute("path.set", json!({"name": "Dot", "path": {"subpaths": [{"closed": false, "knots": [[300, 200]]}]}})).unwrap();
    s.execute("path.set", json!({"name": "Empty", "path": {"subpaths": []}})).unwrap();
    for name in ["Dot", "Empty"] {
        s.execute("edit.fill", random(json!({"path": name}))).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    assert!(painted(&s).is_empty());
}

#[test]
fn random_fill_runs_in_every_mode_and_depth() {
    for (mode, depth) in [("rgb", 8), ("rgb", 16), ("rgb", 32), ("cmyk", 8), ("lab", 8), ("gray", 8), ("gray", 16)] {
        let mut s = session_in(mode, depth);
        s.execute("edit.fill", random(json!({}))).unwrap_or_else(|e| panic!("{mode}/{depth}: {e}"));
        let c = coverage(&s);
        assert!((0.5..0.95).contains(&c), "{mode}/{depth}: {c}");
        assert_eq!(undo_label(&s).as_deref(), Some("Fill"), "{mode}/{depth}");
    }
}

#[test]
fn a_long_subpath_off_the_canvas_takes_no_tiles_from_the_one_on_it() {
    let mut alone = session();
    alone.execute("edit.fill", random(json!({"path": "Line", "seed": 9}))).unwrap();
    // The same line after a subpath a billion pixels long, far left of the canvas.
    let mut s = session();
    let far = json!({"closed": false, "knots": [[-2e9, 200], [-1e9, 200]]});
    let line = json!({"closed": false, "knots": [[50, 200], [550, 200]]});
    s.execute("path.set", json!({"name": "Line", "path": {"subpaths": [far, line]}})).unwrap();
    s.execute("edit.fill", random(json!({"path": "Line", "seed": 9}))).unwrap();
    assert!(!painted(&alone).is_empty());
    assert_eq!(painted(&s), painted(&alone), "the line is filled as thickly as on its own");
}
