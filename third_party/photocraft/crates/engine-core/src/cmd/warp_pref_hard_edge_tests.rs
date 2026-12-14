//! #17578: Preferences › General › Image Interpolation at Nearest Neighbor turns off the
//! antialiasing of a warped pixel layer's outline; the interior stays as with any other value.

use super::*;

const W: i32 = 400;
const H: i32 = 300;

/// The reference test document: a grey 200x150 layer with black lines every 10 px over white.
fn session(pref: &str) -> Session {
    session_in(pref, "rgb", 8)
}

/// [`session`] in another colour mode and depth.
fn session_in(pref: &str, mode: &str, depth: u32) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": W, "height": H, "mode": mode, "depth": depth})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("fill", |doc, active| {
        let surface = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let grey = photocraft_raster::from_rgba(&surface.format(), [0.5, 0.5, 0.5, 1.0]);
        let black = photocraft_raster::from_rgba(&surface.format(), [0.0, 0.0, 0.0, 1.0]);
        surface.fill_rect(Rect::new(100, 75, 300, 225), &grey);
        for k in 0..20 {
            surface.fill_rect(Rect::new(100 + 10 * k, 75, 101 + 10 * k, 225), &black);
        }
        for k in 0..15 {
            surface.fill_rect(Rect::new(100, 75 + 10 * k, 300, 76 + 10 * k), &black);
        }
        Ok(())
    })
    .unwrap();
    s.execute("prefs.set", json!({"path": "general.imageInterpolation", "value": pref})).unwrap();
    s
}

/// A mesh drag: the 1x1 grid over the layer with its top-left corner pulled 15 px left, 12 px up.
fn dragged_corner() -> Value {
    let rect = [100.0, 75.0, 300.0, 225.0];
    let mut mesh = BezierMesh::identity(rect, 1, 1);
    mesh.points[0] = [mesh.points[0][0] - 15.0, mesh.points[0][1] - 12.0];
    json!({"warp": serde_json::to_value(Warp::custom(mesh, rect)).unwrap()})
}

fn arc() -> Value {
    json!({"style": "arc", "bend": 50})
}

/// The layer's RGBA pixels over the canvas after `warp` sampled with `interp` under `pref`.
fn warped(pref: &str, warp: Value, interp: &str) -> Vec<[f32; 4]> {
    warped_in(session(pref), warp, interp)
}

/// [`warped`] on the document `s`; the pixels padded to four channels.
fn warped_in(mut s: Session, warp: Value, interp: &str) -> Vec<[f32; 4]> {
    let mut p = warp;
    p["rect"] = json!([100, 75, 300, 225]);
    p["interpolation"] = json!(interp);
    s.execute("edit.transform.warp", p).unwrap();
    let st = s.active().unwrap();
    let surface = st.doc.layer(st.active_layer.unwrap()).unwrap().surface().unwrap();
    (0..H)
        .flat_map(|y| {
            (0..W).map(move |x| {
                let px = surface.pixel(x, y);
                let mut out = [0.0; 4];
                out[3] = px.last().copied().unwrap_or(0.0);
                for (o, v) in out.iter_mut().zip(&px[..px.len() - 1]) {
                    *o = *v;
                }
                out
            })
        })
        .collect()
}

/// Whether every pixel within 3 px of pixel `o` is opaque.
fn interior(px: &[[f32; 4]], o: usize) -> bool {
    let (x, y) = ((o % W as usize) as i32, (o / W as usize) as i32);
    (-3..=3).all(|dy| {
        (-3..=3).all(|dx| {
            let (u, v) = (x + dx, y + dy);
            (0..W).contains(&u) && (0..H).contains(&v) && px[(v * W + u) as usize][3] >= 1.0 - 0.5 / 255.0
        })
    })
}

fn partial(px: &[[f32; 4]]) -> usize {
    px.iter().filter(|p| p[3] > 0.5 / 255.0 && p[3] < 1.0 - 0.5 / 255.0).count()
}

#[test]
fn nearest_neighbor_preference_gives_a_hard_outline_with_the_same_interior() {
    for (name, warp) in [("arc", arc()), ("mesh", dragged_corner())] {
        for interp in ["bilinear", "bicubic"] {
            let soft = warped("bilinear", warp.clone(), interp);
            let hard = warped("nearestNeighbor", warp.clone(), interp);
            assert!(partial(&soft) > 0, "{name} {interp}: the Bilinear preference antialiases the outline");
            assert_eq!(partial(&hard), 0, "{name} {interp}: Nearest Neighbor leaves no partly transparent pixel");
            // The interior: pixels whose samples stay clear of the outline (bicubic reads 2 px out).
            let inside: Vec<usize> = (0..soft.len()).filter(|&o| interior(&soft, o)).collect();
            let differ = inside.iter().filter(|&&o| soft[o] != hard[o]).count();
            assert!(inside.len() > 20_000, "{name} {interp}: the layer has an interior");
            assert_eq!(differ, 0, "{name} {interp}: interior pixels are the same under both preferences");
            let covered = |px: &[[f32; 4]]| px.iter().filter(|p| p[3] > 0.0).count();
            assert!(covered(&hard) <= covered(&soft), "{name} {interp}: the hard outline adds no pixel past the soft one");
        }
    }
}

#[test]
fn every_other_preference_keeps_the_antialiased_outline() {
    let bilinear = warped("bilinear", arc(), "bicubic");
    for pref in ["bicubicAutomatic", "bicubic", "bicubicSmoother", "bicubicSharper", "preserveDetails"] {
        assert!(warped(pref, arc(), "bicubic") == bilinear, "{pref}: the same antialiased result as Bilinear");
    }
}

#[test]
fn free_transform_nearest_neighbor_stays_hard_whatever_the_preference() {
    for pref in ["bilinear", "bicubicAutomatic", "nearestNeighbor"] {
        assert_eq!(partial(&warped(pref, arc(), "nearest")), 0, "{pref}: Nearest Neighbor sampling has a hard outline");
    }
}

#[test]
fn unmeasured_formats_keep_the_antialiased_outline() {
    for (mode, depth) in [("rgb", 32), ("grayscale", 8)] {
        let soft = warped_in(session_in("bilinear", mode, depth), arc(), "bilinear");
        let pref_nearest = warped_in(session_in("nearestNeighbor", mode, depth), arc(), "bilinear");
        assert!(partial(&soft) > 0, "{mode} {depth}: the outline is antialiased");
        assert!(pref_nearest == soft, "{mode} {depth}: the Nearest Neighbor preference changes nothing");
    }
}
