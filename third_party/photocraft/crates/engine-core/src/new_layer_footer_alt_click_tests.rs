//! #20886: the Layers panel's Alt+click New Layer dialog places the layer where Layer › New › Layer...
//! does. Fixture, top to bottom: Out (top level), Artboard 2 holding A2in, Artboard 1 holding the
//! group A1grp (with A1g), A1in and A1bg.

use super::{CMD, FOOTER_CTRL, FOOTER_ORIGIN};
use crate::Session;
use photocraft_doc::{Artboard, Layer, LayerContent, LayerId, Locks, PixelFormat, Rect};
use serde_json::{Value, json};

struct Ids {
    out: LayerId,
    a2: LayerId,
    a2in: LayerId,
    a1: LayerId,
    a1grp: LayerId,
    a1in: LayerId,
    a1bg: LayerId,
}

fn pixels(name: &str) -> Layer {
    Layer::raster(name, PixelFormat::RGBA8)
}

fn group(name: &str, children: Vec<Layer>, expanded: bool, board: Option<Rect>) -> Layer {
    let mut layer = Layer::group(name, children);
    let LayerContent::Group(g) = &mut layer.content else { panic!("the group fixture must hold a group") };
    g.expanded = expanded;
    g.artboard = board.map(Artboard::new);
    layer
}

/// The issue's document; `a1_open` and `grp_open` expand Artboard 1 and A1grp, `a1_locks` and
/// `a1_visible` set Artboard 1's locks and eye.
fn setup(a1_open: bool, grp_open: bool, a1_locks: Locks, a1_visible: bool) -> (Session, Ids) {
    let (out, a2in, a1in, a1bg) = (pixels("Out"), pixels("A2in"), pixels("A1in"), pixels("A1bg"));
    let a1grp = group("A1grp", vec![pixels("A1g")], grp_open, None);
    let a2 = group("Artboard 2", vec![a2in.clone()], true, Some(Rect::new(16, 0, 32, 16)));
    let mut a1 = group("Artboard 1", vec![a1bg.clone(), a1in.clone(), a1grp.clone()], a1_open, Some(Rect::new(0, 0, 16, 16)));
    a1.locks = a1_locks;
    a1.visible = a1_visible;
    let ids = Ids { out: out.id, a2: a2.id, a2in: a2in.id, a1: a1.id, a1grp: a1grp.id, a1in: a1in.id, a1bg: a1bg.id };
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 32, "height": 16})).unwrap();
    s.edit("Fixture layers", |doc, active| {
        *active = Some(out.id);
        doc.layers = vec![a1, a2, out].into();
        Ok(())
    })
    .unwrap();
    (s, ids)
}

/// Selects `pick(ids)` in click order (the last is active), runs New Layer with `params` and
/// returns the new layer's path; checks it is one "New Layer" history state, an empty layer.
fn place(fixture: impl Fn() -> (Session, Ids), pick: &dyn Fn(&Ids) -> Vec<LayerId>, params: Value) -> Vec<usize> {
    let (mut s, ids) = fixture();
    let layers: Vec<_> = pick(&ids).iter().map(|id| id.0).collect();
    s.execute("layer.select", json!({"layers": layers})).unwrap();
    let before = s.active().unwrap().history.past_len();
    s.precheck(CMD, &params).unwrap();
    let id = LayerId(s.execute(CMD, params).unwrap()["layer"].as_u64().unwrap());
    let state = s.active().unwrap();
    assert_eq!(state.history.past_len(), before + 1);
    assert_eq!(state.history.undo_label(), Some("New Layer"));
    assert!(state.doc.layer(id).and_then(Layer::surface).is_some_and(|px| px.content_bounds().is_empty()), "an empty layer");
    state.doc.path_of(id).unwrap()
}

/// The menu's and Alt+click's placements, which must agree.
fn both(fixture: impl Fn() -> (Session, Ids) + Copy, pick: &dyn Fn(&Ids) -> Vec<LayerId>) -> Vec<usize> {
    let menu = place(fixture, pick, json!({}));
    let footer = place(fixture, pick, json!({(FOOTER_ORIGIN): true}));
    assert_eq!(footer, menu, "Alt+click places the layer where Layer › New › Layer... does");
    menu
}

fn open() -> (Session, Ids) {
    setup(true, true, Locks::default(), true)
}

fn collapsed_a1() -> (Session, Ids) {
    setup(false, true, Locks::default(), true)
}

fn collapsed_grp() -> (Session, Ids) {
    setup(true, false, Locks::default(), true)
}

#[test]
fn collapsed_artboard_active_puts_the_layer_directly_above_it_at_the_top_level() {
    let path = both(collapsed_a1, &|i| vec![i.a1]);
    // Bottom to top: Artboard 1, the new layer, Artboard 2, Out.
    assert_eq!(path, [1]);
}

#[test]
fn several_selected_layers_follow_the_topmost_one_whatever_the_click_order() {
    // A2in then A1in: inside Artboard 2, above A2in.
    assert_eq!(both(open, &|i| vec![i.a2in, i.a1in]), [1, 1]);
    // Out then A1bg: top level, above Out.
    assert_eq!(both(open, &|i| vec![i.out, i.a1bg]), [3]);
    // Artboard 2 then A1in: inside Artboard 2, at its top.
    assert_eq!(both(open, &|i| vec![i.a2, i.a1in]), [1, 1]);
    // A2in then collapsed Artboard 1: inside Artboard 2, above A2in.
    assert_eq!(both(collapsed_a1, &|i| vec![i.a2in, i.a1]), [1, 1]);
    // Collapsed A1grp then A1in: inside Artboard 1, above A1grp.
    assert_eq!(both(collapsed_grp, &|i| vec![i.a1grp, i.a1in]), [0, 3]);
}

#[test]
fn cases_that_already_matched_keep_their_placement() {
    // One layer active inside Artboard 1, at the top of Artboard 2, and outside every artboard.
    assert_eq!(both(open, &|i| vec![i.a1in]), [0, 2]);
    assert_eq!(both(open, &|i| vec![i.a2in]), [1, 1]);
    assert_eq!(both(open, &|i| vec![i.out]), [3]);
    // A collapsed group inside an artboard: above it, on the board.
    assert_eq!(both(collapsed_grp, &|i| vec![i.a1grp]), [0, 3]);
    // Locked and hidden collapsed artboards take the layer at their top, as before.
    let locked = || setup(false, true, Locks { all: true, ..Locks::default() }, true);
    assert_eq!(both(locked, &|i| vec![i.a1]), [0, 3]);
    let hidden = || setup(false, true, Locks::default(), false);
    assert_eq!(both(hidden, &|i| vec![i.a1]), [0, 3]);
}

#[test]
fn ctrl_click_below_keeps_the_active_layer_anchor() {
    // Not measured with Alt: below the active layer, not the topmost selected one.
    let path = place(open, &|i| vec![i.a2in, i.a1in], json!({"position": "below"}));
    assert_eq!(path, [0, 1]);
}

#[test]
fn ctrl_alt_click_keeps_the_active_layer_placement() {
    // Not measured (Ctrl with Alt): the dialog still places as before #20886, beside the active
    // layer, not the topmost selected one. Out then A1in: above A1in, inside Artboard 1.
    let pick = |i: &Ids| vec![i.out, i.a1in];
    let ctrl_alt = place(open, &pick, json!({(FOOTER_ORIGIN): true, (FOOTER_CTRL): true}));
    let alt = place(open, &pick, json!({(FOOTER_ORIGIN): true}));
    let (s, ids) = open();
    let a1in = s.active().unwrap().doc.path_of(ids.a1in).unwrap();
    assert_eq!(ctrl_alt[..ctrl_alt.len() - 1], a1in[..a1in.len() - 1], "on A1in's artboard");
    assert_eq!(ctrl_alt.last().copied(), a1in.last().map(|k| k + 1), "directly above A1in");
    assert_ne!(ctrl_alt, alt, "Alt alone follows the topmost selected layer");
}

#[test]
fn a_neutral_filled_alt_click_layer_on_an_active_open_artboard_keeps_its_placement_above_it() {
    // Not measured for Alt+click: the footer's neutral layer stays above the open, off-centre
    // Artboard 1 at the top level, as before #20886; the menu puts it at the board's top (#19648).
    let pick = |i: &Ids| vec![i.a1];
    let params = |footer: bool| {
        let mut p = json!({"mode": "Overlay", "fillNeutral": true});
        if footer {
            p[FOOTER_ORIGIN] = json!(true);
        }
        p
    };
    let (s, ids) = open();
    let board = s.active().unwrap().doc.path_of(ids.a1).unwrap();
    let footer = place_filled(pick, params(true));
    assert_eq!(footer.len(), 1, "top level, outside every artboard");
    assert_eq!(footer[0], board[0] + 1, "directly above Artboard 1");
    let menu = place_filled(pick, params(false));
    assert!(menu.len() > 1 && menu[0] == board[0], "the menu still puts it inside Artboard 1");
}

fn place_filled(pick: impl Fn(&Ids) -> Vec<LayerId>, params: Value) -> Vec<usize> {
    let (mut s, ids) = open();
    let layers: Vec<_> = pick(&ids).iter().map(|id| id.0).collect();
    s.execute("layer.select", json!({"layers": layers})).unwrap();
    let id = LayerId(s.execute(CMD, params).unwrap()["layer"].as_u64().unwrap());
    s.active().unwrap().doc.path_of(id).unwrap()
}
