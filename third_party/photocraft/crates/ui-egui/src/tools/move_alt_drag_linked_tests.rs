//! #18137: an ⌥-drag of a layer with linked partners copies the partners too and moves only the copies, as the
//! reference application does; the originals stay where they were. Unlinked layers keep one block of copies above
//! the topmost selected layer.

use egui::Modifiers;
use photocraft_doc::LayerId;
use photocraft_geom::Rect;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ToolEvent, tool_event};
use crate::state::Tool;

/// A document with a Background and the layers `rects` above it (bottom to top), each painted in its rectangle,
/// the Move tool picked. Returns the layers' ids.
fn app_with(rects: &[Rect]) -> (Box<PhotocraftApp>, Vec<LayerId>) {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", json!({"width": 96, "height": 96})).unwrap();
    app.sync_views();
    let mut ids = Vec::new();
    for &rect in rects {
        app.run("layer.new.layer", json!({})).unwrap();
        app.session
            .edit("paint", |doc, a| {
                doc.layer_mut(a.unwrap()).unwrap().surface_mut().unwrap().fill_rect(rect, &[1.0, 0.0, 0.0, 1.0]);
                Ok(())
            })
            .unwrap();
        ids.push(app.session.active().unwrap().active_layer.unwrap());
    }
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = false;
    app.ui.view.show.smart_guides = false;
    (app, ids)
}

fn link(app: &mut PhotocraftApp, ids: &[LayerId]) {
    app.session
        .edit("link", |doc, _| {
            for id in ids {
                doc.layer_mut(*id).unwrap().link_group = Some(7);
            }
            Ok(())
        })
        .unwrap();
}

fn select(app: &mut PhotocraftApp, ids: &[LayerId]) {
    photocraft_engine::layer_multi_cmds::set_selection(&mut app.session, ids.to_vec(), ids.last().copied(), None).unwrap();
}

fn bounds(app: &PhotocraftApp, id: LayerId) -> Rect {
    app.session.active().unwrap().doc.layer(id).unwrap().surface().unwrap().content_bounds()
}

fn name(app: &PhotocraftApp, id: LayerId) -> String {
    app.session.active().unwrap().doc.layer(id).unwrap().name.clone()
}

/// The top-level layers, bottom to top.
fn stack(app: &PhotocraftApp) -> Vec<LayerId> {
    app.session.active().unwrap().doc.layers.iter().map(|l| l.id).collect()
}

fn alt_drag(app: &mut PhotocraftApp, dx: f64, dy: f64) {
    tool_event(app, ToolEvent::Down { x: 16.0, y: 16.0, pressure: 1.0 }, Modifiers::ALT);
    tool_event(app, ToolEvent::Move { x: 16.0 + dx / 2.0, y: 16.0 + dy / 2.0, pressure: 1.0 }, Modifiers::ALT);
    tool_event(app, ToolEvent::Move { x: 16.0 + dx, y: 16.0 + dy, pressure: 1.0 }, Modifiers::ALT);
    tool_event(app, ToolEvent::Up { x: 16.0 + dx, y: 16.0 + dy }, Modifiers::ALT);
}

fn moved(r: Rect, dx: i32, dy: i32) -> Rect {
    Rect::new(r.x0 + dx, r.y0 + dy, r.x1 + dx, r.y1 + dy)
}

#[test]
fn alt_drag_of_a_linked_layer_copies_its_partners_and_moves_only_the_copies() {
    let (r1, r2) = (Rect::new(8, 8, 24, 24), Rect::new(40, 40, 56, 56));
    let (mut app, ids) = app_with(&[r1, r2]);
    let (l1, l2) = (ids[0], ids[1]);
    link(&mut app, &[l1, l2]);
    select(&mut app, &[l1]);
    let before = stack(&app);
    let h0 = app.session.active().unwrap().history.past_len();
    alt_drag(&mut app, 10.0, 6.0);

    assert_eq!(bounds(&app, l1), r1, "the selected original stays");
    assert_eq!(bounds(&app, l2), r2, "its linked partner stays");
    let copies: Vec<LayerId> = stack(&app).into_iter().filter(|id| !before.contains(id)).collect();
    assert_eq!(copies.len(), 2, "a copy of the layer and of its partner");
    let names: Vec<String> = copies.iter().map(|id| name(&app, *id)).collect();
    assert_eq!(names, [format!("{} copy", name(&app, l1)), format!("{} copy", name(&app, l2))]);
    assert_eq!(bounds(&app, copies[0]), moved(r1, 10, 6), "the layer's copy moved by the drag");
    assert_eq!(bounds(&app, copies[1]), moved(r2, 10, 6), "the partner's copy moved with it");

    let st = app.session.active().unwrap();
    assert_eq!(st.selected_layers(), copies.as_slice(), "the copies become the selection");
    assert_eq!(st.history.past_len(), h0 + 1, "one history state");
    assert_eq!(st.history.undo_label(), Some("Move"));
    let groups = |id| st.doc.layer(id).unwrap().link_group;
    assert!(copies.iter().all(|c| groups(*c).is_none() || groups(*c) != groups(l1)), "no copy is linked with the originals");
    assert!(groups(copies[0]).is_some() && groups(copies[0]) == groups(copies[1]), "the copies are linked with each other");

    assert!(app.session.undo());
    assert_eq!(stack(&app), before, "one undo takes the copies back");
}

#[test]
fn alt_drag_of_unlinked_layers_keeps_one_block_of_copies_above_the_topmost() {
    let rects = [Rect::new(8, 8, 24, 24), Rect::new(30, 8, 40, 24), Rect::new(8, 30, 24, 40)];
    let (mut app, ids) = app_with(&rects);
    select(&mut app, &[ids[0], ids[2]]);
    let before = stack(&app);
    alt_drag(&mut app, 4.0, 4.0);

    let after = stack(&app);
    let top = after.iter().position(|id| *id == ids[2]).unwrap();
    assert_eq!(after.len(), before.len() + 2);
    assert_eq!(&after[..=top], before.as_slice(), "the originals keep their order below the copies");
    let copies = &after[top + 1..];
    let names: Vec<String> = copies.iter().map(|id| name(&app, *id)).collect();
    assert_eq!(names, [format!("{} copy", name(&app, ids[0])), format!("{} copy", name(&app, ids[2]))], "in the originals' order");
    assert_eq!(bounds(&app, ids[0]), rects[0]);
    assert_eq!(bounds(&app, ids[1]), rects[1], "an unselected layer stays");
    assert_eq!(bounds(&app, copies[0]), moved(rects[0], 4, 4));
}

#[test]
fn alt_nudge_of_a_linked_layer_leaves_the_originals_too() {
    let (r1, r2) = (Rect::new(8, 8, 24, 24), Rect::new(40, 40, 56, 56));
    let (mut app, ids) = app_with(&[r1, r2]);
    link(&mut app, &ids);
    select(&mut app, &[ids[0]]);
    let before = stack(&app);
    super::nudge(&mut app, 1.0, 0.0, true);
    assert_eq!((bounds(&app, ids[0]), bounds(&app, ids[1])), (r1, r2), "the originals stay");
    let copies: Vec<LayerId> = stack(&app).into_iter().filter(|id| !before.contains(id)).collect();
    assert_eq!(copies.iter().map(|c| bounds(&app, *c)).collect::<Vec<_>>(), [moved(r1, 1, 0), moved(r2, 1, 0)]);
}

/// `withLinks` on one layer without partners is the plain copy: it takes the typed name.
#[test]
fn with_links_on_a_lone_layer_keeps_the_typed_name() {
    let (mut app, ids) = app_with(&[Rect::new(8, 8, 24, 24)]);
    select(&mut app, &ids);
    let copy = app.run("layer.duplicate", json!({"withLinks": true, "name": "Copy A"})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(name(&app, LayerId(copy)), "Copy A");
}
