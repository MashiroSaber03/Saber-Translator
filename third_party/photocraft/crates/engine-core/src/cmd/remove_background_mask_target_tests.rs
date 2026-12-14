//! Remove Background targets the layer mask it adds, as Add Layer Mask does (#19673): the next
//! brush stroke edits the mask. Undo targets what was before; a refused run leaves the target.

use photocraft_doc::LayerId;
use photocraft_geom::Rect;
use serde_json::{Value, json};

use crate::Session;
use crate::channel_cmds::ChannelTarget;

const CMD: &str = "layer.removeBackground";

/// The issue's document, smaller: an opaque "Photo" layer, white with a red rectangle.
fn photo() -> (Session, LayerId) {
    let (w, h) = (200, 150);
    let mut s = crate::session();
    s.execute("file.new", json!({"width": w, "height": h, "depth": 8})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Photo"})).unwrap();
    s.edit("paint", |doc, active| {
        let id = active.unwrap();
        let surface = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let red = (50..130).contains(&x) && (40..110).contains(&y);
                data.extend_from_slice(&if red { [1.0, 0.0, 0.0, 1.0] } else { [1.0, 1.0, 1.0, 1.0] });
            }
        }
        surface.write_region(Rect::new(0, 0, w, h), &data);
        Ok(())
    })
    .unwrap();
    let id = s.active().unwrap().active_layer.unwrap();
    (s, id)
}

fn target(s: &Session) -> ChannelTarget {
    s.active().unwrap().channel_view.target
}

/// `channels.target` as `document.inspect` reports it.
fn inspected_target(s: &mut Session) -> Value {
    s.execute("document.inspect", json!({})).unwrap()["channels"]["target"].clone()
}

fn has_mask(s: &Session, id: LayerId) -> bool {
    s.active().unwrap().doc.layer(id).unwrap().mask.is_some()
}

#[test]
fn remove_background_targets_the_new_mask() {
    let (mut s, id) = photo();
    assert_eq!(inspected_target(&mut s)["kind"], "composite");
    assert!(!s.tools.mask_targeted);
    s.execute(CMD, json!({})).unwrap();
    assert!(has_mask(&s, id));
    assert_eq!(target(&s), ChannelTarget::LayerMask);
    assert_eq!(inspected_target(&mut s)["kind"], "layerMask");
    // The mask's colour pair, as when its thumbnail is clicked.
    assert!(s.tools.mask_targeted);
}

#[test]
fn remove_background_as_a_background_job_targets_the_new_mask() {
    let (mut s, id) = photo();
    let job = match s.start(CMD, json!({})).unwrap() {
        crate::jobs::Started::Job(job) => job,
        crate::jobs::Started::Done(v) => panic!("expected a background job, ran inline: {v}"),
    };
    // Not before the mask is there.
    assert_eq!(target(&s), ChannelTarget::Composite);
    s.wait_job(job).unwrap();
    assert!(has_mask(&s, id));
    assert_eq!(target(&s), ChannelTarget::LayerMask);
}

#[test]
fn undo_returns_to_the_earlier_target() {
    for (channel, before) in [(json!("composite"), ChannelTarget::Composite), (json!("green"), ChannelTarget::Color(1))] {
        let (mut s, id) = photo();
        s.execute("channel.target", json!({ "channel": channel })).unwrap();
        assert_eq!(target(&s), before);
        s.execute(CMD, json!({})).unwrap();
        assert_eq!(target(&s), ChannelTarget::LayerMask, "from {before:?}");
        s.execute("edit.undo", json!({})).unwrap();
        assert!(!has_mask(&s, id));
        assert_eq!(target(&s), before, "undo from {before:?}");
        // Undo after redo brings it back again.
        s.execute("edit.redo", json!({})).unwrap();
        assert!(has_mask(&s, id));
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(target(&s), before, "undo after redo from {before:?}");
    }
}

#[test]
fn a_refused_run_leaves_the_target() {
    // No subject: a flat layer.
    let (mut s, id) = photo();
    s.edit("flat", |doc, _| {
        let surface = doc.layer_mut(id).unwrap().surface_mut().unwrap();
        surface.write_region(Rect::new(0, 0, 200, 150), &[0.5f32; 200 * 150 * 4]);
        Ok(())
    })
    .unwrap();
    s.execute("channel.target", json!({"channel": "green"})).unwrap();
    assert!(s.execute(CMD, json!({})).is_err());
    assert_eq!(target(&s), ChannelTarget::Color(1));

    // A locked layer.
    let (mut s, _) = photo();
    s.execute("channel.target", json!({"channel": "green"})).unwrap();
    s.execute("layer.setProps", json!({"locks": {"pixels": true}})).unwrap();
    assert!(s.execute(CMD, json!({})).is_err());
    assert_eq!(target(&s), ChannelTarget::Color(1));

    // Bad params: a layer that isn't there, or not a layer id at all.
    let (mut s, _) = photo();
    s.execute("channel.target", json!({"channel": "green"})).unwrap();
    for p in [json!({"layer": u64::MAX}), json!({"layer": "x"}), json!({"layer": [1]}), json!({"layer": -1.5})] {
        assert!(s.execute(CMD, p.clone()).is_err(), "{p}");
        assert_eq!(target(&s), ChannelTarget::Color(1), "{p}");
    }
}

#[test]
fn remove_background_on_another_layer_leaves_the_target() {
    // `layer` names a layer that isn't the active one: the target (the active layer's) stays.
    let (mut s, photo_id) = photo();
    s.execute("layer.new.layer", json!({"name": "Top"})).unwrap();
    s.execute("channel.target", json!({"channel": "green"})).unwrap();
    s.execute(CMD, json!({"layer": photo_id.0})).unwrap();
    assert!(has_mask(&s, photo_id));
    assert_eq!(target(&s), ChannelTarget::Color(1));
}
