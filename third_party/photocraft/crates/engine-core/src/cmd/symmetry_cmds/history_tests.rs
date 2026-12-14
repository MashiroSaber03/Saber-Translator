//! Every way of moving through the history (Undo, Redo, a History panel jump, a coalesced edit,
//! non-linear history) brings back the painting symmetry of the state it reaches (#17381).
use super::*;

#[derive(Clone, Copy, Debug)]
enum Step {
    /// The symmetry menu's Vertical: a New Symmetry Path state, centred on the canvas.
    Vertical,
    Horizontal,
    /// The box moved `dx` to the right: a Transform Path state, coalesced when keyed.
    Move(f64, Option<&'static str>),
    /// An edit that leaves the symmetry alone.
    Other,
    Crop,
    /// Symmetry off from the menu: a Symmetry Path step (#17376).
    Off,
    /// A new artboard left of the canvas, which shifts the document 20 to the right.
    Artboard,
    /// Plays an action holding the crop, which Create a Single History State makes one state.
    CropAction,
    /// Plays an action of these steps (command id, JSON parameters), one history state.
    Play(&'static [(&'static str, &'static str)]),
    /// A crop of the whole canvas with the frame turned 180°: one compound Crop state that turns
    /// the symmetry about the canvas centre.
    TurnedCrop,
    /// The same crop with Delete Cropped Pixels on, whose inner steps record states of their own.
    TurnedCropDeleting,
    /// A compound step whose recorded inner edit (a new work path) is followed by a failure: the
    /// compound rolls back. Test-only: no command fails after a recorded inner edit on demand.
    FailedCompound,
    /// Takes back the latest recorded step, as a compound command whose later part failed does.
    Rollback,
    /// The history keeps at most this many states.
    MaxStates(usize),
    Undo,
    Redo,
    /// History panel: select row `i` (0 = oldest).
    Select(usize),
    NonLinear,
    /// The symmetry now: its mode and centre x, or off.
    Expect(Option<(&'static str, f64)>),
}
use Step::*;

const OFF: (&str, &str) = ("paint.symmetryDisable", "{}");
/// A symmetry set as a tool setting, with no history step and no symmetry path.
const HORIZONTAL_SETTING: (&str, &str) = ("paint.setSymmetry", r#"{"mode": "horizontal"}"#);
const CROP: (&str, &str) = ("image.crop", r#"{"x": 20, "y": 0, "width": 60, "height": 80}"#);
const WORK: (&str, &str) = ("path.set", r#"{"name": "work", "path": {"subpaths": [{"knots": [[1, 1], [9, 9]]}]}}"#);
const DELETE_WORK: (&str, &str) = ("path.delete", r#"{"name": "work"}"#);

fn now(s: &Session) -> Option<(String, f64)> {
    let preset = s.active()?.symmetry.as_ref()?.preset()?;
    Some((preset.mode.id().to_owned(), preset.center[0]))
}

#[test]
fn every_history_move_brings_back_the_symmetry_of_the_state_it_reaches() {
    let cases: &[(&str, &[Step])] = &[
        (
            "undo and redo",
            &[Vertical, Move(20.0, None), Undo, Expect(Some(("vertical", 50.0))), Undo, Expect(None), Redo, Redo, Expect(Some(("vertical", 70.0)))],
        ),
        (
            "history panel jumps",
            &[Vertical, Move(20.0, None), Select(1), Expect(Some(("vertical", 50.0))), Select(0), Expect(None), Select(2), Expect(Some(("vertical", 70.0)))],
        ),
        (
            "a jump onto a state between two symmetry steps",
            &[Vertical, Other, Move(20.0, None), Select(2), Expect(Some(("vertical", 50.0))), Select(3), Expect(Some(("vertical", 70.0)))],
        ),
        (
            "coalesced moves",
            &[Vertical, Move(10.0, Some("k")), Move(10.0, Some("k")), Expect(Some(("vertical", 70.0))), Undo, Expect(Some(("vertical", 50.0)))],
        ),
        (
            "non-linear history",
            &[
                NonLinear,
                Vertical,
                Undo,
                Horizontal,
                Undo,
                Expect(Some(("vertical", 50.0))),
                Undo,
                Expect(None),
                Redo,
                Redo,
                Expect(Some(("horizontal", 50.0))),
            ],
        ),
        (
            "a crop that moved the symmetry",
            &[Vertical, Crop, Expect(Some(("vertical", 30.0))), Undo, Expect(Some(("vertical", 50.0))), Redo, Expect(Some(("vertical", 30.0)))],
        ),
        ("symmetry turned off on a state no symmetry step made", &[Vertical, Other, Off, Undo, Expect(Some(("vertical", 50.0))), Redo, Expect(None)]),
        (
            "an artboard that shifted the document",
            &[Vertical, Other, Artboard, Expect(Some(("vertical", 70.0))), Undo, Expect(Some(("vertical", 50.0))), Redo, Expect(Some(("vertical", 70.0)))],
        ),
        (
            "an action's crop, one history state",
            &[Vertical, CropAction, Expect(Some(("vertical", 30.0))), Undo, Expect(Some(("vertical", 50.0))), Redo, Expect(Some(("vertical", 30.0)))],
        ),
        (
            "an action that turns symmetry off before its first edit",
            &[Vertical, Other, Play(&[OFF, CROP]), Expect(None), Undo, Expect(Some(("vertical", 50.0))), Redo, Expect(None)],
        ),
        (
            "an action that leaves the document as it was keeps the redo states' symmetry",
            &[
                Vertical,
                Move(20.0, None),
                Undo,
                Play(&[WORK, HORIZONTAL_SETTING, DELETE_WORK]),
                Expect(Some(("horizontal", 50.0))),
                Redo,
                Expect(Some(("vertical", 70.0))),
            ],
        ),
        // Non-linear history puts a new state after the kept redo states, so Undo from it lands on
        // one of those, and Redo has to bring back the symmetry the new state was made with.
        (
            "an edit made after non-linear redo states",
            &[NonLinear, Vertical, Move(20.0, None), Undo, Other, Undo, Expect(Some(("vertical", 70.0))), Redo, Expect(Some(("vertical", 50.0)))],
        ),
        (
            "an action's state made after non-linear redo states",
            &[NonLinear, Vertical, Move(20.0, None), Undo, Play(&[WORK]), Undo, Expect(Some(("vertical", 70.0))), Redo, Expect(Some(("vertical", 50.0)))],
        ),
        (
            "a compound state that moved the symmetry",
            &[
                Vertical,
                Move(20.0, None),
                TurnedCrop,
                Expect(Some(("vertical", 30.0))),
                Undo,
                Expect(Some(("vertical", 70.0))),
                Redo,
                Expect(Some(("vertical", 30.0))),
            ],
        ),
        // The compound's inner steps evict the x90 redo state, which comes back with the history.
        (
            "a compound state made after a redo state its inner steps evicted",
            &[
                NonLinear,
                MaxStates(2),
                Vertical,
                Move(20.0, None),
                Move(20.0, None),
                Undo,
                TurnedCropDeleting,
                Expect(Some(("vertical", 30.0))),
                Undo,
                Expect(Some(("vertical", 90.0))),
            ],
        ),
        // The edit evicts the oldest state (no symmetry), which the rollback brings back with its own.
        (
            "a rollback brings back an evicted state's symmetry",
            &[MaxStates(2), Vertical, Move(20.0, None), Other, Rollback, Undo, Expect(Some(("vertical", 50.0))), Undo, Expect(None)],
        ),
        // The inner edit discards the x70 redo state, which comes back when the compound fails.
        (
            "a failed compound keeps the redo state's symmetry",
            &[Vertical, Move(20.0, None), Undo, FailedCompound, Expect(Some(("vertical", 50.0))), Redo, Expect(Some(("vertical", 70.0)))],
        ),
    ];
    let failed: Vec<String> = cases.iter().filter_map(|(name, steps)| run(steps).err().map(|e| format!("{name}: {e}"))).collect();
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Runs `steps` on a new 100×80 document; the first step that fails or finds another symmetry.
fn run(steps: &[Step]) -> std::result::Result<(), String> {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80})).map_err(|e| e.to_string())?;
    for (i, step) in steps.iter().enumerate() {
        let ran = match *step {
            Vertical => s.execute("paint.setSymmetry", json!({"mode": "vertical", "history": true})).map(drop).map_err(|e| e.to_string()),
            Horizontal => {
                s.execute("paint.setSymmetry", json!({"mode": "horizontal", "center": [50, 40], "history": true})).map(drop).map_err(|e| e.to_string())
            }
            Move(dx, key) => {
                let mut p = json!({"matrix": [1, 0, 0, 1, dx, 0]});
                if let Some(key) = key {
                    p["coalesce"] = json!(key);
                }
                s.execute("paint.transformSymmetry", p).map(drop).map_err(|e| e.to_string())
            }
            Other => s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[1, 1], [9, 9]]}]}})).map(drop).map_err(|e| e.to_string()),
            Crop => s.execute("image.crop", json!({"x": 20, "y": 0, "width": 60, "height": 80})).map(drop).map_err(|e| e.to_string()),
            Off => s.execute("paint.symmetryDisable", json!({})).map(drop).map_err(|e| e.to_string()),
            Artboard => s.execute("layer.new.artboard", json!({"rect": [-20, 0, 50, 80], "exactFit": true})).map(drop).map_err(|e| e.to_string()),
            CropAction => {
                use crate::actions_cmds::{Action, ActionStep, ActionsExt};
                let crop = ActionStep::new("image.crop", json!({"x": 20, "y": 0, "width": 60, "height": 80}));
                s.actions_mut().list.push(Action::new("Crop", vec![crop])).map_err(|e| format!("{e:?}"))?;
                let played = s.execute("actions.play", json!({"action": "Crop"})).map_err(|e| e.to_string())?;
                played.get("failed").map_or(Ok(()), |failed| Err(format!("the action failed: {failed}")))
            }
            Play(steps) => {
                use crate::actions_cmds::{Action, ActionStep, ActionsExt};
                let steps = steps.iter().map(|&(id, p)| serde_json::from_str(p).map(|p| ActionStep::new(id, p))).collect::<std::result::Result<_, _>>();
                let action = Action::new("Play", steps.map_err(|e| e.to_string())?);
                s.actions_mut().list.push(action).map_err(|e| format!("{e:?}"))?;
                let played = s.execute("actions.play", json!({"action": "Play"})).map_err(|e| e.to_string())?;
                played.get("failed").map_or(Ok(()), |failed| Err(format!("the action failed: {failed}")))
            }
            TurnedCrop => s.execute("image.crop", json!({"x": 0, "y": 0, "width": 100, "height": 80, "angle": 180})).map(drop).map_err(|e| e.to_string()),
            TurnedCropDeleting => s
                .execute("image.crop", json!({"x": 0, "y": 0, "width": 100, "height": 80, "angle": 180, "deleteCroppedPixels": true}))
                .map(drop)
                .map_err(|e| e.to_string()),
            FailedCompound => {
                let failed = crate::analysis_cmds::compound(&mut s, "Failing", |s| -> Result<()> {
                    s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[1, 1], [9, 9]]}]}}))?;
                    Err(EngineError::Other("the compound's second step fails".into()))
                });
                failed.err().map(drop).ok_or_else(|| "the compound did not fail".to_owned())
            }
            MaxStates(n) => {
                s.active_mut().ok_or("no document")?.history.max_states = n;
                Ok(())
            }
            Rollback => s.rollback().then_some(()).ok_or_else(|| "nothing to roll back".to_owned()),
            Undo => s.undo().then_some(()).ok_or_else(|| "nothing to undo".to_owned()),
            Redo => s.redo().then_some(()).ok_or_else(|| "nothing to redo".to_owned()),
            Select(row) => s.execute("history.selectState", json!({"state": row})).map(drop).map_err(|e| e.to_string()),
            NonLinear => {
                s.active_mut().ok_or("no document")?.history.non_linear = true;
                Ok(())
            }
            Expect(want) => {
                let want = want.map(|(mode, x)| (mode.to_owned(), x));
                let got = now(&s);
                (got == want).then_some(()).ok_or_else(|| format!("found {got:?}, want {want:?}"))
            }
        };
        ran.map_err(|e| format!("step {i} {step:?}: {e}"))?;
    }
    Ok(())
}

/// A symmetry taken from a layer's path stays on that layer: with another layer active, Transform
/// Symmetry moves (and frames) the layer it was taken from, never the active one.
#[test]
fn a_layer_symmetry_stays_on_the_layer_it_was_taken_from() {
    let mask = |x: f64| json!({"subpaths": [{"knots": [[x, 0], [x, 80]]}]});
    for switch in [false, true] {
        let mut s = crate::session();
        s.execute("file.new", json!({"width": 100, "height": 80})).unwrap();
        s.execute("layer.new.layer", json!({"name": "A"})).unwrap();
        s.execute("layer.vectorMask.add", json!({"path": mask(30.0)})).unwrap();
        let a = s.active().unwrap().active_layer.unwrap();
        s.execute("paint.symmetryFromPath", json!({"name": "layer"})).unwrap();
        s.execute("layer.new.layer", json!({"name": "B"})).unwrap();
        s.execute("layer.vectorMask.add", json!({"path": mask(60.0)})).unwrap();
        let b = s.active().unwrap().active_layer.unwrap();
        if !switch {
            s.execute("layer.select", json!({"layer": a.0, "mode": "replace"})).unwrap();
        }
        let mask_x = |s: &Session, id| s.active().unwrap().doc.layer(id).unwrap().vector_mask.as_ref().unwrap().path.control_bounds().unwrap().0;
        assert_eq!(box_path(&s).and_then(|p| p.control_bounds()).map(|b| b.0), Some(30.0), "switch {switch}: the box frames layer A's path");
        s.execute("paint.transformSymmetry", json!({"translateX": 10})).unwrap();
        assert_eq!((mask_x(&s, a), mask_x(&s, b)), (40.0, 60.0), "switch {switch}: only layer A's path moves");
        let reflected = s.active().unwrap().symmetry.as_ref().unwrap().reflected_passes(&[StrokePoint::new(50.0, 40.0, 1.0)]);
        assert!((reflected[0][0].x - 30.0).abs() < 1e-9, "switch {switch}: strokes mirror across layer A's moved path: {reflected:?}");
    }
}

/// The box takes what the Free Transform box commits: a Perspective box's `rect` and `quad` (not
/// an affine map), a Warp's `warp` and `rect`, a path's numeric moves; and a straight symmetry
/// moved off the canvas can still be framed.
#[test]
fn the_box_commits_every_kind_of_move_and_frames_an_off_canvas_symmetry() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80})).unwrap();
    s.execute("paint.setSymmetry", json!({"mode": "vertical", "history": true})).unwrap();
    // A trapezoid narrowing to the right: the box's centre goes where the quad's diagonals cross,
    // (400/7, 40), and the vertical axis stays vertical (the quad is symmetric about y = 40).
    s.execute("paint.transformSymmetry", json!({"rect": [0, 0, 100, 80], "quad": [[0, 0], [100, 10], [100, 70], [0, 80]]})).unwrap();
    let (mode, x) = now(&s).expect("a symmetry");
    assert!(mode == "vertical" && (x - 400.0 / 7.0).abs() < 1e-9, "a Perspective box moves the centre where it puts it: {mode} {x}");
    let p = s.active().unwrap().symmetry.as_ref().unwrap().preset().unwrap();
    assert!((p.center[1] - 40.0).abs() < 1e-9 && p.directions()[0][0].abs() < 1e-9, "the axis stays vertical at mid-height: {p:?}");
    s.execute("paint.transformSymmetry", json!({"matrix": [1, 0, 0, 1, 100, 0]})).unwrap();
    let x = now(&s).expect("a symmetry").1;
    let frame = box_path(&s).and_then(|p| p.control_bounds()).expect("an off-canvas symmetry still has a box");
    assert!(x > 100.0 && frame.0 <= x && frame.2 >= x, "the box is on the axis at {x}: {frame:?}");

    s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[30, 0], [30, 80]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    s.execute("paint.transformSymmetry", json!({"translateX": 10})).unwrap();
    let x = s.active().unwrap().doc.work_path.as_ref().unwrap().control_bounds().unwrap().0;
    assert!((x - 40.0).abs() < 1e-9, "a numeric move moves the path symmetry: {x}");
    let before = s.active().unwrap().symmetry.clone();
    let warp = json!({"warp": {"style": "arc", "bend": 50, "bounds": [20, 0, 60, 80]}, "rect": [20, 0, 60, 80]});
    s.execute("paint.transformSymmetry", warp).unwrap();
    let st = s.active().unwrap();
    let warped = SymmetryAxis::from_path("work".into(), st.doc.work_path.as_ref().unwrap()).unwrap();
    assert!(
        st.symmetry != before && st.symmetry == Some(PaintingSymmetry::Path(warped)),
        "a Warp box bends the path symmetry, which mirrors across the bent path"
    );
}

/// A box move that would leave the symmetry without an axis is refused and takes nothing back: not
/// the document, not the move it would have coalesced into, and no journal entry an action being
/// recorded could replay.
#[test]
fn a_collapsing_box_move_is_refused_and_keeps_what_came_before() {
    let collapse = |key: Option<&str>| {
        let mut p = json!({"matrix": [0, 0, 0, 0, 50, 40]});
        if let Some(key) = key {
            p["coalesce"] = json!(key);
        }
        p
    };
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80})).unwrap();
    s.execute("paint.setSymmetry", json!({"mode": "vertical", "history": true})).unwrap();
    let (doc, journal) = (s.active().unwrap().doc.clone(), s.journal.len());
    assert!(s.execute("paint.transformSymmetry", collapse(None)).is_err(), "a straight symmetry's axis can't collapse");
    assert!(std::sync::Arc::ptr_eq(&s.active().unwrap().doc, &doc) && s.journal.len() == journal);
    s.execute("paint.transformSymmetry", json!({"matrix": [0, 0, 0, 1, 0, 0]})).unwrap();
    assert_eq!(now(&s), Some(("vertical".to_owned(), 0.0)), "squashing across a vertical axis keeps it");

    let work_x = |s: &Session| s.active().unwrap().doc.work_path.as_ref().unwrap().control_bounds().unwrap().0;
    s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[30, 0], [30, 80]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    s.execute("paint.transformSymmetry", json!({"translateX": 10, "coalesce": "k"})).unwrap();
    let (rows, journal) = (s.active().unwrap().history.entries(), s.journal.len());
    assert!(s.execute("paint.transformSymmetry", collapse(Some("k"))).is_err());
    assert_eq!(work_x(&s), 40.0, "the move the failed one coalesced into stays");
    assert_eq!((s.active().unwrap().history.entries(), s.journal.len()), (rows, journal), "no state and no journal entry is left");
    assert!(s.undo());
    assert_eq!(work_x(&s), 30.0);
}

/// A Perspective box turns an axis through the symmetry's centre as the box turns a line through
/// that point: along the box map's own image of the line there, not its image of unit steps.
#[test]
fn a_perspective_box_turns_the_axes_as_the_box_does_at_the_centre() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 100})).unwrap();
    s.execute("paint.setSymmetry", json!({"mode": "diagonal", "center": [50, 50], "rotation": 0, "history": true})).unwrap();
    let rect = [0.0, 0.0, 100.0, 100.0];
    let quad = [[0.0, 0.0], [100.0, 0.0], [60.0, 90.0], [10.0, 70.0]];
    s.execute("paint.transformSymmetry", json!({"rect": rect, "quad": quad})).unwrap();
    let [dx, dy] = s.active().unwrap().symmetry.as_ref().unwrap().preset().unwrap().directions()[0];
    // Where the box takes two points just either side of the centre on the 45° axis.
    let h = photocraft_algo::transform::Homography::rect_to_quad(rect, quad).unwrap();
    let e = 1e-4;
    let (a, b) = (h.apply(50.0 - e, 50.0 - e), h.apply(50.0 + e, 50.0 + e));
    let want = (b.1 - a.1).atan2(b.0 - a.0);
    let turn = (dy.atan2(dx) - want).rem_euclid(std::f64::consts::PI);
    assert!(turn.min(std::f64::consts::PI - turn) < 1e-6, "the axis follows the box's image of it: {dx},{dy} vs {want}");
}

/// An action whose only step turns a work-path symmetry off is one state, and Undo of it brings the
/// symmetry back.
#[test]
fn an_action_that_only_turns_symmetry_off_is_a_state_undo_takes_back() {
    use crate::actions_cmds::{Action, ActionStep, ActionsExt};
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80})).unwrap();
    s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[30, 0], [30, 80]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    s.actions_mut().list.push(Action::new("Off", vec![ActionStep::new("paint.symmetryDisable", json!({}))])).unwrap();
    s.execute("actions.play", json!({"action": "Off"})).unwrap();
    assert!(s.active().unwrap().symmetry.is_none());
    assert!(s.undo());
    assert_eq!(s.active().unwrap().symmetry.as_ref().and_then(PaintingSymmetry::path_source), Some("work"));
}

/// A Transform Symmetry call `path.transform` refuses changes nothing: not even the document's
/// revision, which Edit › Fade matches against its step.
#[test]
fn a_refused_path_move_leaves_the_revision_alone() {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80})).unwrap();
    s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[30, 0], [30, 80]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    let revision = s.active().unwrap().revision;
    assert!(s.execute("paint.transformSymmetry", json!({"angle": "turn"})).is_err());
    assert_eq!(s.active().unwrap().revision, revision);
}

/// Symmetry Off in one document and a symmetry set as a tool setting in another, in one action:
/// only the first gets the action's state.
#[test]
fn an_action_keeps_a_symmetry_state_only_for_the_document_that_made_one() {
    use crate::actions_cmds::{Action, ActionStep, ActionsExt};
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 100, "height": 80})).unwrap();
    s.execute("path.set", json!({"name": "work", "path": {"subpaths": [{"knots": [[30, 0], [30, 80]]}]}})).unwrap();
    s.execute("paint.symmetryFromPath", json!({"name": "work"})).unwrap();
    let steps = vec![
        ActionStep::new("paint.symmetryDisable", json!({})),
        ActionStep::new("file.new", json!({"width": 10, "height": 10})),
        ActionStep::new("paint.setSymmetry", json!({"mode": "vertical"})),
    ];
    s.actions_mut().list.push(Action::new("Two", steps)).unwrap();
    s.execute("actions.play", json!({"action": "Two"})).unwrap();
    let st = s.active().unwrap();
    assert!(st.symmetry.is_some() && st.history.undo_label().is_none(), "the tool setting in the new document makes no state");
}
