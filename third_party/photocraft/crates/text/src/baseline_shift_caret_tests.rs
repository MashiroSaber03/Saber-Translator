//! #21625: baseline shift moves a run's glyphs off their line, and the caret and the marks drawn on
//! the line while editing move with them.

use photocraft_doc::TextLayer;
use photocraft_doc::text::{CharStyle, Orientation, TextRun};

use crate::render::ink_bounds;
use crate::{TextEngine, TextLayout};

/// `text` in runs of (byte length, baseline shift in points).
fn shifted(text: &str, runs: &[(usize, f32)]) -> TextLayer {
    let runs = runs.iter().map(|&(len, shift)| TextRun { len, style: CharStyle { size_pt: 20.0, baseline_shift_pt: shift, ..Default::default() } }).collect();
    TextLayer { text: text.into(), runs, ..Default::default() }
}

/// How far the caret at byte `at` sits above the top of its line, in line space.
fn lift(l: &TextLayout, at: usize) -> f32 {
    let line = &l.lines[crate::line_index(l, at)];
    line.baseline - line.ascent - l.caret(at).1
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

#[test]
fn the_caret_moves_with_baseline_shifted_glyphs() {
    let mut e = TextEngine::new();
    for orientation in [Orientation::Horizontal, Orientation::Vertical] {
        let layer = |shift| TextLayer { orientation, ..shifted("Hi", &[(2, shift)]) };
        let (plain, raised) = (e.layout(&layer(0.0), 72.0), e.layout(&layer(30.0), 72.0));
        let (a, b) = (ink_bounds(&plain).unwrap(), ink_bounds(&raised).unwrap());
        let ink = ((b[0] - a[0]) as f32, (b[1] - a[1]) as f32);
        assert!(ink.0.abs().max(ink.1.abs()) > 20.0, "{orientation:?}: the shift moves the glyphs, {ink:?}");
        for at in 0..=2 {
            let ([(x0, y0), _], [(x1, y1), _]) = (plain.caret_segment(at), raised.caret_segment(at));
            let moved = (x1 - x0, y1 - y0);
            assert!((moved.0 - ink.0).abs() < 0.5 && (moved.1 - ink.1).abs() < 0.5, "{orientation:?}: caret {at} moved {moved:?}, the glyphs {ink:?}");
        }
        let marks = raised.range_shift(raised.lines[0].range.clone());
        assert!(near(marks, lift(&raised, 0)), "{orientation:?}: the line's marks move {marks}, as far as its caret");
    }
}

/// The caret takes the shift of the character a typed one copies its style from: the one before
/// it. Marks under a line follow a shift only when the whole line shares it.
#[test]
fn the_caret_takes_the_shift_of_the_character_before_it() {
    let mut e = TextEngine::new();
    // "a" on the line, then a raised "b" and the paragraph break, then an empty line.
    let l = e.layout(&shifted("ab\n", &[(1, 0.0), (2, 30.0)]), 72.0);
    assert_eq!(l.lines.len(), 2);
    let raised = lift(&l, 2);
    assert!(raised > 20.0, "after the raised \"b\" the caret is raised: {raised}");
    assert!(near(lift(&l, 0), 0.0), "before \"a\" it is on the line: {}", lift(&l, 0));
    assert!(near(lift(&l, 1), 0.0), "after \"a\" it is on the line: {}", lift(&l, 1));
    assert!(near(lift(&l, 3), raised), "on the empty line after the raised break it is raised as far: {}", lift(&l, 3));
    assert!(near(l.range_shift(l.lines[0].range.clone()), 0.0), "a line of plain and raised characters is marked on its baseline");
    assert!(near(l.range_shift(1..2), raised), "a selection of the raised \"b\" is marked where it is drawn");
    assert!(near(l.range_shift(l.lines[1].range.clone()), raised), "the empty line is marked at its caret");
}
