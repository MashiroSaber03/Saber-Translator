//! Type layers in the real-file corpus (`corpus/psd`, gitignored; feature `corpus`, fetched by
//! `cargo xtask corpus --all`; a missing corpus fails).
//!
//! For every text layer: the TySh/EngineData model must parse (text, fonts, sizes, colours,
//! runs), the `TySh` must survive a PSD round trip byte-for-byte, and our engine's re-render is
//! compared with Photoshop's cached pixels. The fonts usually differ, so the comparison checks
//! geometry (ink bounds and alpha overlap) and is reported; the assertions are loose.

#[cfg(feature = "corpus")]
use std::path::Path;

#[cfg(feature = "corpus")]
use photocraft_doc::Layer;
use photocraft_doc::LayerContent;
#[cfg(feature = "corpus")]
use photocraft_geom::Rect;
#[cfg(feature = "corpus")]
use photocraft_raster::Surface;

#[cfg(feature = "corpus")]
fn walk<'a>(layers: &'a [Layer], out: &mut Vec<&'a Layer>) {
    for l in layers {
        out.push(l);
        if let Some(ch) = l.children() {
            walk(ch, out);
        }
    }
}

#[cfg(feature = "corpus")]
fn alpha(s: &Surface, r: Rect) -> Vec<f32> {
    let n = s.channels();
    s.read_region(r).chunks_exact(n).map(|p| p[n - 1]).collect()
}

#[cfg(feature = "corpus")]
#[test]
fn corpus_text_layers() {
    let files = photocraft_testkit::corpus::all_psd_files("psd");
    let mut engine = photocraft_text::TextEngine::with_system_fonts();
    let (mut n, mut good_geometry) = (0, 0);
    for f in files {
        let bytes = std::fs::read(&f).unwrap();
        if !bytes.windows(4).any(|w| w == b"TySh") {
            continue;
        }
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let Ok(imp) = photocraft_io::import(&name, &bytes) else {
            continue;
        };
        let doc = imp.document;
        // The document's Txt2 (kept verbatim on export) carries what EngineData can't, e.g.
        // optical kerning; re-reads apply it like an import does.
        let txt2 = doc.metadata.psd_global_blocks.iter().find(|b| &b.1 == b"Txt2").and_then(|b| photocraft_text::psd::parse_txt2(&b.2));
        let mut all = Vec::new();
        walk(&doc.layers, &mut all);
        for l in all {
            let LayerContent::Text(t) = &l.content else {
                continue;
            };
            n += 1;
            assert!(t.psd_raw.is_some());
            assert!(!t.runs.is_empty(), "{name}/{}: no style runs parsed", l.name);
            assert_eq!(t.runs.iter().map(|r| r.len).sum::<usize>().min(t.text.len()), t.text.len(), "{name}/{}: runs cover text", l.name);
            let st = &t.runs[0].style;
            assert!(st.size_pt > 0.0 && st.postscript_name.is_some(), "{name}/{}: {st:?}", l.name);
            // Round trip of the model through our own TySh writer.
            let rebuilt = photocraft_text::psd::build_tysh(t, doc.resolution_dpi, None).unwrap();
            let mut back = photocraft_text::psd::text_layer_from_tysh(&rebuilt, doc.resolution_dpi).unwrap();
            if let Some(txt2) = &txt2 {
                photocraft_text::psd::apply_txt2(&mut back, &rebuilt, txt2);
            }
            assert_eq!(back.text, t.text);
            assert_eq!(back.char_runs(), t.char_runs(), "{name}/{}", l.name);
            assert_eq!(back.paragraph_runs(), t.paragraph_runs(), "{name}/{}", l.name);
            assert_eq!(back.shape, t.shape);

            // Geometry vs Photoshop's pixels.
            let Some(ps) = &t.cache else { continue };
            let ps_rect = ps.content_bounds();
            let (_, ours) = engine.render(t, doc.resolution_dpi, doc.pixel_format());
            let our_rect = ours.surface.content_bounds();
            let u = Rect::new(ps_rect.x0.min(our_rect.x0), ps_rect.y0.min(our_rect.y0), ps_rect.x1.max(our_rect.x1), ps_rect.y1.max(our_rect.y1));
            let (a, b) = (alpha(ps, u), alpha(&ours.surface, u));
            let inter: f32 = a.iter().zip(&b).map(|(x, y)| x.min(*y)).sum();
            let union: f32 = a.iter().zip(&b).map(|(x, y)| x.max(*y)).sum();
            let iou = if union > 0.0 { inter / union } else { 1.0 };
            let h = ps_rect.height().max(1) as f32;
            let dy = ((ps_rect.y0 + ps_rect.y1) - (our_rect.y0 + our_rect.y1)) as f32 / 2.0;
            let dx0 = (ps_rect.x0 - our_rect.x0) as f32;
            let dh = our_rect.height() as f32 / h;
            let ok = dy.abs() <= 0.25 * h && dx0.abs() <= 0.5 * h && (0.6..1.6).contains(&dh);
            good_geometry += usize::from(ok);
            println!(
                "{name:40} {:12} {:24} {:>6.1}pt {:?} ps={:?} ours={:?} iou={iou:.2} dy={dy:+.1} dx0={dx0:+.1} h×{dh:.2} {}",
                l.name,
                st.postscript_name.as_deref().unwrap_or(""),
                st.size_pt,
                t.shape,
                (ps_rect.x0, ps_rect.y0, ps_rect.width(), ps_rect.height()),
                (our_rect.x0, our_rect.y0, our_rect.width(), our_rect.height()),
                if ok { "ok" } else { "GEOMETRY OFF" }
            );
        }
    }
    println!("text layers: {n}, geometry within tolerance: {good_geometry}");
    if n > 0 {
        assert!(good_geometry * 2 >= n, "most text layers should land where Photoshop drew them");
    }
}

/// Unedited text layers are written back byte-for-byte.
#[cfg(feature = "corpus")]
#[test]
fn corpus_tysh_lossless() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/psd/ag-psd/read-write/text/src.psd");
    let bytes = std::fs::read(&root).unwrap_or_else(|e| panic!("{}: {e}: run `cargo xtask corpus --all`", root.display()));
    let doc = photocraft_io::import("src.psd", &bytes).unwrap().document;
    let out = photocraft_io::export(&doc, "out.psd", &Default::default()).unwrap().bytes;
    let find = |b: &[u8]| {
        let i = b.windows(8).position(|w| w == b"8BIMTySh").unwrap();
        let len = u32::from_be_bytes(b[i + 8..i + 12].try_into().unwrap()) as usize;
        b[i + 12..i + 12 + len].to_vec()
    };
    assert_eq!(find(&bytes), find(&out));
}

/// An unedited save of a Photoshop-authored type file writes its `Txt2` back byte-for-byte
/// (#2374: a regenerated `Txt2` made Photoshop refuse the re-saved file).
#[cfg(feature = "corpus")]
#[test]
fn corpus_photoshop_txt2_survives_an_unedited_save() {
    // The run's Photoshop files (its sample, or all with PHOTOCRAFT_FULL_SWEEP=1) of `text/`.
    let text = photocraft_testkit::corpus::root().join("photoshop/text");
    let files: Vec<_> = photocraft_testkit::corpus::psd_files("photoshop").into_iter().filter(|f| f.starts_with(&text)).collect();
    let txt2 = |doc: &photocraft_doc::Document| doc.metadata.psd_global_blocks.iter().find(|b| &b.1 == b"Txt2").map(|b| b.2.clone());
    let mut checked = 0;
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let doc = photocraft_io::import(&name, &std::fs::read(f).unwrap()).unwrap().document;
        let Some(before) = txt2(&doc) else { continue };
        let out = photocraft_io::export(&doc, &name, &Default::default()).unwrap().bytes;
        let back = photocraft_io::import(&name, &out).unwrap().document;
        assert!(txt2(&back) == Some(before), "{name}: Txt2 changed on an unedited save");
        checked += 1;
    }
    assert!(checked > 0, "no Photoshop type files with Txt2 in {}", text.display());
    println!("Txt2 kept byte-for-byte in {checked} Photoshop type files");
}

/// #7962: Photoshop's type on a path (`Txt2` frames, EngineData calls it a text box) opens on its
/// path, at the anchors the generator gave Photoshop; the circle re-renders where Photoshop drew
/// it; and a save after an edit (new text, a moved path) reopens on the layer's path.
#[cfg(feature = "corpus")]
#[test]
fn corpus_photoshop_path_text_opens_on_its_path() {
    use photocraft_doc::text::TextShape;
    use photocraft_geom::Point;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/photoshop/text");
    let k = 0.5522847498 * 96.0;
    let cases: [(&str, bool, Vec<[f64; 2]>); 2] = [
        // Photoshop sets the type from the closed path's last anchor (the bottom).
        ("path-circle.psd", true, vec![[128.0, 224.0], [32.0, 128.0], [128.0, 32.0], [224.0, 128.0]]),
        ("path-wave-open.psd", false, vec![[16.0, 100.0], [160.0, 80.0], [304.0, 60.0]]),
    ];
    let mut engine = photocraft_text::TextEngine::with_system_fonts();
    for (file, closed, anchors) in cases {
        let f = root.join(file);
        let bytes = std::fs::read(&f).unwrap_or_else(|e| panic!("{}: {e}: run `cargo xtask corpus --photoshop`", f.display()));
        let imp = photocraft_io::import(file, &bytes).unwrap();
        assert!(!imp.warnings.iter().any(|w| w.contains("type path")), "{file}: {:?}", imp.warnings);
        let doc = imp.document;
        let mut all = Vec::new();
        walk(&doc.layers, &mut all);
        let layer = all.iter().find(|l| matches!(l.content, LayerContent::Text(_))).unwrap();
        let LayerContent::Text(t) = &layer.content else { unreachable!() };
        let doc_anchors = |t: &photocraft_doc::TextLayer| -> Vec<Point> {
            let TextShape::Path { path, start, flip, .. } = &t.shape else { panic!("{file}: not path text: {:?}", t.shape) };
            assert_eq!((path.closed, *start, *flip), (closed, 0.0, false), "{file}");
            path.knots.iter().map(|k| t.transform.apply(k.anchor)).collect()
        };
        let got = doc_anchors(t);
        assert_eq!(got.len(), anchors.len(), "{file}");
        for (g, [x, y]) in got.iter().zip(&anchors) {
            assert!((g.x - x).abs() < 1e-3 && (g.y - y).abs() < 1e-3, "{file}: anchor {g:?}, want ({x}, {y})");
        }
        if closed {
            // The circle's handles are the generator's (kappa × r), so the path is the circle.
            let TextShape::Path { path, .. } = &t.shape else { unreachable!() };
            let h = t.transform.apply(path.knots[0].out_ctrl);
            assert!((h.x - (128.0 - k)).abs() < 1e-3 && (h.y - 224.0).abs() < 1e-3, "{file}: handle {h:?}");
        }

        // Photoshop's pixels (the wave's EngineData text is blank: Photoshop drew nothing).
        if let Some(ps) = t.cache.as_ref().filter(|c| !c.content_bounds().is_empty()) {
            let ps_rect = ps.content_bounds();
            let (_, ours) = engine.render(t, doc.resolution_dpi, doc.pixel_format());
            let our_rect = ours.surface.content_bounds();
            let u = Rect::new(ps_rect.x0.min(our_rect.x0), ps_rect.y0.min(our_rect.y0), ps_rect.x1.max(our_rect.x1), ps_rect.y1.max(our_rect.y1));
            let (a, b) = (alpha(ps, u), alpha(&ours.surface, u));
            let inter: f32 = a.iter().zip(&b).map(|(x, y)| x.min(*y)).sum();
            let union: f32 = a.iter().zip(&b).map(|(x, y)| x.max(*y)).sum();
            let iou = if union > 0.0 { inter / union } else { 1.0 };
            let edges = [ps_rect.x0 - our_rect.x0, ps_rect.y0 - our_rect.y0, ps_rect.x1 - our_rect.x1, ps_rect.y1 - our_rect.y1];
            println!("{file}: ps={ps_rect:?} ours={our_rect:?} iou={iou:.2} edges={edges:?}");
            // Where the type starts on the path and how far it reaches across it hold with any
            // font; the far end and the glyph overlap need the font Photoshop used (a wider
            // fallback runs further around the circle).
            let [x0, y0, _, y1] = edges;
            assert!([x0, y0, y1].iter().all(|d| d.abs() <= 8), "{file}: ink bounds {our_rect:?}, Photoshop's {ps_rect:?}");
            let family = t.runs.first().map(|r| r.style.font_family.clone()).unwrap_or_default();
            if engine.fonts.has_family(&family) {
                assert!(edges.iter().all(|d| d.abs() <= 8), "{file}: ink bounds {our_rect:?}, Photoshop's {ps_rect:?}");
                assert!(iou > 0.2, "{file}: the glyphs sit where Photoshop drew them (IoU {iou:.2})");
            } else {
                eprintln!("{file}: {family:?} not installed, far edge and overlap comparison skipped");
            }
        }

        // Edited: new text and the path moved 10 px right; saved and opened again.
        let mut edited = doc.clone();
        let id = layer.id;
        for l in edited.layers.iter_mut() {
            if l.id != id {
                continue;
            }
            let LayerContent::Text(t) = &mut l.content else { continue };
            t.text = format!("{} again", t.text);
            if let Some(r) = t.runs.last_mut() {
                r.len += " again".len();
            }
            t.sync_summary();
            if let TextShape::Path { path, .. } = &mut t.shape {
                for k in &mut path.knots {
                    *k = k.transform(&photocraft_geom::Affine::translate(10.0, 0.0));
                }
            }
            t.psd_raw = Some(std::sync::Arc::new(photocraft_text::psd::build_tysh(t, edited.resolution_dpi, None).unwrap()));
        }
        let out = photocraft_io::export(&edited, file, &Default::default()).unwrap().bytes;
        let back = photocraft_io::import(file, &out).unwrap().document;
        let mut all = Vec::new();
        walk(&back.layers, &mut all);
        let LayerContent::Text(bt) = &all.iter().find(|l| matches!(l.content, LayerContent::Text(_))).unwrap().content else { unreachable!() };
        assert!(bt.text.ends_with(" again"), "{file}: {:?}", bt.text);
        for (g, [x, y]) in doc_anchors(bt).iter().zip(&anchors) {
            assert!((g.x - (x + 10.0)).abs() < 1e-3 && (g.y - y).abs() < 1e-3, "{file}: saved anchor {g:?}, want ({}, {y})", x + 10.0);
        }
    }
}

/// A text layer created in PhotoCraft (no PSD data) exports as an editable type layer and
/// imports back with the same model.
#[test]
fn created_text_layer_roundtrips_through_psd() {
    use photocraft_color::{Color, ColorMode, SampleType};
    use photocraft_doc::text::{CharStyle, ParagraphRun, ParagraphStyle, TextAlign, TextRun, TextShape};
    use photocraft_doc::{Document, Size, TextLayer};
    let mut doc = Document::new("t", Size::new(120, 80), ColorMode::Rgb, SampleType::U8);
    doc.resolution_dpi = 144.0;
    let a = CharStyle { font_family: "Inter".into(), size_pt: 10.0, color: Color::rgb(0.2, 0.4, 0.6), ..Default::default() };
    let b = CharStyle { faux_bold: true, underline: true, tracking: 50.0, leading_pt: Some(14.0), ..a.clone() };
    let mut t = TextLayer {
        text: "Größe\nzwei".into(),
        runs: vec![TextRun { len: 3, style: a }, TextRun { len: 9, style: b }],
        paragraphs: vec![
            ParagraphRun { len: 8, style: ParagraphStyle { align: TextAlign::Center, space_after_pt: 3.0, ..Default::default() } },
            ParagraphRun { len: 4, style: ParagraphStyle { align: TextAlign::JustifyAll, ..Default::default() } },
        ],
        shape: TextShape::Box { x: 0.0, y: 0.0, width: 100.0, height: 60.0 },
        transform: photocraft_geom::Affine::translate(8.0, 6.0),
        ..Default::default()
    };
    t.sync_summary();
    photocraft_text::TextEngine::new().render_layer(&mut t, doc.resolution_dpi, doc.pixel_format());
    doc.layers.push(photocraft_doc::Layer::new("t", LayerContent::Text(t.clone())));
    let out = photocraft_io::export(&doc, "t.psd", &Default::default()).unwrap();
    assert!(!out.warnings.iter().any(|w| w.contains("text layer")), "{:?}", out.warnings);
    let back = photocraft_io::import("t.psd", &out.bytes).unwrap().document;
    let LayerContent::Text(bt) = &back.layers[0].content else { panic!("not text") };
    let strip = |v: Vec<photocraft_doc::text::TextRun>| {
        v.into_iter()
            .map(|mut r| {
                r.style.postscript_name = None;
                r.style.color.c = r.style.color.c.map(|c| (c * 1000.0).round() / 1000.0);
                r
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(bt.text, t.text);
    assert_eq!(strip(bt.char_runs()), strip(t.char_runs()));
    assert_eq!(bt.paragraph_runs(), t.paragraph_runs());
    assert_eq!(bt.shape, t.shape);
    assert_eq!(bt.transform, t.transform);
    assert!(bt.cache.as_ref().is_some_and(|c| c.content_bounds().width() > 10));
}

/// Review of #8888: the older Photoshop's text objects (`/DocumentObjects /TextObjects`) in the
/// real psd-tools `text.psd`. Saving the type layer unedited leaves them (and the font list they
/// index) exactly as the file has them; editing only the size changes the size of the legacy style
/// run and nothing else in it, and the object's text, paragraph runs and view are untouched.
#[cfg(feature = "corpus")]
#[test]
fn corpus_text_psd_legacy_objects_are_edited_in_place() {
    use photocraft_text::engine_data::Value as E;

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/psd-tools/text.psd");
    assert!(path.is_file(), "{} is missing: run `cargo xtask corpus --all`", path.display());
    let bytes = std::fs::read(&path).unwrap();
    let doc = photocraft_io::import("text.psd", &bytes).unwrap().document;
    let txt2 = doc.metadata.psd_global_blocks.iter().find(|b| &b.1 == b"Txt2").map(|b| b.2.clone()).expect("text.psd has a Txt2 block");
    let mut all = Vec::new();
    walk(&doc.layers, &mut all);
    let layer = all.iter().find_map(|l| if let LayerContent::Text(t) = &l.content { Some(t.clone()) } else { None }).expect("a type layer");

    let before = photocraft_text::psd::parse_txt2(&txt2).expect("the file's Txt2 parses");
    let legacy = |block: &E| block.path(&["DocumentObjects", "TextObjects"]).and_then(E::as_array).and_then(<[E]>::first).cloned().expect("the legacy object");
    let features = |entry: &E| {
        entry
            .path(&["Model", "StyleRun", "RunArray"])
            .and_then(E::as_array)
            .and_then(<[E]>::first)
            .and_then(|r| r.path(&["RunData", "StyleSheet", "Features"]))
            .cloned()
    };
    let items = |value: &E| if let E::Dict(items) = value { items.clone() } else { Vec::new() };

    // Unedited: the legacy object and the font list are as the file has them.
    let unedited = photocraft_text::psd::parse_txt2(&photocraft_text::psd::build_txt2_at(&[(0, &layer)], Some(&txt2), doc.resolution_dpi).unwrap()).unwrap();
    assert!(legacy(&unedited) == legacy(&before), "an unedited layer leaves the legacy text object alone");
    assert!(unedited.path(&["DocumentResources", "FontSet"]) == before.path(&["DocumentResources", "FontSet"]), "and the font list it indexes");

    // Edited: only the size.
    let mut bigger = layer.clone();
    for run in &mut bigger.runs {
        run.style.size_pt += 7.0;
    }
    let edited = photocraft_text::psd::parse_txt2(&photocraft_text::psd::build_txt2_at(&[(0, &bigger)], Some(&txt2), doc.resolution_dpi).unwrap()).unwrap();
    let (was, now) = (features(&legacy(&before)).expect("features"), features(&legacy(&edited)).expect("features"));
    let size = |f: &E| f.get("FontSize").and_then(E::as_f64).expect("FontSize");
    assert!((size(&now) - size(&was) - 7.0).abs() < 1e-6, "the legacy size follows the edit: {} -> {}", size(&was), size(&now));
    let rest = |f: &E| items(f).into_iter().filter(|(k, _)| k != "FontSize").collect::<Vec<_>>();
    let changed: Vec<String> =
        rest(&was).iter().zip(rest(&now).iter()).filter(|(a, b)| a != b).map(|(a, b)| format!("{}: {:?} -> {:?}", a.0, a.1, b.1)).collect();
    assert!(rest(&was) == rest(&now), "every other style key of the run is as the file has it; changed: {changed:?}");
    let others = |entry: &E, key: &str| entry.path(&["Model", key]).cloned();
    for key in ["Text", "ParagraphRun", "KernRun"] {
        assert!(others(&legacy(&edited), key) == others(&legacy(&before), key), "{key} is untouched");
    }
    assert!(legacy(&edited).get("View") == legacy(&before).get("View"), "the view is untouched");
    let lengths = |entry: &E| {
        entry
            .path(&["Model", "StyleRun", "RunArray"])
            .and_then(E::as_array)
            .map(|rs| rs.iter().map(|r| r.get("Length").and_then(E::as_i64)).collect::<Vec<_>>())
    };
    assert!(lengths(&legacy(&edited)) == lengths(&legacy(&before)), "the runs still cover the text");
}
