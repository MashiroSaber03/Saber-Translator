//! Artboards to Files' Export Options (#13636): each per-file-type option reaches the written
//! file, no option leaves the output as it was, and bad values are refused before anything is
//! written.

use super::*;
use crate::color_cmds::ColorExt;
use photocraft_geom::Rect;

/// 64 x 48, transparent, with two boards: "Clear" (transparent, 32 wide, centred on a 16 wide
/// red square, so its left and right quarters are empty, #14568) and "White" (white background,
/// empty).
fn session() -> (Session, u64, u64) {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 64, "height": 48, "background": "transparent"})).unwrap();
    s.edit("Red", |doc, active| {
        let fmt = doc.pixel_format();
        let mut l = Layer::raster("Red", fmt);
        l.surface_mut().unwrap().fill_rect(Rect::new(0, 0, 16, 24), &photocraft_raster::from_rgba(&fmt, [1.0, 0.0, 0.0, 1.0]));
        let id = doc.insert_above(None, l);
        *active = Some(id);
        Ok(id)
    })
    .unwrap();
    let clear = s.execute("layer.new.artboardFromLayers", json!({"name": "Clear", "background": "transparent", "width": 32, "height": 24})).unwrap();
    let white = s.execute("layer.new.artboard", json!({"rect": [40, 0, 16, 16], "name": "White", "background": "white"})).unwrap();
    (s, clear["layer"].as_u64().unwrap(), white["layer"].as_u64().unwrap())
}

/// Exports `board` with `extra` params as `format` and returns the file's bytes.
fn export(s: &mut Session, dir: &str, board: u64, format: &str, extra: Value) -> Vec<u8> {
    let mut p = json!({"dir": dir, "prefix": "", "format": format, "artboards": [board]});
    if let (Some(p), Some(extra)) = (p.as_object_mut(), extra.as_object()) {
        p.extend(extra.clone());
    }
    let r = s.execute("file.export.artboardsToFiles", p).unwrap();
    std::fs::read(r["files"][0].as_str().unwrap()).unwrap()
}

/// A fresh, empty folder for one test's files.
fn tmp(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("photocraft-13636-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.to_string_lossy().into_owned()
}

/// PNG IHDR: (colour type, interlace method).
fn png_header(b: &[u8]) -> (u8, u8) {
    assert_eq!(&b[12..16], b"IHDR");
    (b[25], b[28])
}

fn has(b: &[u8], needle: &[u8]) -> bool {
    b.windows(needle.len()).any(|w| w == needle)
}

/// A little- or big-endian TIFF's first-IFD value of `tag` (SHORT or LONG), if present.
fn tiff_tag(b: &[u8], tag: u16) -> Option<u32> {
    let le = &b[0..2] == b"II";
    let u16_at = |o: usize| if le { u16::from_le_bytes([b[o], b[o + 1]]) } else { u16::from_be_bytes([b[o], b[o + 1]]) };
    let u32_at =
        |o: usize| if le { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) } else { u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) };
    let ifd = u32_at(4) as usize;
    (0..usize::from(u16_at(ifd)))
        .map(|i| ifd + 2 + i * 12)
        .find(|&e| u16_at(e) == tag)
        .map(|e| if u16_at(e + 2) == 3 { u32::from(u16_at(e + 8)) } else { u32_at(e + 8) })
}

#[test]
fn without_options_the_files_are_as_before() {
    let (mut s, clear, white) = session();
    let dir = &tmp("plain");
    let png = export(&mut s, dir, clear, "png", json!({}));
    assert_eq!(png_header(&png), (6, 0), "RGBA, not interlaced");
    assert!(has(&png, b"iCCP"), "the profile is embedded");
    let bmp = export(&mut s, dir, white, "bmp", json!({}));
    assert_eq!(u16::from_le_bytes([bmp[28], bmp[29]]), 24, "an opaque board is a 24-bit BMP");
    let tif = export(&mut s, dir, white, "tiff", json!({}));
    assert_eq!(tiff_tag(&tif, 259), Some(1), "uncompressed");
    let psd = export(&mut s, dir, clear, "psd", json!({}));
    let doc = photocraft_io::import("x.psd", &psd).unwrap().document;
    assert_eq!(doc.artboards().len(), 1, "the board is kept");
    assert!(doc.icc_profile.is_none(), "a document without a profile of its own writes a PSD without one, as before");
    // Explicit nulls are the same as no option.
    let nulls = json!({"iccProfile": null, "bmpBits": null, "pngInterlaced": null, "transparency": null, "preserveArtboard": null, "tiffCompression": null});
    assert_eq!(export(&mut s, dir, clear, "png", nulls.clone()), png);
    assert_eq!(export(&mut s, dir, white, "bmp", nulls), bmp);
}

#[test]
fn bmp_depth_reaches_the_file() {
    let (mut s, clear, white) = session();
    let dir = &tmp("bmp");
    let bits = |b: &[u8]| u16::from_le_bytes([b[28], b[29]]);
    // 32 bits on an opaque board adds an opaque alpha; 24 on a transparent one drops it.
    let b32 = export(&mut s, dir, white, "bmp", json!({"bmpBits": 32}));
    assert_eq!(bits(&b32), 32);
    let b24 = export(&mut s, dir, clear, "bmp", json!({"bmpBits": 24}));
    assert_eq!(bits(&b24), 24);
    let img = photocraft_io::import("x.bmp", &b24).unwrap().document;
    let px = photocraft_compose::flatten(&img).px.clone();
    // The empty right quarter of the board is white, the square in the middle red.
    assert_eq!(px[(10 * 32 + 28) as usize], [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(px[(10 * 32 + 12) as usize], [1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn tiff_compression_reaches_the_file() {
    let (mut s, _, white) = session();
    let dir = &tmp("tiff");
    for (name, tag) in [("none", 1), ("lzw", 5), ("zip", 8)] {
        let tif = export(&mut s, dir, white, "tiff", json!({"tiffCompression": name}));
        assert_eq!(tiff_tag(&tif, 259), Some(tag), "{name}");
    }
}

#[test]
fn png_interlace_and_transparency_reach_the_file() {
    let (mut s, clear, _) = session();
    let dir = &tmp("png");
    let png = export(&mut s, dir, clear, "png", json!({"pngInterlaced": true}));
    assert_eq!(png_header(&png), (6, 1), "Adam7");
    let png = export(&mut s, dir, clear, "png", json!({"transparency": true, "pngInterlaced": false}));
    assert_eq!(png_header(&png), (6, 0));
    let png = export(&mut s, dir, clear, "png", json!({"transparency": false}));
    assert_eq!(png_header(&png).0, 2, "Transparency off writes RGB without alpha");
    let img = photocraft_io::import("x.png", &png).unwrap().document;
    let px = photocraft_compose::flatten(&img).px.clone();
    assert_eq!(px[(10 * 32 + 28) as usize], [1.0, 1.0, 1.0, 1.0], "the empty part is white");
    assert_eq!(px[(10 * 32 + 12) as usize], [1.0, 0.0, 0.0, 1.0]);
    // Transparency is a PNG option: a PSD keeps its transparent board.
    let psd = export(&mut s, dir, clear, "psd", json!({"transparency": false}));
    let doc = photocraft_io::import("x.psd", &psd).unwrap().document;
    assert_eq!(doc.layers.len(), 1, "no Background added");
}

#[test]
fn include_icc_profile_reaches_the_file() {
    let (mut s, clear, white) = session();
    let dir = &tmp("icc");
    for on in [true, false] {
        let p = json!({"iccProfile": on});
        assert_eq!(has(&export(&mut s, dir, clear, "png", p.clone()), b"iCCP"), on, "png {on}");
        assert_eq!(has(&export(&mut s, dir, white, "jpg", p.clone()), b"ICC_PROFILE\0"), on, "jpg {on}");
        assert_eq!(tiff_tag(&export(&mut s, dir, white, "tiff", p.clone()), 34675).is_some(), on, "tiff {on}");
        let psd = export(&mut s, dir, clear, "psd", p);
        assert_eq!(photocraft_io::import("x.psd", &psd).unwrap().document.icc_profile.is_some(), on, "psd {on}");
    }
    // The source document is not given one.
    assert!(s.active().unwrap().doc.icc_profile.is_none());
}

#[test]
fn layered_artboard_export_embeds_the_session_profile_only_for_untagged_documents() {
    for (mode, key, working, tagged) in
        [(ColorMode::Rgb, "workingRgb", "prophoto-compat", "display-p3"), (ColorMode::Grayscale, "workingGray", "gray-gamma-2.2", "sgray")]
    {
        let (mut s, clear, _) = session();
        if mode == ColorMode::Grayscale {
            s.execute("image.mode.grayscale", json!({})).unwrap();
        }
        s.execute("edit.assignProfile", json!({"profile": "none"})).unwrap();
        let mut settings = json!({});
        settings[key] = json!(working);
        s.execute("edit.colorSettings", settings).unwrap();
        let original = s.active().unwrap().doc.clone();
        let expected = s.color().working(mode).to_bytes();
        assert_eq!(original.mode, mode);
        assert!(original.icc_profile.is_none());
        assert_ne!(expected, crate::color_cmds::working_profile(mode).to_bytes());

        let dir = &tmp("working-icc");
        let embedded = |s: &mut Session, format, options| {
            let bytes = export(s, dir, clear, format, options);
            photocraft_io::import(&format!("board.{format}"), &bytes).unwrap().document.icc_profile
        };
        for format in ["psd", "psb"] {
            assert_eq!(embedded(&mut s, format, json!({"iccProfile": true})), Some(expected.clone()));
            assert_eq!(embedded(&mut s, format, json!({"iccProfile": false})), None);
            assert_eq!(embedded(&mut s, format, json!({})), None);
        }
        assert!(std::sync::Arc::ptr_eq(&s.active().unwrap().doc, &original));

        s.execute("edit.assignProfile", json!({"profile": tagged})).unwrap();
        let tagged = s.active().unwrap().doc.icc_profile.clone().unwrap();
        assert_ne!(tagged, expected);
        assert_eq!(embedded(&mut s, "psd", json!({"iccProfile": true})), Some(tagged));
    }
}

#[test]
fn flat_artboard_export_embeds_the_session_profile_without_changing_samples() {
    for (mode, key, working, tagged) in
        [(ColorMode::Rgb, "workingRgb", "prophoto-compat", "display-p3"), (ColorMode::Grayscale, "workingGray", "gray-gamma-2.2", "sgray")]
    {
        let (mut s, clear, _) = session();
        if mode == ColorMode::Grayscale {
            s.execute("image.mode.grayscale", json!({})).unwrap();
        }
        s.execute("edit.assignProfile", json!({"profile": "none"})).unwrap();
        let mut settings = json!({});
        settings[key] = json!(working);
        s.execute("edit.colorSettings", settings).unwrap();
        let original = s.active().unwrap().doc.clone();
        let expected = s.color().working(mode).to_bytes();
        assert!(original.icc_profile.is_none());
        let dir = &tmp("flat-working-icc");
        let decode = |s: &mut Session, format, options| photocraft_codecs::decode(&export(s, dir, clear, format, options)).unwrap();
        let formats: &[&str] = if mode == ColorMode::Rgb { &["png", "jpg", "tiff", "webp"] } else { &["png", "jpg", "tiff"] };
        for &format in formats {
            let tagged_file = decode(&mut s, format, json!({"iccProfile": true}));
            let off = decode(&mut s, format, json!({"iccProfile": false}));
            let unset = decode(&mut s, format, json!({}));
            assert_eq!(tagged_file.icc.as_deref(), Some(expected.as_slice()), "{mode:?} {format}");
            assert_eq!(off.icc, None, "{mode:?} {format}");
            assert_ne!(unset.icc.as_deref(), Some(expected.as_slice()), "{mode:?} {format}: unset retains the legacy profile");
            assert_eq!(tagged_file.layout(), off.layout());
            assert_eq!(tagged_file.data(), off.data(), "{mode:?} {format}: embedding does not convert samples");
        }
        let png24 = decode(&mut s, "png24", json!({"iccProfile": true}));
        assert!(png24.layout().is_rgb());
        let target = if mode == ColorMode::Grayscale { Session::new().color().working(ColorMode::Rgb).to_bytes() } else { expected.clone() };
        assert_eq!(png24.icc.as_deref(), Some(target.as_slice()), "{mode:?} PNG-24");
        assert!(std::sync::Arc::ptr_eq(&s.active().unwrap().doc, &original));

        s.execute("edit.assignProfile", json!({"profile": working})).unwrap();
        let reference = decode(&mut s, "png24", json!({"iccProfile": true}));
        assert_eq!(png24.data(), reference.data(), "{mode:?} PNG-24 interprets the source in the working space before conversion");

        s.execute("edit.assignProfile", json!({"profile": tagged})).unwrap();
        let own = s.active().unwrap().doc.icc_profile.clone().unwrap();
        for &format in formats {
            assert_eq!(decode(&mut s, format, json!({"iccProfile": true})).icc.as_deref(), Some(own.as_slice()), "{mode:?} {format}: tag wins");
        }
    }
}

#[test]
fn webp_artboard_export_converts_working_gray_before_expanding_to_rgb() {
    let (mut s, clear, _) = session();
    s.execute("image.mode.grayscale", json!({})).unwrap();
    s.execute("edit.assignProfile", json!({"profile": "none"})).unwrap();
    let working = "dot-gain-20-compat";
    s.execute("edit.colorSettings", json!({"workingGray": working})).unwrap();
    let original = s.active().unwrap().doc.clone();
    assert!(original.icc_profile.is_none());
    let dir = &tmp("webp-working-gray");
    let decode = |s: &mut Session, options| photocraft_codecs::decode(&export(s, dir, clear, "webp", options)).unwrap();
    let legacy = decode(&mut s, json!({}));
    let output = decode(&mut s, json!({"iccProfile": true}));
    assert!(output.layout().is_rgb(), "WebP reads back RGB after expanding grayscale");
    assert!(output.icc.is_none(), "the conversion discards the Gray tag before expanding");
    assert_ne!(output.data(), legacy.data(), "the fixture distinguishes conversion from the legacy untagged assumption");
    assert!(std::sync::Arc::ptr_eq(&s.active().unwrap().doc, &original));

    s.execute("edit.assignProfile", json!({"profile": working})).unwrap();
    let reference = decode(&mut s, json!({"iccProfile": true}));
    assert_eq!(output.data(), reference.data(), "untagged samples are interpreted in the same color space as explicitly tagged samples");
    assert_eq!(output.icc, reference.icc);
}

#[test]
fn denied_artboard_working_profile_leaves_the_selection_floating_and_writes_nothing() {
    fn deny_profile_path(id: &str, p: &Value) -> crate::Result<()> {
        if id == "edit.profileInfo" && p.get("profile").and_then(Value::as_str).is_some_and(|path| path.ends_with("blocked-artboard.icc")) {
            return Err(EngineError::Other("denied Artboards to Files profile read".into()));
        }
        Ok(())
    }

    let (mut s, clear, _) = session();
    let profile = tempfile::tempdir().unwrap();
    let path = profile.path().join("blocked-artboard.icc");
    std::fs::write(&path, s.color().working(ColorMode::Rgb).to_bytes().as_slice()).unwrap();
    s.execute("edit.colorSettings", json!({"workingRgb": path.to_string_lossy()})).unwrap();
    let layer = s.active().unwrap().doc.layer(LayerId(clear)).unwrap().children().unwrap()[0].id.0;
    s.execute("layer.select", json!({"layer": layer})).unwrap();
    s.execute("select.rect", json!({"x": 0, "y": 0, "width": 2, "height": 2})).unwrap();
    s.execute("select.float", json!({"dx": 2})).unwrap();
    assert!(crate::float_cmds::floating(s.active().unwrap()).is_some());
    let original = s.active().unwrap().doc.clone();
    let history = s.active().unwrap().history.entries();

    let _authorization = crate::jobs::render_authorization_scope(Some(deny_profile_path));
    let output = tempfile::tempdir().unwrap();
    for format in [".PSB", ".PNG-24", ".JPEG", ".TIF", ".WEBP"] {
        let options = json!({"dir": output.path().to_string_lossy(), "format": format, "iccProfile": true});
        let error = s.execute("file.export.artboardsToFiles", options).unwrap_err();
        assert!(error.to_string().contains("denied Artboards to Files profile read"), "{format}: {error}");
    }
    for format in ["bmp", "gif", "pdf", "png8", "png-8", "foo.webp", "tga"] {
        let options = json!({"format": format, "iccProfile": true});
        assert!(crate::color_cmds::check_export_working_profile(&s, "file.export.artboardsToFiles", &options).is_ok(), "{format}: no implicit ICC read");
    }
    assert_eq!(std::fs::read_dir(output.path()).unwrap().count(), 0);
    assert!(crate::float_cmds::floating(s.active().unwrap()).is_some());
    assert!(std::sync::Arc::ptr_eq(&s.active().unwrap().doc, &original));
    assert_eq!(s.active().unwrap().history.entries(), history);
}

#[test]
fn psd_options_reach_the_file() {
    let (mut s, clear, _) = session();
    let dir = &tmp("psd");
    let merged = |b: &[u8]| craft_psd::PsdFile::from_bytes(b).unwrap().has_real_merged_data();
    for on in [true, false] {
        assert_eq!(merged(&export(&mut s, dir, clear, "psd", json!({"maximizeCompatibility": on}))), Some(on), "{on}");
    }
    let psd = export(&mut s, dir, clear, "psd", json!({"preserveArtboard": false}));
    let doc = photocraft_io::import("x.psd", &psd).unwrap().document;
    assert!(doc.artboards().is_empty(), "written as a plain group");
    let group = doc.layers.first().unwrap();
    assert_eq!(group.name, "Clear");
    assert_eq!(group.children().unwrap().first().unwrap().name, "Red");
    let psd = export(&mut s, dir, clear, "psd", json!({"preserveArtboard": true}));
    assert_eq!(photocraft_io::import("x.psd", &psd).unwrap().document.artboards().len(), 1);
    // The source document keeps its board.
    assert_eq!(s.active().unwrap().doc.artboards().len(), 2);
}

#[test]
fn jpeg_quality_reaches_the_file() {
    let (mut s, clear, _) = session();
    let dir = &tmp("jpeg");
    s.execute("filter.noise.addNoise", json!({"amount": 60})).ok();
    let low = export(&mut s, dir, clear, "jpg", json!({"quality": 0}));
    let frac = export(&mut s, dir, clear, "jpg", json!({"quality": 7.6}));
    let high = export(&mut s, dir, clear, "jpg", json!({"quality": 12}));
    assert!(low.len() < frac.len() && frac.len() < high.len(), "{} {} {}", low.len(), frac.len(), high.len());
}

#[test]
fn bad_option_values_are_errors_and_write_nothing() {
    let (mut s, clear, _) = session();
    let dir = &tmp("bad");
    for bad in [
        json!({"tiffCompression": "jpeg"}),
        json!({"tiffCompression": "rle"}),
        json!({"tiffCompression": 5}),
        json!({"bmpBits": 16}),
        json!({"bmpBits": 17}),
        json!({"bmpBits": "24"}),
        json!({"bmpBits": -1}),
        json!({"quality": "high"}),
        json!({"quality": [8]}),
        json!({"quality": -1}),
        json!({"quality": 12.5}),
        json!({"quality": 13}),
        json!({"iccProfile": "yes"}),
        json!({"pngInterlaced": 1}),
        json!({"transparency": {}}),
        json!({"preserveArtboard": "false"}),
        json!({"maximizeCompatibility": 0}),
        json!({"tgaBits": 16}),
    ] {
        let mut p = json!({"dir": dir, "format": "png", "artboards": [clear]});
        if let (Some(p), Some(bad)) = (p.as_object_mut(), bad.as_object()) {
            p.extend(bad.clone());
        }
        let r = s.execute("file.export.artboardsToFiles", p);
        assert!(matches!(r, Err(EngineError::BadParams { .. })), "{bad}: {r:?}");
        assert_eq!(std::fs::read_dir(dir).unwrap().count(), 0, "{bad}: nothing written");
    }
}

/// What a file could not hold comes back as a warning naming the file, as Save a Copy reports it:
/// a 24-bit BMP of the transparent board is composited over white.
#[test]
fn export_warnings_reach_the_result() {
    let (mut s, clear, white) = session();
    let dir = &tmp("warnings");
    let r = s.execute("file.export.artboardsToFiles", json!({"dir": dir, "prefix": "", "format": "bmp", "artboards": [clear], "bmpBits": 24})).unwrap();
    let warnings = r["warnings"].as_array().unwrap();
    assert!(warnings.iter().any(|w| w.as_str().is_some_and(|w| w.starts_with("Clear.bmp: ") && w.contains("over white"))), "{r}");
    let opaque = s.execute("file.export.artboardsToFiles", json!({"dir": dir, "prefix": "", "format": "png", "artboards": [white]})).unwrap();
    let warnings = opaque["warnings"].as_array().unwrap();
    assert!(warnings.iter().all(|w| w.as_str().is_some_and(|w| w.starts_with("White.png: ") && !w.contains("over white"))), "{opaque}");
}
