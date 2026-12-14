//! #14142: the printed label is the document's tab title, then ` *` when it has unsaved changes.

use super::*;

/// Every inflated stream of a PDF, joined: the page content holds the label text.
fn streams(pdf: &[u8]) -> String {
    let mut out = String::new();
    let mut at = 0;
    while let Some(i) = pdf[at..].windows(7).position(|w| w == b"stream\n") {
        let start = at + i + 7;
        let mut text = String::new();
        let _ = std::io::Read::read_to_string(&mut flate2::read::ZlibDecoder::new(&pdf[start..]), &mut text);
        out.push_str(&text);
        at = start;
    }
    out
}

/// "oracle" with a pixel layer "Blue" active; `saved` makes it match the file on disk.
fn session(saved: bool) -> Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 30, "name": "oracle", "background": "#ffffff"})).unwrap();
    s.execute("layer.new.layer", json!({"name": "Blue"})).unwrap();
    if saved {
        let st = s.active_mut().unwrap();
        st.saved_revision = st.revision;
    }
    s
}

fn printed(s: &mut Session, extra: Value) -> String {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("photocraft-label-{}-{n}.pdf", std::process::id()));
    let mut p = json!({"output": path.to_string_lossy(), "dryRun": true, "paper": "a4"});
    p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    s.execute("file.print", p).unwrap();
    let content = streams(&std::fs::read(&path).unwrap());
    let _ = std::fs::remove_file(path);
    content
}

#[test]
fn the_label_is_the_title_the_dialog_passes() {
    let mut s = session(true);
    let content = printed(&mut s, json!({"labels": true, "labelText": "oracle @ 50% (Blue, RGB/8)"}));
    assert!(content.contains(&format!("{} Tj", pdf_string("oracle @ 50% (Blue, RGB/8)"))), "{content}");
}

#[test]
fn the_unsaved_mark_follows_the_title_only_when_unsaved() {
    let title = "oracle @ 100% (Blue, RGB/8)";
    let params = json!({"labels": true, "labelText": title});
    let content = printed(&mut session(false), params.clone());
    assert!(content.contains(&format!("{} Tj", pdf_string(&format!("{title} *")))), "{content}");
    let content = printed(&mut session(true), params);
    assert!(content.contains(&format!("{} Tj", pdf_string(title))) && !content.contains(" *"), "{content}");
}

#[test]
fn without_a_view_the_label_is_name_layer_mode_and_depth() {
    let content = printed(&mut session(true), json!({"labels": true}));
    assert!(content.contains(&format!("{} Tj", pdf_string("oracle (Blue, RGB/8)"))), "{content}");
    let content = printed(&mut session(false), json!({"labels": true}));
    assert!(content.contains(&format!("{} Tj", pdf_string("oracle (Blue, RGB/8) *"))), "{content}");
}

#[test]
fn labels_off_prints_no_label() {
    let content = printed(&mut session(false), json!({"labels": false, "labelText": "oracle @ 50% (Blue, RGB/8)"}));
    assert!(!content.contains("oracle"), "{content}");
}

#[test]
fn the_journal_keeps_the_print_without_the_title_so_another_document_is_labelled_with_its_own() {
    let mut s = session(true);
    printed(&mut s, json!({"labels": true, "labelText": "first document title"}));
    let (id, params) = s.journal.last().unwrap();
    assert_eq!(id, "file.print");
    assert!(params.get("labelText").is_none(), "{params}");
    assert_eq!(params["labels"], json!(true));
}

#[test]
fn a_later_print_of_another_document_does_not_reuse_the_earlier_title() {
    let mut s = session(true);
    printed(&mut s, json!({"labels": true, "labelText": "first document title"}));
    assert!(last_print(&s).unwrap().get("labelText").is_none(), "the title is not a remembered setting");
    s.execute("file.new", json!({"width": 40, "height": 30, "name": "second", "background": "#ffffff"})).unwrap();
    let path = std::env::temp_dir().join(format!("photocraft-label-one-copy-{}.pdf", std::process::id()));
    s.execute("file.printOneCopy", json!({"output": path.to_string_lossy(), "dryRun": true, "paper": "a4"})).unwrap();
    let content = streams(&std::fs::read(&path).unwrap());
    let _ = std::fs::remove_file(path);
    assert!(content.contains(&pdf_string("second")) || content.contains("second"), "labelled with its own name: {content}");
    assert!(!content.contains("first document title"), "{content}");
}
