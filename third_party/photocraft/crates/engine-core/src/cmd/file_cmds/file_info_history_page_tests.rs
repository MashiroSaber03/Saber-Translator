use serde_json::json;

use super::{encode, open_bytes_as};

#[test]
fn file_info_reads_and_preserves_photoshop_history_in_psd_tiff_and_jpeg() {
    let cases = [
        (r#"<r:Description r:about="" p:History="  Opened&#10;   Saved &amp; closed  "/>"#, "  Opened\n   Saved & closed  "),
        (
            r#"<r:Description r:about=""><p:History>  Opened
  <![CDATA[<dc:title>example</dc:title>]]> &amp; closed  </p:History></r:Description>"#,
            "  Opened\n  <dc:title>example</dc:title> & closed  ",
        ),
    ];
    for (property, expected) in cases {
        let packet = format!(
            r#"<meta:xmpmeta xmlns:meta="adobe:ns:meta/"><r:RDF xmlns:r="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:p="http://ns.adobe.com/photoshop/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/">{property}<r:Description r:about=""><dc:title xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Alt><rdf:li xml:lang="x-default">Original</rdf:li></rdf:Alt></dc:title></r:Description></r:RDF></meta:xmpmeta>"#
        );
        let mut source = crate::session();
        source.execute("file.new", json!({"width": 8, "height": 8, "background": "white"})).unwrap();
        source
            .edit("History fixture", |doc, _| {
                doc.metadata.xmp = Some(packet.clone().into());
                Ok(())
            })
            .unwrap();
        for name in ["history.psd", "history.tif", "history.jpg"] {
            let (bytes, _) = encode(&source.active().unwrap().doc, name, None).unwrap();
            let mut session = crate::session();
            open_bytes_as(&mut session, name, &bytes, None, None).unwrap();
            let mut info = session.execute("file.fileInfo", json!({})).unwrap();
            assert_eq!(info["history"], expected, "{name}");
            // The literal tag in the History CDATA must never be mistaken for the actual title.
            assert_eq!(info["title"], "Original", "{name}");
            let camera = info["camera"].clone();
            info["title"] = json!("Revised");
            info["history"] = json!("Cannot replace stored history");
            info["camera"] = json!({"make": "Cannot replace stored camera"});
            let edited = session.execute("file.fileInfo", info).unwrap();
            assert_eq!(edited["title"], "Revised", "{name}");
            assert_eq!(edited["history"], expected, "{name}");
            assert_eq!(edited["camera"], camera, "{name}");
            assert!(session.active().unwrap().doc.metadata.xmp.as_deref().unwrap().contains(property), "original property in {name}");
        }
    }
}

#[test]
fn file_info_does_not_take_history_from_a_foreign_namespace_or_nested_description() {
    let mut session = crate::session();
    session.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
    assert_eq!(session.execute("file.fileInfo", json!({})).unwrap()["history"], "");
    let packet = r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:p="http://ns.adobe.com/photoshop/1.0/" xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"><rdf:Description><p:History xmlns:p="urn:foreign">Foreign</p:History><xmpMM:History><rdf:Seq><rdf:li><rdf:Description p:History="Nested"/></rdf:li></rdf:Seq></xmpMM:History></rdf:Description></rdf:RDF>"#;
    session
        .edit("History decoys", |doc, _| {
            doc.metadata.xmp = Some(packet.into());
            Ok(())
        })
        .unwrap();
    assert_eq!(session.execute("file.fileInfo", json!({})).unwrap()["history"], "");
}
