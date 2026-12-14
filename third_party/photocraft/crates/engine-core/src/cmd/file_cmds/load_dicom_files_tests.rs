//! #13912: Load Multiple DICOM Files is registered, and until its dialog is specified it fails
//! with a readable error for any parameters instead of crashing or changing anything.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;

const CMD: &str = "file.scripts.loadMultipleDicomFiles";

#[test]
fn is_registered_and_refuses_every_parameter_shape() {
    let mut s = crate::session();
    assert!(crate::registry::find(CMD).is_some(), "the command is listed");
    let documents = s.documents().len();
    for params in [
        json!({}),
        json!(null),
        json!("x"),
        json!(7),
        json!([1, 2]),
        json!({"paths": 5}),
        json!({"paths": ["/no/such/file.dcm"]}),
        json!({"path": "/no/such/file.dcm"}),
    ] {
        let error = s.execute(CMD, params.clone()).expect_err(&format!("{params} must be refused"));
        let text = error.to_string();
        // The engine refuses parameters the command does not declare; an empty call reaches it.
        if params == json!({}) || params.is_null() {
            assert!(text.contains("not supported"), "{params}: {text}");
        } else {
            assert!(text.contains(CMD), "{params}: {text}");
        }
    }
    assert_eq!(s.documents().len(), documents, "a refused command opens nothing");
}
