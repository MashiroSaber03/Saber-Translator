use super::SavedPrefsExt;
use serde_json::json;

#[test]
fn artboard_guides_load_with_old_settings_and_round_trip_independently() {
    let mut session = crate::session();
    let old = json!({"guidesGridAndSlices": {"guideColor": "#123456"}});
    assert!(session.load_prefs_json(&old.to_string()).unwrap().is_empty());
    let section = json!({"path": "guidesGridAndSlices"});
    let defaults = session.execute("prefs.get", section.clone()).unwrap();
    assert_eq!(defaults["guideColor"], "#123456");
    assert_eq!(defaults["artboardGuideColor"], "#4a84ff");
    assert_eq!(defaults["inactiveArtboardGuideColor"], "#4a84ff");
    assert_eq!(defaults["artboardGuideStyle"], "lines");
    assert_eq!(defaults["inactiveArtboardGuideStyle"], "dashedLines");
    assert_eq!(defaults["showInactiveArtboardGuides"], false);

    let edits = json!({"guidesGridAndSlices.artboardGuideStyle":"dashedLines",
        "guidesGridAndSlices.inactiveArtboardGuideStyle":"lines",
        "guidesGridAndSlices.artboardGuideColor":"#010203",
        "guidesGridAndSlices.inactiveArtboardGuideColor":"#a1b2c3",
        "guidesGridAndSlices.showInactiveArtboardGuides":true});
    session.execute("prefs.set", json!({"values":edits})).unwrap();
    let saved = session.prefs_to_json();
    let mut loaded = crate::session();
    assert!(loaded.load_prefs_json(&saved).unwrap().is_empty());
    for (key, value) in edits.as_object().unwrap() {
        assert_eq!(&loaded.execute("prefs.get", json!({"path":key})).unwrap(), value);
    }

    for (key, bad) in
        [("artboardGuideColor", "red"), ("inactiveArtboardGuideColor", "#123"), ("artboardGuideStyle", "dots"), ("inactiveArtboardGuideStyle", "solid")]
    {
        let path = format!("guidesGridAndSlices.{key}");
        assert!(loaded.execute("prefs.set", json!({"path":path, "value":bad})).is_err(), "{path} accepted {bad}");
    }
    loaded.execute("prefs.reset", section.clone()).unwrap();
    let mut fresh = crate::session();
    assert_eq!(loaded.execute("prefs.get", section.clone()).unwrap(), fresh.execute("prefs.get", section).unwrap());
}

#[test]
fn unreadable_artboard_settings_reset_individually() {
    let mut session = crate::session();
    let saved = json!({"guidesGridAndSlices": {
        "artboardGuideColor": "blue", "inactiveArtboardGuideColor": "AA4455",
        "inactiveArtboardGuideStyle": "dots", "artboardGuideStyle": "dashedLines",
        "showInactiveArtboardGuides": true
    }});
    assert_eq!(session.load_prefs_json(&saved.to_string()).unwrap().len(), 2);
    let section = session.execute("prefs.get", json!({"path": "guidesGridAndSlices"})).unwrap();
    assert_eq!(section["artboardGuideColor"], "#4a84ff");
    assert_eq!(section["inactiveArtboardGuideColor"], "AA4455");
    assert_eq!(section["artboardGuideStyle"], "dashedLines");
    assert_eq!(section["inactiveArtboardGuideStyle"], "dashedLines");
    assert_eq!(section["showInactiveArtboardGuides"], true);
}
