//! #17549: the default gradient library matches the reference group's order, sizes and
//! `Family_NN` names (colours stay our own).

use serde_json::json;

use super::builtin;

#[test]
fn default_gradient_library_has_twelve_reference_groups() {
    let groups = builtin();
    let expected: &[(&str, usize)] = &[
        ("Basics", 3),
        ("Blues", 32),
        ("Purples", 23),
        ("Pinks", 17),
        ("Reds", 7),
        ("Oranges", 13),
        ("Greens", 31),
        ("Grays", 14),
        ("Cloud", 8),
        ("Iridescent", 22),
        ("Pastels", 9),
        ("Neutrals", 4),
    ];
    assert_eq!(groups.len(), expected.len(), "exactly twelve default groups");
    let mut total = 0;
    for (g, &(name, n)) in groups.iter().zip(expected) {
        assert_eq!(g.name, name);
        assert_eq!(g.items.len(), n, "{name}");
        total += n;
    }
    assert_eq!(total, 183);

    let basics = &groups[0].items;
    assert_eq!(basics[0].name, "Foreground to Background");
    assert_eq!(basics[0].stops, vec![(0.0, super::StopColor::Foreground), (1.0, super::StopColor::Background)]);
    assert!(basics[0].opacity.is_empty());
    assert_eq!(basics[1].name, "Foreground to Transparent");
    assert_eq!(basics[1].stops, vec![(0.0, super::StopColor::Foreground), (1.0, super::StopColor::Foreground)]);
    assert_eq!(basics[1].opacity, vec![(0.0, 1.0), (1.0, 0.0)]);
    assert_eq!(basics[2].name, "Black, White");

    let names = |g: &crate::presets::Group<super::GradientPreset>| g.items.iter().map(|p| p.name.clone()).collect::<Vec<_>>();
    let numbered = |prefix: &str, n: usize| (1..=n).map(|i| format!("{prefix}_{:02}", i)).collect::<Vec<_>>();
    assert_eq!(names(&groups[1]), numbered("Blue", 32));
    assert_eq!(names(&groups[2]), numbered("Purple", 23));
    assert_eq!(names(&groups[3]), numbered("Pink", 17));
    assert_eq!(names(&groups[4]), numbered("Red", 7));
    assert_eq!(names(&groups[5]), numbered("Orange", 13));
    assert_eq!(names(&groups[6]), numbered("Green", 31));
    assert_eq!(names(&groups[7]), numbered("Gray", 14));
    assert_eq!(names(&groups[8]), numbered("Cloud", 8));
    assert_eq!(names(&groups[9]), numbered("Iridescent", 22));
    assert_eq!(names(&groups[10]), numbered("Pastels", 9));
    assert_eq!(names(&groups[11]), ["Off white_01", "Off white_02", "Sand_01", "Sand_02"].map(str::to_owned).to_vec());

    assert!(!groups.iter().any(|g| g.name == "Browns" || g.name == "Rainbows"));
    for g in &groups[1..] {
        for p in &g.items {
            assert!(p.stops.len() >= 2 && p.stops.len() <= 5, "{} has {} stops", p.name, p.stops.len());
            assert!(p.opacity.is_empty(), "{} stays fully opaque in the solid library", p.name);
        }
    }
}

#[test]
fn gradient_presets_list_returns_the_default_library() {
    let mut s = crate::session();
    let v = s.execute("gradient.presets.list", json!({})).unwrap();
    let groups = v["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 12);
    assert_eq!(groups[0]["name"], "Basics");
    assert_eq!(groups[1]["presets"][0]["name"], "Blue_01");
    assert_eq!(groups[11]["presets"][3]["name"], "Sand_02");
    let total: usize = groups.iter().map(|g| g["presets"].as_array().unwrap().len()).sum();
    assert_eq!(total, 183);
    assert!(s.execute("gradient.presets.select", json!({"preset": "Blue_01"})).is_ok());
    assert!(s.execute("gradient.presets.select", json!({"preset": "Iridescent_22"})).is_ok());
    assert!(s.execute("gradient.presets.select", json!({"preset": "Off white_01"})).is_ok());
    assert!(s.execute("gradient.presets.select", json!({"preset": "Blue 01"})).is_err());
}
