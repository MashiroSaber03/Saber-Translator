//! Preferences > RAW Defaults shows proper names instead of words spelled out from the stored ids (#17770).

use craft::i18n::Folder;
use craft::i18n::matcher::Matcher;
use craft::ui::patterns::preferences::{PreferencesModel, SettingsDocument, row_matches};
use egui::accesskit::Role;
use egui_kittest::kittest::{NodeT, Queryable};
use photocraft_engine::prefs;

use super::{PrefPages, choice_label, rules, spelled};

/// The labels hang on stored ids written as text, so a renamed id would silently fall back to `spelled`.
#[test]
fn raw_choices_have_names_of_their_own() {
    for (path, ids) in [("rawDefaults.colorSpace", &["adobeRgb", "displayP3", "proPhoto", "srgb"][..]), ("rawDefaults.sharpenFor", &["glossy", "matte"][..])] {
        let offered = prefs::choices(path).expect("a choice setting");
        for id in ids {
            assert!(offered.contains(id), "{path} no longer offers {id}");
            assert_ne!(choice_label(id), spelled(id), "{path}: {id}");
        }
    }
}

#[test]
fn preferences_search_finds_the_raw_develop_switch() {
    let doc = SettingsDocument::new(PrefPages::default()).expect("the default preferences").rules(rules(&egui::Context::default()));
    let matcher = Matcher::new(&Folder::new("en"), "RAW Develop");
    let pages = PreferencesModel::pages(&doc);
    let found: Vec<&str> = pages.iter().flat_map(|p| &p.groups).flat_map(|g| &g.rows).filter(|r| row_matches(&matcher, r)).map(|r| r.key).collect();
    assert!(found.contains(&"rawDefaults.openInCameraRaw"), "{found:?}");
}

/// The real picker lists the built-in choices in display order and applies the selected stored id.
#[test]
fn raw_color_spaces_are_reordered_without_losing_one() {
    use super::super::tests::{app_with_store, prefs_harness};

    let (_, files) = app_with_store();
    let mut h = prefs_harness(&files, "rawDefaults", egui::vec2(1280.0, 800.0), |_| {});
    let choices = [
        ("Adobe RGB (1998) compatible", prefs::RawColorSpace::AdobeRgb),
        ("Display P3", prefs::RawColorSpace::DisplayP3),
        ("ProPhoto RGB", prefs::RawColorSpace::ProPhoto),
        ("Rec. 2020", prefs::RawColorSpace::Rec2020),
        ("sRGB IEC61966-2.1", prefs::RawColorSpace::Srgb),
        ("Lab Color", prefs::RawColorSpace::Lab),
    ];
    for (index, (label, expected)) in choices.iter().enumerate() {
        h.get_by_role_and_label(Role::ComboBox, "Color space").click();
        h.run_steps(4);
        let options = choices.each_ref().map(|(name, _)| {
            // An installed ICC profile can have the same display name. The built-in row always comes first.
            h.query_all_by_role(Role::ListBoxOption)
                .filter(|node| node.accesskit_node().label().as_deref() == Some(*name))
                .min_by(|a, b| a.rect().top().total_cmp(&b.rect().top()))
                .unwrap_or_else(|| panic!("missing built-in color space {name}"))
        });
        let positions = options.each_ref().map(|node| node.rect().center().y);
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]), "built-in choices appear in display order: {positions:?}");
        options[index].click();
        h.run_steps(4);
        super::super::apply_window(h.state_mut()).unwrap();
        assert_eq!(&h.state().session.prefs().raw_defaults.color_space, expected, "{label}");
    }
}
