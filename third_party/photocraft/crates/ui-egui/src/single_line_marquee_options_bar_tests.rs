//! Single-line marquees show unavailable controls without changing stored marquee options (#18177).

use egui::accesskit::{Role, Toggled};
use egui::{Event, Modifiers, PointerButton};
use egui_kittest::kittest::{NodeT, Queryable};
use egui_kittest::{Harness, Node};

use crate::PhotocraftApp;
use crate::options_bar_mode_wheel_tests::harness;
use crate::state::Tool;

fn control<'a>(h: &'a Harness<'_, Box<PhotocraftApp>>, role: Role, label: &str) -> Result<Node<'a>, String> {
    h.query_all_by_role(role)
        .filter(|n| n.accesskit_node().label().is_some_and(|l| l.trim_end_matches(':') == label))
        .min_by(|a, b| a.rect().top().total_cmp(&b.rect().top()))
        .ok_or_else(|| format!("missing {label} in the options bar"))
}

#[test]
fn single_line_marquees_show_blank_disabled_sizes_and_keep_saved_options() -> Result<(), String> {
    let mut h = harness(Tool::RectMarquee);
    let options = &mut h.state_mut().ui.tool_options;
    options.anti_alias = true;
    options.marquee_style = "fixedSize".into();
    options.marquee_unit = "pixels".into();
    options.marquee_width = 31.0;
    options.marquee_height = 17.0;

    for tool in [Tool::SingleRowMarquee, Tool::SingleColumnMarquee] {
        h.state_mut().ui.tool = tool;
        h.run_steps(4);

        let anti_alias = control(&h, Role::CheckBox, "Anti-alias")?;
        assert!(anti_alias.accesskit_node().is_disabled());
        assert_eq!(anti_alias.accesskit_node().toggled(), Some(Toggled::False));
        let style = control(&h, Role::ComboBox, "Style")?;
        assert!(style.accesskit_node().is_disabled());
        assert_eq!(style.value().as_deref(), Some("Normal"));
        for label in ["Width", "Height"] {
            let side = control(&h, Role::SpinButton, label)?;
            assert!(side.accesskit_node().is_disabled(), "{label}");
            assert!(side.value().as_deref().is_none_or(str::is_empty), "{label}");
            assert_eq!(side.accesskit_node().numeric_value(), None, "{label}");
        }
        assert!(control(&h, Role::Button, "Swaps height and width")?.accesskit_node().is_disabled());
        let pos = anti_alias.rect().center();
        h.event(Event::PointerMoved(pos));
        for pressed in [true, false] {
            h.event(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
            h.run_steps(1);
        }

        let options = &h.state().ui.tool_options;
        assert!(options.anti_alias);
        assert_eq!(options.marquee_style, "fixedSize");
        assert_eq!(options.marquee_unit, "pixels");
        assert_eq!((options.marquee_width, options.marquee_height), (31.0, 17.0));
    }

    for tool in [Tool::RectMarquee, Tool::EllipseMarquee] {
        h.state_mut().ui.tool = tool;
        h.run_steps(4);

        let anti_alias = control(&h, Role::CheckBox, "Anti-alias")?;
        assert_eq!(anti_alias.accesskit_node().is_disabled(), tool == Tool::RectMarquee);
        assert_eq!(anti_alias.accesskit_node().toggled(), Some(Toggled::True));
        let style = control(&h, Role::ComboBox, "Style")?;
        assert!(!style.accesskit_node().is_disabled());
        assert_eq!(style.value().as_deref(), Some("Fixed Size"));
        for (label, value) in [("Width", 31.0), ("Height", 17.0)] {
            let side = control(&h, Role::SpinButton, label)?;
            assert!(!side.accesskit_node().is_disabled(), "{label}");
            assert_eq!(side.accesskit_node().numeric_value(), Some(value), "{label}");
        }
    }
    Ok(())
}
