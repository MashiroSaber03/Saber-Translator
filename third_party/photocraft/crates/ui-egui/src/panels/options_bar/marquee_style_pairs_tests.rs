//! #18144: Fixed Ratio and Fixed Size each keep their own Width and Height, so picking the other Style and back shows
//! the values entered before. A tool reset puts both back to 1 : 1 and 64 x 64 px; the two marquees share them.

use egui::accesskit::Role;
use egui::vec2;
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::json;

use crate::PhotocraftApp;
use crate::app::framework::BuildApp as _;
use crate::state::Tool;

type H = Harness<'static, Box<PhotocraftApp>>;

fn new_app() -> Box<PhotocraftApp> {
    PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default())
}

/// The options bar of `tool` over a new document, with the marquee's Style and pair set to `style`, `w` and `h`.
fn bar(tool: Tool, style: &str, w: f32, h: f32) -> H {
    let mut app = new_app();
    app.run("file.new", json!({"width": 400, "height": 200})).unwrap();
    app.ui.tool = tool;
    let o = &mut app.ui.tool_options;
    (o.marquee_style, o.marquee_width, o.marquee_height) = (style.into(), w, h);
    let mut h = Harness::builder().with_size(vec2(1600.0, 480.0)).build_app(|ui, app| crate::panels::options_bar(app, ui), app);
    h.run_steps(4);
    h
}

/// Picks `label` from the Style dropdown.
fn pick(h: &mut H, label: &str) {
    h.get_by_role_and_label(Role::ComboBox, "Style").click();
    h.run_steps(2);
    h.get_by_label(label).click();
    h.run_steps(3);
}

/// The stored pair and what the Width and Height fields show.
fn pair(h: &H) -> ([f32; 2], Vec<f64>) {
    let o = &h.state().ui.tool_options;
    let shown = h.query_all_by_role(Role::SpinButton).filter_map(|n| n.accesskit_node().numeric_value()).collect();
    ([o.marquee_width, o.marquee_height], shown)
}

#[test]
fn a_ratio_comes_back_after_fixed_size() {
    let mut h = bar(Tool::RectMarquee, "fixedRatio", 3.0, 2.0);
    pick(&mut h, "Fixed Size");
    assert_eq!(pair(&h).0, [64.0, 64.0], "Fixed Size starts at 64 x 64 px");
    pick(&mut h, "Fixed Ratio");
    let (stored, shown) = pair(&h);
    assert_eq!(stored, [3.0, 2.0], "the ratio entered before");
    assert!(shown.contains(&3.0) && shown.contains(&2.0), "the fields show it: {shown:?}");
}

#[test]
fn a_size_comes_back_after_fixed_ratio_and_normal() {
    let mut h = bar(Tool::RectMarquee, "fixedSize", 100.0, 50.0);
    pick(&mut h, "Fixed Ratio");
    assert_eq!(pair(&h).0, [1.0, 1.0], "Fixed Ratio starts at 1 : 1");
    pick(&mut h, "Fixed Size");
    assert_eq!(pair(&h).0, [100.0, 50.0], "the size entered before");
    pick(&mut h, "Normal");
    pick(&mut h, "Fixed Size");
    assert_eq!(pair(&h).0, [100.0, 50.0], "Normal in between keeps it too");
}

#[test]
fn the_elliptical_marquee_shares_the_pairs_and_a_reset_restores_them() {
    let mut h = bar(Tool::RectMarquee, "fixedRatio", 3.0, 2.0);
    pick(&mut h, "Fixed Size");
    h.state_mut().ui.tool = Tool::EllipseMarquee;
    h.run_steps(2);
    pick(&mut h, "Fixed Ratio");
    assert_eq!(pair(&h).0, [3.0, 2.0], "the ratio typed in the Rectangular Marquee");

    let ctx = h.ctx.clone();
    crate::menus::invoke(h.state_mut(), &ctx, crate::tools::tool_reset::RESET, json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(h.state().ui.tool_options.marquee_style, "normal");
    pick(&mut h, "Fixed Ratio");
    assert_eq!(pair(&h).0, [1.0, 1.0], "Reset Tool puts the ratio back to 1 : 1");
    pick(&mut h, "Fixed Size");
    assert_eq!(pair(&h).0, [64.0, 64.0], "and the size to 64 x 64 px");
}

#[test]
fn ui_set_switches_style_like_the_dropdown() {
    let mut app = new_app();
    let ctx = app.ctx().clone();
    let mut set = |params: serde_json::Value| {
        let (req, _rx) = crate::control::ControlRequest::new("ui.set", params);
        match crate::control::handle(&mut app, &ctx, &req) {
            crate::control::Reply::Done(v) => assert_eq!(v["ok"], true, "{v}"),
            _ => panic!("expected an immediate reply"),
        }
        let o = &app.ui.tool_options;
        [o.marquee_width, o.marquee_height]
    };
    set(json!({"marqueeStyle": "fixedRatio", "marqueeSize": [3, 2]}));
    assert_eq!(set(json!({"marqueeStyle": "fixedSize"})), [64.0, 64.0]);
    assert_eq!(set(json!({"marqueeStyle": "fixedRatio"})), [3.0, 2.0]);
}
