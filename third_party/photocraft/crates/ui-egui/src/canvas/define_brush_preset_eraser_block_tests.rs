use craft::ui::dialog::DialogId;
use photocraft_engine::paint::TipShape;
use serde_json::json;

use crate::PhotocraftApp;
use crate::state::Tool;

const NAME: &str = "Sampled Eraser";

fn eraser(mode: &str, paint: bool) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
    app.run("file.new", json!({"width": 32, "height": 24, "background": "white"})).unwrap();
    if paint {
        app.run("select.rect", json!({"x": 4, "y": 4, "width": 8, "height": 6})).unwrap();
        app.run("edit.fill", json!({"color": "#000000"})).unwrap();
    }
    crate::tool_memory::select(&mut app, Tool::Eraser);
    crate::canvas::strokes::set_eraser_mode(&mut app, mode);
    app
}

fn open_define_dialog(app: &mut PhotocraftApp) -> DialogId {
    let ctx = app.ctx().clone();
    crate::menus::invoke(app, &ctx, "edit.defineBrushPreset", json!({})).unwrap();
    let id = app.framework.dialogs.stack().top().expect("the Brush Name dialog");
    app.framework.dialogs.set_json_field(&ctx, id, "name", json!(NAME)).unwrap();
    id
}

#[test]
fn confirming_the_brush_name_only_switches_block_mode() {
    for (mode, expected) in [("block", "brush"), ("pencil", "pencil"), ("brush", "brush")] {
        let mut app = eraser(mode, true);
        let id = open_define_dialog(&mut app);
        assert_eq!(app.ui.tool_options.eraser_mode, mode, "opening the dialog leaves the mode alone");
        let ctx = app.ctx().clone();
        crate::dialogs::confirm(&mut app, &ctx, id).unwrap();

        assert_eq!(app.ui.tool, Tool::Eraser);
        assert_eq!(app.ui.tool_options.eraser_mode, expected);
        assert_eq!(app.session.tools.current_preset.as_deref(), Some(NAME));
        assert!(matches!(*app.session.tools.brush.tip, TipShape::Sampled(_)));
    }
}

#[test]
fn cancellation_and_a_refused_sample_leave_block_mode_and_tip_unchanged() {
    for cancel in [true, false] {
        let mut app = eraser("block", cancel);
        let before_brush = (*app.session.tools.brush).clone();
        let before_presets = app.run("brush.presets.list", json!({})).unwrap();
        let id = open_define_dialog(&mut app);
        let ctx = app.ctx().clone();
        if cancel {
            crate::dialogs::cancel(&mut app, &ctx, id).unwrap();
        } else {
            crate::dialogs::confirm(&mut app, &ctx, id).unwrap();
            assert!(app.ui.status_error);
            assert!(app.ui.status.contains("the pixels contain no paint"), "{}", app.ui.status);
        }

        assert_eq!(app.ui.tool, Tool::Eraser);
        assert_eq!(app.ui.tool_options.eraser_mode, "block");
        assert_eq!(*app.session.tools.brush, before_brush);
        assert_eq!(app.run("brush.presets.list", json!({})).unwrap(), before_presets);
    }
}
