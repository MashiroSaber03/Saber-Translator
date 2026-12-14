//! Helpers shared by the Move tool's lock tests (#18131, #18138): a document with the Move tool
//! picked, locks set directly and the alerts a refused move leaves open.

use photocraft_doc::{LayerId, Locks};
use serde_json::Value;

use crate::PhotocraftApp;
use crate::state::Tool;

/// A new document made by `file.new` with `args`, the Move tool picked with Auto-Select and snapping off.
pub(super) fn move_app(args: Value) -> Box<PhotocraftApp> {
    let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
    app.run("file.new", args).unwrap();
    app.sync_views();
    app.ui.tool = Tool::Move;
    app.ui.tool_options.move_auto_select = false;
    app.ui.extras.snap = false;
    app
}

pub(super) fn set_locks(app: &mut PhotocraftApp, id: LayerId, f: impl Fn(&mut Locks)) {
    app.session
        .edit("lock", |doc, _| {
            f(&mut doc.layer_mut(id).unwrap().locks);
            Ok(())
        })
        .unwrap();
}

/// The messages of the alerts left open, which are then closed.
pub(super) fn alerts(app: &mut PhotocraftApp) -> Vec<String> {
    use craft::ui::dialog::StackDialog;
    let ctx = app.ctx().clone();
    let dialogs = &mut app.framework.dialogs;
    let ids: Vec<_> = dialogs.stack().ids().collect();
    let alert = |id| dialogs.get_by_id::<craft::ui::dialog::HostedAlert>(id)?.json_fields()?.get("message")?.as_str().map(String::from);
    let messages = ids.iter().copied().filter_map(alert).collect();
    for id in ids {
        dialogs.cancel_by_id(&ctx, id);
    }
    messages
}
