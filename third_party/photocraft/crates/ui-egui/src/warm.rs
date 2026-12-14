//! Start-up work the desktop app moves off the UI thread (#20818).

/// Starts the one-time work the first window needs on background threads, while the window and
/// its graphics device are created: the built-in brush tips a new session holds, the interface
/// fonts the runtime installs and the translation catalogs for `language` (the
/// `interface.language` preference). Each is built once, by whichever thread asks first, so
/// nothing the app shows changes; only the wait moves off the UI thread.
pub fn startup(language: &str) {
    spawn("warm-brushes", || drop(photocraft_paint::presets::builtin_shared()));
    spawn("warm-fonts", || {
        drop(craft::ui::fonts::deflated_default_definitions());
        drop(craft::ui::fonts::noto_emoji());
        drop(craft::ui::fonts::emoji_icon_font());
    });
    let language = language.to_owned();
    spawn("warm-i18n", move || crate::i18n::warm(&language));
}

/// A thread that couldn't start leaves its work to the UI thread, as before.
fn spawn(name: &str, work: impl FnOnce() + Send + 'static) {
    if let Err(e) = std::thread::Builder::new().name(name.into()).spawn(work) {
        log::warn!("start-up thread {name}: {e}");
    }
}
