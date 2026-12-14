//! A quit in a full-screen screen mode reopens Standard Screen Mode's window (#19901): eframe makes a window saved
//! full screen full screen again after creating it, so the full-screen flag must not stay in `ui.ron`.

use super::{WINDOW_KEY, WindowV37, sanitize, save_window};
use std::collections::HashMap;

/// A 0.37 window entry as eframe writes it, at 1440 × 900 points.
fn entry(fullscreen: bool, maximized: bool) -> String {
    format!(
        "(normal_geometry:(outer_position_pixels:Some((x:240.0,y:90.0)),scale_factor:1.0,inner_size_points:(x:1440.0,y:900.0)),fullscreen:{fullscreen},maximized:{maximized})"
    )
}

fn window(text: &str) -> WindowV37 {
    ron::from_str(text).expect("a 0.37 window entry")
}

/// eframe's storage, in memory.
#[derive(Default)]
struct Storage(HashMap<String, String>);

impl eframe::Storage for Storage {
    fn get_string(&self, key: &str) -> Option<String> {
        self.0.get(key).cloned()
    }
    fn set_string(&mut self, key: &str, value: String) {
        self.0.insert(key.into(), value);
    }
    fn remove_string(&mut self, key: &str) {
        self.0.remove(key);
    }
    fn flush(&mut self) {}
}

fn saved(fullscreen: bool, maximized: bool, standard_maximized: bool) -> WindowV37 {
    let mut storage = Storage::default();
    storage.0.insert(WINDOW_KEY.into(), entry(fullscreen, maximized));
    save_window(&mut storage, standard_maximized);
    window(&storage.0[WINDOW_KEY])
}

#[test]
fn a_quit_in_full_screen_saves_the_standard_window() {
    // Full screen from a normal window, saved with the maximized flag winit reports there.
    let normal = saved(true, true, false);
    assert!(!normal.fullscreen && !normal.maximized, "the window it had in Standard Screen Mode");
    assert_eq!(normal.normal_geometry, window(&entry(false, false)).normal_geometry, "its size and place are kept");
    // Full screen from a maximized window, which goes full screen restored.
    let maximized = saved(true, false, true);
    assert!(!maximized.fullscreen && maximized.maximized, "maximized again");
}

#[test]
fn a_quit_in_standard_screen_mode_keeps_the_saved_state() {
    // The tracked state is not read: a window maximized by its title bar since is saved as eframe found it.
    assert!(saved(false, true, false).maximized);
    assert!(!saved(false, false, true).maximized);
}

#[test]
fn a_file_saved_full_screen_by_an_earlier_version_opens_out_of_full_screen() {
    let dir = std::env::temp_dir().join(format!("photocraft-19901-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("ui.ron");
    let file = |window: String| ron::to_string(&HashMap::from([(WINDOW_KEY.to_string(), window), ("egui".into(), "()".into())])).expect("ron");
    std::fs::write(&path, file(entry(true, true))).expect("write");
    sanitize(Some(&path));
    let kv: HashMap<String, String> = ron::from_str(&std::fs::read_to_string(&path).expect("read")).expect("ron map");
    let restored = window(&kv[WINDOW_KEY]);
    assert!(!restored.fullscreen && restored.maximized, "out of full screen, maximized as saved");
    assert!(kv.contains_key("egui"), "the rest of the file is kept");
    let _ = std::fs::remove_dir_all(&dir);
}
