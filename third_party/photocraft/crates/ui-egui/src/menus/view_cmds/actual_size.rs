//! Physical-size viewing. Logical UI scaling is deliberately absent from the PPI calculation.

use craft::behavior::{canvas::ZoomScheme, kurbo::Size};
use serde_json::{Value, json};

use crate::PhotocraftApp;

pub(super) fn invoke(app: &mut PhotocraftApp, ctx: &egui::Context, params: &Value) -> Result<Value, String> {
    let physical_ppi = display_ppi(ctx);
    apply(app, physical_ppi, params)
}

pub(super) fn apply(app: &mut PhotocraftApp, physical_ppi: Option<f64>, params: &Value) -> Result<Value, String> {
    if !params.as_object().is_some_and(|object| object.is_empty()) {
        return Err("Actual Size takes an empty parameter object".into());
    }
    let index = app.session.active_index().ok_or("Actual Size needs an open document")?;
    let doc = &app.session.documents().get(index).ok_or("no document")?.doc;
    let document_ppi = f64::from(doc.resolution_dpi);
    if !document_ppi.is_finite() || document_ppi <= 0.0 {
        return Err("Actual Size needs a positive document resolution".into());
    }
    let physical_ppi = physical_ppi.filter(|ppi| ppi.is_finite() && *ppi >= 1.0).map(f64::floor);
    let fallback = physical_ppi.is_none();
    let preferred = app.session.prefs().units_and_rulers.screen_resolution;
    let screen_ppi = physical_ppi.unwrap_or(if preferred >= 1.0 { preferred.floor() } else { preferred });
    let zoom = screen_ppi / document_ppi;
    if !zoom.is_finite() || zoom <= 0.0 {
        return Err("Actual Size needs a positive screen resolution".into());
    }
    let size = Size::new(f64::from(doc.size.width), f64::from(doc.size.height));
    let zoom = ZoomScheme::PHOTOSHOP.clamp(zoom, size) as f32;
    app.sync_views();
    let animate = app.session.prefs().general.animated_zoom;
    let view = app.ui.views.get_mut(index).ok_or("no document view")?;
    view.request_zoom_animation(animate);
    view.clear_pending();
    view.zoom = zoom;
    let message = if fallback {
        tl!("Actual Size uses Screen Resolution because the display's physical size is unavailable").to_string()
    } else {
        tl!("Actual Size uses the display's physical resolution").to_string()
    };
    app.ui.status = message.clone();
    app.ui.status_error = false;
    crate::panels::actions::runner::journal_view(app, "view.actualSize", params.clone());
    Ok(json!({"zoom": zoom, "screenPpi": screen_ppi, "fallback": fallback, "status": message}))
}

/// Invalid or absent device metrics must use the explicit Screen Resolution fallback.
#[cfg(any(test, target_os = "windows", target_os = "macos", target_os = "linux"))]
pub(super) fn physical_ppi(pixels: f64, millimeters: f64) -> Option<f64> {
    if !pixels.is_finite() || !millimeters.is_finite() || pixels <= 0.0 || millimeters <= 0.0 {
        return None;
    }
    let ppi = pixels * 25.4 / millimeters;
    (ppi.is_finite() && (1.0..=10000.0).contains(&ppi)).then_some(ppi.floor())
}

#[cfg(target_os = "windows")]
fn display_ppi(ctx: &egui::Context) -> Option<f64> {
    use winsafe::{HDC, prelude::*};

    let rect = ctx.input(|input| input.viewport().outer_rect)?;
    let scale = f64::from(ctx.pixels_per_point());
    let window = [f64::from(rect.left()) * scale, f64::from(rect.top()) * scale, f64::from(rect.right()) * scale, f64::from(rect.bottom()) * scale];
    if !window.iter().all(|value| value.is_finite()) {
        return None;
    }
    let mut best = (0.0, None);
    HDC::NULL
        .EnumDisplayMonitors(None, |monitor, _, rect| {
            let width = (window[2].min(f64::from(rect.right)) - window[0].max(f64::from(rect.left))).max(0.0);
            let height = (window[3].min(f64::from(rect.bottom)) - window[1].max(f64::from(rect.top))).max(0.0);
            let area = width * height;
            if area > best.0 {
                let ppi = monitor
                    .GetMonitorInfo()
                    .ok()
                    .and_then(|info| windows_monitor_width(&info.szDevice()))
                    .and_then(|millimeters| physical_ppi(f64::from(rect.right) - f64::from(rect.left), millimeters));
                best = (area, ppi);
            }
            true
        })
        .ok()?;
    best.1
}

/// GDI's HORZSIZE can be synthesized from 96 DPI on WDDM. Read the monitor's EDID instead.
#[cfg(target_os = "windows")]
fn windows_monitor_width(device: &str) -> Option<f64> {
    use winsafe::{HKEY, RegistryValue, co};

    // Without a current orientation, a rotated desktop width cannot be paired with an EDID axis safely.
    let mut mode = winsafe::DEVMODE::default();
    if !winsafe::EnumDisplaySettingsEx(Some(device), winsafe::GmidxEnum::Enum(co::ENUM_SETTINGS::CURRENT), &mut mode, co::EDS::default()).ok()?
        || !mode.dmFields.has(co::DM::DISPLAYORIENTATION)
    {
        return None;
    }
    let mut result = None;
    for monitor in winsafe::EnumDisplayDevices(Some(device), Some(co::EDD::GET_DEVICE_INTERFACE_NAME)).take(64) {
        let monitor = monitor.ok()?;
        let path = monitor_registry_path(&monitor.DeviceID())?;
        let key = HKEY::LOCAL_MACHINE.RegOpenKeyEx(Some(&path), co::REG_OPTION::default(), co::KEY::READ).ok()?;
        let override_key = key.RegOpenKeyEx(Some("EDID_OVERRIDE"), co::REG_OPTION::default(), co::KEY::READ).ok();
        let value = match override_key.as_ref().map(|override_key| windows_edid_value(override_key, "0")) {
            Some(Ok(value)) => value,
            Some(Err(error)) if error != co::ERROR::FILE_NOT_FOUND => return None,
            _ => windows_edid_value(&key, "EDID").ok()?,
        };
        let RegistryValue::Binary(edid) = value else { return None };
        let width = oriented_width(edid_size(&edid)?, mode.dmDisplayOrientation().raw())?;
        // Mirrored outputs must agree on physical size before one scale can describe both.
        if result.is_some_and(|previous: f64| (previous - width).abs() > 0.5) {
            return None;
        }
        result = Some(width);
    }
    result
}

#[cfg(target_os = "windows")]
fn windows_edid_value(key: &winsafe::HKEY, value: &str) -> Result<winsafe::RegistryValue, winsafe::co::ERROR> {
    // Registry EDIDs are small. Bound the safe binding's allocation before asking for the value.
    let mut maximum = 0;
    key.RegQueryInfoKey(None, None, None, None, None, None, Some(&mut maximum), None, None)?;
    if maximum > 32768 {
        return Err(winsafe::co::ERROR::INVALID_DATA);
    }
    key.RegQueryValueEx(Some(value))
}

#[cfg(any(test, target_os = "windows"))]
pub(super) fn monitor_registry_path(interface: &str) -> Option<String> {
    let mut parts = interface.strip_prefix(r"\\?\")?.split('#');
    if !parts.next()?.eq_ignore_ascii_case("DISPLAY") {
        return None;
    }
    let model = parts.next()?;
    let instance = parts.next()?;
    let class = parts.next()?;
    if parts.next().is_some() || !class.eq_ignore_ascii_case("{e6f07b5f-ee97-4a90-b076-33f57bf4eaa7}") {
        return None;
    }
    let safe_component =
        |value: &str| !value.is_empty() && value.len() <= 256 && value.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'&' | b'_' | b'-'));
    if !safe_component(model) || !safe_component(instance) {
        return None;
    }
    Some(format!(r"SYSTEM\CurrentControlSet\Enum\DISPLAY\{model}\{instance}\Device Parameters"))
}

#[cfg(any(test, target_os = "windows"))]
pub(super) fn edid_size(edid: &[u8]) -> Option<[f64; 2]> {
    let base = edid.get(..128)?;
    if base.get(..8)? != [0, 255, 255, 255, 255, 255, 255, 0] || base.iter().fold(0u8, |sum, value| sum.wrapping_add(*value)) != 0 {
        return None;
    }
    // EDID detailed timing descriptors carry millimetres, with the high bits shared at byte 14.
    for timing in base.get(54..126)?.as_chunks::<18>().0.iter() {
        if timing.get(..2)? == [0, 0] {
            continue;
        }
        let width = u16::from(*timing.get(12)?) | (u16::from(*timing.get(14)? & 0xf0) << 4);
        let height = u16::from(*timing.get(13)?) | (u16::from(*timing.get(14)? & 0x0f) << 8);
        if width > 0 && height > 0 {
            return Some([f64::from(width), f64::from(height)]);
        }
    }
    let width = *base.get(21)?;
    let height = *base.get(22)?;
    (width > 0 && height > 0).then_some([f64::from(width) * 10.0, f64::from(height) * 10.0])
}

/// EDID describes the unrotated panel; desktop horizontal pixels follow the current display orientation.
#[cfg(any(test, target_os = "windows"))]
pub(super) fn oriented_width(size: [f64; 2], quarter_turns: u32) -> Option<f64> {
    if !size.iter().all(|value| value.is_finite() && *value > 0.0) {
        return None;
    }
    match quarter_turns {
        0 | 2 => Some(size[0]),
        1 | 3 => Some(size[1]),
        _ => None,
    }
}

/// Missing backing-mode metrics must fall back, rather than substitute a logical display width.
#[cfg(any(test, target_os = "macos"))]
pub(super) fn backing_mode_ppi(width: Option<u64>, millimeters: f64) -> Option<f64> {
    physical_ppi(width? as f64, millimeters)
}

#[cfg(target_os = "macos")]
fn display_ppi(ctx: &egui::Context) -> Option<f64> {
    use core_graphics::display::CGDisplay;

    let window = ctx.input(|input| input.viewport().outer_rect)?;
    let native = ctx.native_pixels_per_point().filter(|scale| scale.is_finite() && *scale > 0.0)?;
    let factor = f64::from(ctx.pixels_per_point() / native);
    let mut best = (0.0, None);
    for id in CGDisplay::active_displays().ok()? {
        let display = CGDisplay::new(id);
        let bounds = display.bounds();
        let width = (f64::from(window.right()) * factor).min(bounds.origin.x + bounds.size.width) - (f64::from(window.left()) * factor).max(bounds.origin.x);
        let height = (f64::from(window.bottom()) * factor).min(bounds.origin.y + bounds.size.height) - (f64::from(window.top()) * factor).max(bounds.origin.y);
        let area = width.max(0.0) * height.max(0.0);
        if area > best.0 {
            best = (area, backing_mode_ppi(display.display_mode().map(|mode| mode.pixel_width()), display.screen_size().width));
        }
    }
    best.1
}

#[cfg(target_os = "linux")]
fn display_ppi(ctx: &egui::Context) -> Option<f64> {
    use x11rb::{connection::Connection, protocol::randr::ConnectionExt};

    // Xwayland's virtual outputs do not describe the native Wayland display's physical size.
    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        return None;
    }
    let window = ctx.input(|input| input.viewport().outer_rect)?;
    let factor = f64::from(ctx.pixels_per_point());
    let (connection, screen) = x11rb::connect(None).ok()?;
    let root = connection.setup().roots.get(screen)?.root;
    let resources = connection.randr_get_screen_resources_current(root).ok()?.reply().ok()?;
    let mut best = (0.0, None);
    for output in resources.outputs {
        let output = connection.randr_get_output_info(output, resources.config_timestamp).ok()?.reply().ok()?;
        if output.crtc == 0 {
            continue;
        }
        let crtc = connection.randr_get_crtc_info(output.crtc, resources.config_timestamp).ok()?.reply().ok()?;
        let x = f64::from(crtc.x);
        let y = f64::from(crtc.y);
        let width = (f64::from(window.right()) * factor).min(x + f64::from(crtc.width)) - (f64::from(window.left()) * factor).max(x);
        let height = (f64::from(window.bottom()) * factor).min(y + f64::from(crtc.height)) - (f64::from(window.top()) * factor).max(y);
        let area = width.max(0.0) * height.max(0.0);
        if area > best.0 {
            let mode = resources.modes.iter().find(|mode| mode.id == crtc.mode)?;
            best = (area, physical_ppi(f64::from(mode.width), f64::from(output.mm_width)));
        }
    }
    best.1
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
fn display_ppi(_ctx: &egui::Context) -> Option<f64> {
    None
}
