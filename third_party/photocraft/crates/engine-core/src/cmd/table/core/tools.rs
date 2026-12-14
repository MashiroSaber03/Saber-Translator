use crate::RoleModel;
use crate::cmd::{CommandSpec, Value, always, cmyk_param, color_param};

/// Tool state: foreground and background colors.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "tools.setColors",
            "Set Colors",
            [],
            None,
            r##"{"foreground":"#rrggbb"|[r,g,b,a?]? (components 0..1; values outside are clamped to 0..1),"background":same?,"foregroundCmyk":[c,m,y,k]? (inks 0..1 the foreground was picked as: a CMYK document is filled with exactly these),"backgroundCmyk":same?,"foregroundHsb":[h,s,b]? (H 0..360, S and B 0..100 the foreground was picked as: the Color Picker reopens on them while the colour is unchanged, so black keeps its hue),"backgroundHsb":same?,"foregroundLab":[l,a,b]? (L 0..100, a and b -128..127 the foreground was picked as in a Lab document: the Color Picker reopens on them while the colour is unchanged),"backgroundLab":same?}"##,
            always,
            |s, p| {
                let cmyk = |key: &str| cmyk_param("tools.setColors", p, key);
                let (fg_cmyk, bg_cmyk) = (cmyk("foregroundCmyk")?, cmyk("backgroundCmyk")?);
                let (fg_hsb, bg_hsb) = (hsb_param(p, "foregroundHsb")?, hsb_param(p, "backgroundHsb")?);
                let (fg_lab, bg_lab) = (lab_param(p, "foregroundLab")?, lab_param(p, "backgroundLab")?);
                // A sent array's components are clamped to 0..1 (#19691). Only an array of three or
                // more is read as a colour (hex is always in range); anything else falls back to the
                // stored colour, which is kept exactly.
                let unit = |key: &str, current: [f32; 4]| {
                    let sent = p.get(key).and_then(Value::as_array).is_some_and(|a| a.len() >= 3);
                    let c = color_param("tools.setColors", p, key, current)?;
                    Ok::<_, crate::EngineError>(if sent { c.map(|v| v.clamp(0.0, 1.0)) } else { c })
                };
                let foreground = unit("foreground", s.tools.foreground)?;
                let background = unit("background", s.tools.background)?;
                s.tools.foreground = foreground;
                s.tools.background = background;
                if p.get("foreground").is_some_and(|v| !v.is_null()) || fg_cmyk.is_some() || fg_hsb.is_some() || fg_lab.is_some() {
                    s.tools.model_roles[0] = None;
                    if let Some(hsb) = fg_hsb {
                        s.tools.remember_role_model(0, RoleModel::Hsb, hsb);
                    } else if let Some(lab) = fg_lab {
                        s.tools.remember_role_model(0, RoleModel::Lab, lab);
                    }
                }
                // A colour picked as HSB or Lab replaces the inks it was picked as before.
                if p.get("foreground").is_some_and(|v| !v.is_null()) || fg_cmyk.is_some() || fg_hsb.is_some() || fg_lab.is_some() {
                    s.tools.clear_role_cmyk(0);
                    if let Some(inks) = fg_cmyk {
                        s.tools.remember_role_cmyk(0, inks);
                        s.tools.remember_cmyk([foreground[0], foreground[1], foreground[2]], inks);
                    }
                }
                if p.get("background").is_some_and(|v| !v.is_null()) || bg_cmyk.is_some() || bg_hsb.is_some() || bg_lab.is_some() {
                    s.tools.model_roles[1] = None;
                    if let Some(hsb) = bg_hsb {
                        s.tools.remember_role_model(1, RoleModel::Hsb, hsb);
                    } else if let Some(lab) = bg_lab {
                        s.tools.remember_role_model(1, RoleModel::Lab, lab);
                    }
                }
                if p.get("background").is_some_and(|v| !v.is_null()) || bg_cmyk.is_some() || bg_hsb.is_some() || bg_lab.is_some() {
                    s.tools.clear_role_cmyk(1);
                    if let Some(inks) = bg_cmyk {
                        s.tools.remember_role_cmyk(1, inks);
                        s.tools.remember_cmyk([background[0], background[1], background[2]], inks);
                    }
                }
                Ok(Value::Null)
            }
        ),
        cmd!("tools.swapColors", "Switch Foreground and Background Colors", [], Some("X"), "{}", always, |s, _| {
            std::mem::swap(&mut s.tools.foreground, &mut s.tools.background);
            s.tools.cmyk_roles[0].swap(0, 1);
            s.tools.model_roles.swap(0, 1);
            Ok(Value::Null)
        }),
        cmd!("tools.defaultColors", "Default Foreground and Background Colors", [], Some("D"), "{}", always, |s, _| {
            // Quick Mask resets its own pair, regardless of which channel or layer mask is targeted.
            let [foreground, background] =
                if !s.tools.quick_mask_on && s.tools.mask_swatches_active() { crate::ToolState::MASK_COLORS } else { crate::ToolState::PIXEL_COLORS };
            s.tools.foreground = foreground;
            s.tools.background = background;
            s.tools.clear_role_cmyk(0);
            s.tools.clear_role_cmyk(1);
            s.tools.model_roles = [None; 2];
            Ok(Value::Null)
        }),
    ]
}

/// `key` as HSB values `[h, s, b]` (H 0..360, S and B 0..100), clamped; `None` when absent.
fn hsb_param(p: &Value, key: &str) -> crate::Result<Option<[f32; 3]>> {
    values_param(p, key, [(0.0, 360.0), (0.0, 100.0), (0.0, 100.0)], "[h, s, b] numbers: H 0..360, S and B 0..100")
}

/// `key` as Lab values `[l, a, b]` (L 0..100, a and b -128..127), clamped; `None` when absent.
fn lab_param(p: &Value, key: &str) -> crate::Result<Option<[f32; 3]>> {
    values_param(p, key, [(0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0)], "[l, a, b] numbers: L 0..100, a and b -128..127")
}

/// `key` as three numbers, each clamped to its `ranges` entry; `None` when absent, an error naming `shape` otherwise.
fn values_param(p: &Value, key: &str, ranges: [(f32, f32); 3], shape: &str) -> crate::Result<Option<[f32; 3]>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    let values: Option<Vec<f32>> =
        v.as_array().filter(|a| a.len() == 3).and_then(|a| a.iter().map(|x| x.as_f64().filter(|x| x.is_finite()).map(|x| x as f32)).collect());
    match values.as_deref() {
        Some(&[x, y, z]) => Ok(Some(std::array::from_fn(|i| [x, y, z][i].clamp(ranges[i].0, ranges[i].1)))),
        _ => Err(crate::EngineError::BadParams { cmd: "tools.setColors".into(), msg: format!("`{key}` must be {shape}") }),
    }
}
