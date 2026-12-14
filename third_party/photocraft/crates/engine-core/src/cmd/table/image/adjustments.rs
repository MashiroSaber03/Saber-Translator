use crate::cmd::{CommandSpec, NEW_LAYER_PATH, Value, adjust_mode, destructive_adjust, doc_mode, has_doc, is_mask_target, new_adjustment};

/// The adjustment layers and the Image › Adjustments commands, generated from one table.
pub fn specs() -> Vec<CommandSpec> {
    let mut v = Vec::new();
    // Adjustment layers + destructive adjustments, generated from one list.
    // Levels/Curves channel keys follow the document: red/green/blue (RGB), gray (Grayscale),
    // cyan/magenta/yellow/black (CMYK), lightness/a/b (Lab); see `adjust_params`.
    const ADJ: &[(&str, &str, &str)] = &[
        ("brightnessContrast", "Brightness/Contrast…", r##"{"brightness":-150..150=0,"contrast":-50..100=0,"legacy":bool=false}"##),
        (
            "levels",
            "Levels…",
            r##"{"inBlack":0..253=0,"gamma":0.01..9.99=1,"inWhite":2..255=255,"outBlack":0..255=0,"outWhite":0..255=255,"red":json,"green":json,"blue":json,"eyedropper":json} (top level = composite; per channel {"inBlack","gamma","inWhite","outBlack","outWhite"} under red/green/blue, gray, cyan/magenta/yellow/black or lightness/a/b; eyedropper = the dialog's Set Black/Neutral Gray/White Point picker {"point":"black|gray|white","at":[x,y],"size":1..101=1} or {"point",…,"color":[r,g,b] 0..1}: black/white set each channel's input black/white to the sample, gray each channel's gamma so the sample turns neutral at its luma; colour composites: RGB and Grayscale (no gray); Image adjustments targeting a mask, alpha or Quick Mask sample that gray plane in any document mode, applied over the given levels)"##,
        ),
        (
            "curves",
            "Curves…",
            r##"{"points":json,"red":json,"green":json,"blue":json,"pencil":bool=false,"smooth":0..10=0,"eyedropper":json} (curves as [[in,out],…] in 0..255, 2..19 points: points = composite; red/green/blue, gray, cyan/magenta/yellow/black or lightness/a/b per channel; pencil = drawn curves (Draw to modify the curve): each curve is 256 output levels in 0..255 (point curves given are drawn in, and turning pencil off fits points to the drawing); smooth = Smooth passes over the drawn curves; eyedropper = the dialog's Set Black/Neutral Gray/White Point picker {"point":"black|gray|white","at":[x,y],"size":1..101=1} or {"point",…,"color":[r,g,b] 0..1}, colour composites: RGB and Grayscale (no gray); Image adjustments targeting a mask, alpha or Quick Mask sample that gray plane in any document mode, applied over the given curves)"##,
        ),
        ("exposure", "Exposure…", r##"{"exposure":-20..20=0,"offset":-0.5..0.5=0,"gamma":0.01..9.99=1}"##),
        (
            "vibrance",
            "Vibrance…",
            r##"{"vibrance":-100..100=0,"saturation":-100..100=0,"temperature":-100..100=0,"tint":-100..100=0,"useLegacy":bool=false} (useLegacy: the older Vibrance and Saturation method; adjustment layers only, Image > Adjustments always uses it)"##,
        ),
        (
            "hueSaturation",
            "Hue/Saturation…",
            r##"{"hue":-180..180=0,"saturation":-100..100=0,"lightness":-100..100=0,"colorize":bool=false,"reds":json,"yellows":json,"greens":json,"cyans":json,"blues":json,"magentas":json} (per range {"hue","saturation","lightness","range":[4 hue degrees]}; colorize: hue 0..360, saturation 0..100)"##,
        ),
        (
            "colorBalance",
            "Color Balance…",
            r##"{"shadows":json,"midtones":json,"highlights":json,"preserveLuminosity":bool=true} (each tone [cyan-red, magenta-green, yellow-blue] in -100..100)"##,
        ),
        (
            "blackWhite",
            "Black & White…",
            r##"{"reds":-200..300=40,"yellows":-200..300=60,"greens":-200..300=40,"cyans":-200..300=60,"blues":-200..300=20,"magentas":-200..300=80,"tint":bool=false,"tintColor":"#rrggbb"}"##,
        ),
        (
            "photoFilter",
            "Photo Filter…",
            r##"{"filter":"warming85|warmingLBA|warming81|cooling80|coolingLBB|cooling82|red|orange|yellow|green|cyan|blue|violet|magenta|sepia|deepRed|deepBlue|deepEmerald|deepYellow|underwater","color":"#rrggbb","density":0..100=25,"preserveLuminosity":bool=true}"##,
        ),
        (
            "channelMixer",
            "Channel Mixer…",
            r##"{"red":json,"green":json,"blue":json,"cyan":json,"magenta":json,"yellow":json,"black":json,"gray":json,"monochrome":bool=false} (per output channel [red %, green %, blue %, constant %] in -200..200; CMYK documents (or cyan/magenta/yellow/black keys): per ink output [cyan %, magenta %, yellow %, black %, constant %]; gray = the monochrome mix; monochrome is unsupported for CMYK outputs)"##,
        ),
        ("invert", "Invert", "{}"),
        ("posterize", "Posterize…", r##"{"levels":2..255=4}"##),
        ("threshold", "Threshold…", r##"{"level":1..255=128}"##),
        (
            "gradientMap",
            "Gradient Map…",
            r##"{"stops":json?,"source":{"stops":json,"midpoints":json?,"smoothness":0..1=0,"method":"classic|perceptual|linear|smooth"="classic"}?,"reverse":bool=false,"dither":bool=false} (1..64 stops [[location 0..1, "#rrggbb"], …]; one stop maps to a uniform color; unknown source methods use Classic; source:null keeps plain stops. Image > Adjustments uses the current foreground and background, Classic, Smoothness 100 when neither stops nor source is given.)"##,
        ),
        (
            "selectiveColor",
            "Selective Color…",
            r##"{"method":"relative|absolute"?="relative","relative":bool? (false = absolute; method wins when both are set),"colors":"reds|yellows|greens|cyans|blues|magentas|whites|neutrals|blacks"?="reds","cyan":-100..100?=0,"magenta":-100..100?=0,"yellow":-100..100?=0,"black":-100..100?=0,"reds":json?,"yellows":json?,"greens":json?,"cyans":json?,"blues":json?,"magentas":json?,"whites":json?,"neutrals":json?,"blacks":json?} (per-range [c,m,y,k] arrays)"##,
        ),
        (
            "colorLookup",
            "Color Lookup…",
            r##"{"lut":"none|warm|cool|tealOrange|bleachBypass|fadedFilm|dayForNight|monoContrast|crossProcess"="none","file":text,"dataOrder":"rgb|bgr"="rgb","tableOrder":"rgb|bgr"="bgr","interpolation":"trilinear|tetrahedral"="tetrahedral","dither":bool=true,"data":text,"dataEncoding":"text|base64"="text","fileName":text,"lutFormat":"auto|cube|3dl|look"="auto"} (file: LUT path; data: file text or encoded bytes; lutFormat overrides format detection, auto detects it; dataOrder/tableOrder: how a 3D .cube's lines and nodes are ordered, ignored for other files)"##,
        ),
    ];
    /// Composed layer options (`path`, `opacity`, `name`, `mode`, `clipToPrevious`) belong immediately
    /// after the adjustment's input object. Notes after that object (`(stops …)`) must not come first:
    /// the schema reader would treat the options as prose and reject `opacity` as unknown (#15255).
    fn with_new_layer_options(params: &'static str) -> &'static str {
        let composed = format!(
            r#" + {{{NEW_LAYER_PATH},"opacity":0..1=1,"name":str?=the adjustment's name + number,"mode":blend mode name="normal" (not Pass Through),"clipToPrevious":bool=false}}"#
        );
        Box::leak(insert_composed_params(params, &composed).into_boxed_str())
    }

    /// Place `composed` after the documented input objects and before any trailing notes.
    fn insert_composed_params(doc: &str, composed: &str) -> String {
        match crate::param_schema::Params::parse(doc) {
            Some(schema) if doc.ends_with(&schema.notes) => {
                format!("{}{}{}", &doc[..doc.len() - schema.notes.len()], composed, schema.notes)
            }
            _ => format!("{doc}{composed}"),
        }
    }

    for &(kind, label, params) in ADJ {
        let layer_id: &'static str = Box::leak(format!("layer.newAdjustmentLayer.{kind}").into_boxed_str());
        let image_id: &'static str = Box::leak(format!("image.adjustments.{kind}").into_boxed_str());
        v.push(CommandSpec {
            id: layer_id,
            label,
            menu: &["Layer", "New Adjustment Layer"],
            shortcut: None,
            params: with_new_layer_options(params),
            enabled: has_doc,
            run: |s, p| {
                let kind = p.get("__kind").and_then(Value::as_str).unwrap_or("invert").to_string();
                let filled;
                let p = if kind == "colorLookup" {
                    filled = lookup_defaults(p);
                    &filled
                } else {
                    p
                };
                let eyedropped = if matches!(kind.as_str(), "levels" | "curves") { crate::adjust_params::eyedropper_from_params(s, &kind, p)? } else { None };
                let adj = match eyedropped {
                    Some(adj) => adj,
                    None => crate::adjust_params::from_params(&kind, p, None, doc_mode(s))?,
                };
                let warnings = crate::adjust_params::warnings(&kind, p);
                let result = new_adjustment(s, adj, p, &format!("layer.newAdjustmentLayer.{kind}"))?;
                Ok(crate::adjust_params::with_warnings(result, warnings))
            },
            journal: true,
        });
        v.push(CommandSpec {
            id: image_id,
            label,
            menu: &["Image", "Adjustments"],
            shortcut: match kind {
                "levels" => Some("Cmd+L"),
                "curves" => Some("Cmd+M"),
                "hueSaturation" => Some("Cmd+U"),
                "colorBalance" => Some("Cmd+B"),
                "invert" => Some("Cmd+I"),
                "blackWhite" => Some("Cmd+Alt+Shift+B"),
                _ => None,
            },
            params,
            // Brightness/Contrast also refuses a hidden pixel layer (#14359); Channel Mixer refuses
            // some modes, a hidden or fill layer and a layer mask (#14406).
            enabled: match kind {
                "brightnessContrast" => crate::adjust_cmds::brightness_contrast_enabled,
                "channelMixer" => crate::adjust_cmds::channel_mixer_target_enabled,
                _ => crate::adjust_cmds::has_adjustable,
            },
            run: |s, p| {
                let kind = p.get("__kind").and_then(Value::as_str).unwrap_or("invert").to_string();
                if kind == "brightnessContrast" {
                    crate::adjust_cmds::brightness_contrast_empty_refusal(s, p)?;
                }
                if kind == "channelMixer" {
                    crate::adjust_cmds::channel_mixer_refusal(s, p)?;
                }
                let filled;
                let p = if kind == "colorLookup" {
                    filled = lookup_defaults(p);
                    &filled
                } else {
                    p
                };
                if matches!(kind.as_str(), "levels" | "curves") {
                    crate::channel_cmds::resolve_tone_target(s, false, p)?;
                }
                let eyedropped = if matches!(kind.as_str(), "levels" | "curves") { crate::adjust_params::destructive_eyedropper(s, &kind, p)? } else { None };
                // A smart filter re-runs its params, so it records what an eyedropper resolved
                // to, not the sample (#3127).
                let recorded = eyedropped.as_ref().map(|adj| {
                    let mut q = p.clone();
                    if let (Value::Object(q), Value::Object(resolved)) = (&mut q, crate::adjust_params::to_params(adj)) {
                        q.remove("eyedropper");
                        q.extend(resolved);
                    }
                    q
                });
                let adj = match eyedropped {
                    Some(adj) => adj,
                    None => {
                        // A gray plane target keeps the neutral tone space even over params
                        // carrying RGB, Lab or CMYK records (#5335).
                        let tone = if is_mask_target(p) || crate::channel_cmds::is_channel_target(p) {
                            if matches!(kind.as_str(), "levels" | "curves") { crate::adjust_params::gray_tone_params(p) } else { p.clone() }
                        } else {
                            p.clone()
                        };
                        crate::adjust_params::from_params(&kind, &tone, None, adjust_mode(s, p))?
                    }
                };
                let adj = if matches!(kind.as_str(), "levels" | "curves")
                    && let Some(colors) = crate::color_channels::target(s, p)?
                {
                    crate::color_channels::tone_adjustment(&kind, p, adj, doc_mode(s), colors)?
                } else {
                    adj
                };
                let adj = crate::adjust_params::image_adjustment(adj);
                let label = adj.label().to_string();
                let warnings = crate::adjust_params::warnings(&kind, p);
                // A smart object records the adjustment as a smart filter (Photoshop), which
                // re-runs from the source instead of baking into a copy of the pixels.
                if crate::adjust_cmds::adjust_as_smart_filter(s, &kind, &label, recorded.as_ref().unwrap_or(p))? {
                    return Ok(crate::adjust_params::with_warnings(Value::Null, warnings));
                }
                Ok(crate::adjust_params::with_warnings(destructive_adjust(s, &label, adj, p)?, warnings))
            },
            journal: true,
        });
    }
    v
}

/// `p` with Color Lookup's defaults: tetrahedral interpolation and dither on, as the reference application applies
/// Image › Adjustments › Color Lookup (#14419) and makes a new Color Lookup layer (#18364). A call that gives
/// `interpolation` (or the `tetrahedral` flag) or `dither` keeps its value; a null counts as not given, as in
/// `lookup_from_params`. The defaults go into the params rather than into `lookup_from_params`, so `layer.setAdjustment`
/// edits and Color Lookup layers read from PSD files keep the interpolation and dither they hold, and a smart filter
/// records the values it ran with.
fn lookup_defaults(p: &Value) -> Value {
    let mut p = p.clone();
    if let Value::Object(map) = &mut p {
        let given = |map: &serde_json::Map<String, Value>, key: &str| map.get(key).is_some_and(|v| !v.is_null());
        if !given(map, "interpolation") && !given(map, "tetrahedral") {
            map.insert("interpolation".into(), Value::from("tetrahedral"));
        }
        if !given(map, "dither") {
            map.insert("dither".into(), Value::Bool(true));
        }
    }
    p
}
