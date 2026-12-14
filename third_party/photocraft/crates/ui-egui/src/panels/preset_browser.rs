//! The preset panels (Gradients, Patterns, Styles, Shapes, Tool Presets), the shape, pattern and gradient pickers on the
//! framework's `PresetBrowser` and `PresetPicker`. Rows come from a panel's groups in the panel's folder order; the
//! browser's events run as the panel's engine commands, through one mapping for every preset panel (`events`).

use craft::behavior::{IconId, Selection};
use craft::color_ui::ui::gradient::GradientRamp;
use craft::keymap::CommandRef;
use craft::theme::Srgba;
use craft::ui::buttons::IconButton;
use craft::ui::choice::Checkbox;
use craft::ui::contract::{Bind, DropZone, Entry, MemoProps, PlainData, Props as _, Revision, Show as _, Tracked, Trigger};
use craft::ui::dialog::{PromptAnswer, PromptChoice, StandardPrompt};
use craft::ui::list::ThumbAspect;
use craft::ui::menu::{Menu, PanelRow};
use craft::ui::patterns::presets::{
    CellShape, DefaultOpen, PresetBrowser, PresetCommands, PresetEvent, PresetExport, PresetFileRequest, PresetFiles, PresetFns, PresetFooterEvent,
    PresetFooterOptions, PresetMenuAction, PresetPanelMenu, PresetPicker, PresetReorder, PresetRow, PresetSource, PresetState, PresetView, ThumbFn, ThumbInfo,
};
use craft::ui::primitives::textures::TextureCache;
use craft::ui::primitives::{ContentPainterCx, FacePaint, IconSpec};
use craft::ui::runtime::access::PopupKind;
use craft::ui::runtime::commands::{CommandSet as _, CommandState};
use craft::ui::runtime::env::Env;
use craft::ui::tile_grid::TileZoom;
use egui::{Color32, ColorImage, Pos2, Rect, TextureId, pos2};
use photocraft_engine::pattern_cmds::PatternLibrary;
use photocraft_engine::presets::PresetsExt;
use photocraft_engine::presets::shapes::ShapePreset;
use photocraft_engine::presets::styles::StylePreset;
use photocraft_engine::presets::tools::ToolPreset;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::sync::Arc;

use super::preset_panels::{PresetUi, current_tool_only, remember_current_tool_only, run, tool_presets};
use crate::PhotocraftApp;
use crate::state::Tool;

/// A row of a preset browser: a folder by name, or a preset by its key in the panel (a pattern id, a style name).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, MemoProps)]
pub enum PresetKey {
    Group(String),
    Item(String),
}

/// What tells one preset panel from another: its key in `PresetUi`, its engine command prefix and its New button.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PresetPanel {
    /// The panel's key in `PresetUi` (`selected`, `group_order`, `browsers`).
    pub(crate) id: &'static str,
    /// The panel's name, in English.
    label: &'static str,
    /// The engine prefix of `{prefix}.edit` and `{prefix}.new`.
    pub(crate) prefix: &'static str,
    /// The params of `{prefix}.new`.
    new_params: fn() -> Value,
    /// A new preset opens its rename (patterns are named by their source and do not).
    rename_new: bool,
}

pub(crate) const PATTERNS: PresetPanel =
    PresetPanel { id: "patterns", label: "Patterns", prefix: "pattern.presets", new_params: || json!({}), rename_new: false };
pub(crate) const STYLES: PresetPanel =
    PresetPanel { id: "styles", label: "Styles", prefix: "style.presets", new_params: || json!({"name": "Style"}), rename_new: true };
pub(crate) const GRADIENTS: PresetPanel =
    PresetPanel { id: "gradients", label: "Gradients", prefix: "gradient.presets", new_params: || json!({"name": "Custom"}), rename_new: true };
pub(crate) const SHAPES: PresetPanel =
    PresetPanel { id: "shapes", label: "Shapes", prefix: "shape.presets", new_params: || json!({"name": "Shape"}), rename_new: true };
// A new tool preset stores the current tool's options, so its params come from the app (`panel_act`), not from here.
pub(crate) const TOOL_PRESETS: PresetPanel =
    PresetPanel { id: "toolPresets", label: "Tool Presets", prefix: "tool.presets", new_params: || json!({}), rename_new: true };

/// A folder of a panel: its name and its presets as (key, name).
#[derive(MemoProps)]
pub(crate) struct Folder {
    pub(crate) name: String,
    pub(crate) items: Vec<(String, String)>,
}

/// What a panel's presets are built from: its folders, their display order (library indices) and what its
/// thumbnails paint from.
#[derive(MemoProps)]
struct PanelInputs<T> {
    folders: Vec<Folder>,
    order: Vec<usize>,
    thumbs: T,
}

impl<T: MemoProps> PanelInputs<T> {
    /// `panel`'s `folders` in the panel's folder order, with `thumbs`.
    fn new(presets: &PresetUi, panel: PresetPanel, folders: Vec<Folder>, thumbs: T) -> Self {
        let order = presets.display_order(panel.id, &names_of(&folders));
        PanelInputs { folders, order, thumbs }
    }
}

/// The browser's rows: the folders in their order, each followed by its presets.
fn panel_rows<T>(inputs: &PanelInputs<T>, _: &Env) -> Vec<PresetRow<PresetKey>> {
    let mut rows = Vec::new();
    for folder in inputs.order.iter().filter_map(|&at| inputs.folders.get(at)) {
        rows.push(PresetRow::group(PresetKey::Group(folder.name.clone()), display_name(&folder.name), 0));
        rows.extend(folder.items.iter().map(|(key, name)| PresetRow::item(PresetKey::Item(key.clone()), name.clone(), 1)));
    }
    rows
}

/// The source of a panel's presets over `inputs`, its thumbnails painted by `thumb`.
fn panel_source<T: MemoProps + Send + 'static>(inputs: PanelInputs<T>, thumb: ThumbFn<PanelInputs<T>, PresetKey>) -> PresetSource<'static, PresetKey> {
    PresetSource::new(inputs, PresetFns::new(panel_rows).thumb(thumb))
}

/// What a swatch's picture is drawn from.
#[derive(Clone)]
enum Art {
    Pattern(Arc<photocraft_doc::Pattern>),
    Shape(Arc<ShapePreset>),
}

/// A swatch picture's key in the framework's texture store: its kind, the preset's id or name, and the pattern's pixel
/// generation or the shape's path size.
type PictureKey = (&'static str, String, u64);

/// A thumbnail in the framework's texture store: the preset's key and name, the picture's key in the store and what
/// the picture is drawn from. The texture is asked for when the swatch paints, so only the swatches a browser shows
/// load a picture, and one the store dropped (it holds `TextureCache::CAPACITY` textures) loads again.
#[derive(Clone, MemoProps)]
pub(crate) struct Swatch {
    key: String,
    name: String,
    #[memo_props(hash = "a texture store key: a kind, the preset's id or name and a number for what its picture shows")]
    picture: PictureKey,
    #[memo_props(covered_by = "picture", reason = "the picture is drawn from this art, and `picture` names what the drawing shows")]
    art: Art,
}

impl Swatch {
    /// The swatch's texture in `ctx`'s store, drawn on a miss.
    fn texture(&self, ctx: &egui::Context) -> TextureId {
        match &self.art {
            Art::Pattern(pattern) => TextureCache::texture(ctx, self.picture.clone(), || pattern_image(pattern)),
            Art::Shape(shape) => TextureCache::texture(ctx, self.picture.clone(), || shape_image(shape)),
        }
    }

    /// Paints the swatch's picture into `rect`.
    fn paint(&self, cx: &ContentPainterCx, rect: Rect) {
        paint_texture(cx, rect, self.texture(cx.painter.ctx()));
    }

    /// The swatch's picture as a face keyed by its texture key, inset by `inset` points on every side.
    fn face(&self, inset: f32) -> FacePaint {
        let mut key = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(&self.picture, &mut key);
        let swatch = self.clone();
        FacePaint::new(std::hash::Hasher::finish(&key), move |cx, rect| swatch.paint(cx, rect.shrink(inset)))
    }
}

/// The patterns and styles the preset views draw from, held while the library and the presets are unchanged, so a
/// view's inputs keep their memo keys between passes instead of being copied and keyed anew in each.
#[derive(Default)]
pub(crate) struct PresetArt {
    /// The library's patterns, with the [`patterns_stamp`] they were taken at.
    patterns: Option<(u64, HeldPatterns)>,
    /// The style library, with the presets' revision and the [`patterns_stamp`] it was taken at.
    styles: Option<(StylesStamp, Arc<Tracked<StyleLibrary>>)>,
}

/// The library's patterns as the preset views share them.
type HeldPatterns = Arc<[Arc<photocraft_doc::Pattern>]>;

/// What a held style library was taken at: the presets' revision and the [`patterns_stamp`].
type StylesStamp = (Revision, u64);

/// A number for the library's patterns and their pixels: equal stamps mean the same patterns with the same pixels
/// (`Surface::generation` names a pixel state, and is shared by clones). It also moves with the scratch read-error
/// generation: a pattern tile that fails to read draws zeros and its pixels again once it reads, under the same
/// generation (`crate::scratch_reads`), and the style thumbnails drawn over the patterns follow it through this.
fn patterns_stamp(library: &PatternLibrary) -> u64 {
    let mut hasher = DefaultHasher::new();
    crate::scratch_reads::generation().hash(&mut hasher);
    for pattern in &library.items {
        (&pattern.id, &pattern.name, pattern.surface.generation()).hash(&mut hasher);
    }
    hasher.finish()
}

/// The library's patterns as the preset views draw them: the held ones while the library is unchanged.
fn held_patterns(app: &mut PhotocraftApp) -> HeldPatterns {
    let stamp = patterns_stamp(&app.session.patterns);
    if let Some((held, patterns)) = &app.preset_art.patterns
        && *held == stamp
    {
        return Arc::clone(patterns);
    }
    let patterns: HeldPatterns = app.session.patterns.items.iter().cloned().map(Arc::new).collect();
    app.preset_art.patterns = Some((stamp, Arc::clone(&patterns)));
    patterns
}

/// The swatch of `key` among `swatches`.
fn swatch_of<'a>(swatches: &'a [Swatch], key: &str) -> Option<&'a Swatch> {
    swatches.iter().find(|swatch| swatch.key == key)
}

/// The thumbnail sizes of every preset panel, as factors of the grid's large thumbnail (48 pt): 20 to 96 pt in 6 pt
/// steps, 40 pt by default.
const THUMB_RANGE: TileZoom = TileZoom::bounded(20.0 / 48.0, 2.0, 6.0 / 48.0, 40.0 / 48.0);

/// Where preset drops are accepted: the active canvas's content rect, rulers excluded; nothing with no document.
pub(crate) fn canvas_drop_rect(app: &PhotocraftApp) -> Rect {
    crate::canvas::document_display::active_view(app).map_or(Rect::NOTHING, |view| view.rect)
}

/// Where preset drops land: the canvas proper, rulers excluded, on the canvas's layer.
fn canvas_zone(app: &PhotocraftApp) -> DropZone {
    DropZone::new(app.last_canvas_layer, canvas_drop_rect(app))
}

/// The browser footer's own controls.
type Footer<'a> = Box<dyn Fn(&mut egui::Ui) + 'a>;

/// How one panel's browser differs from the common one.
#[derive(Default)]
struct Look<'a> {
    /// The most height the presets take before they scroll; else the available height.
    room_height: Option<f32>,
    /// The shape of a grid tile.
    cell: Option<CellShape>,
    /// The browser shows a list only.
    list: bool,
    /// The notice of a browser with no presets.
    empty: Option<&'a str>,
    /// The footer's own controls.
    leading: Option<Footer<'a>>,
    /// The panel has no folders: no New Group button and no reordering.
    flat: bool,
}

/// Shows `panel`'s browser over the presets of `source`, and returns its events with the keys of the rows it showed,
/// in order. `presets` is the panel state, `zone` the canvas.
fn show(
    presets: &mut PresetUi,
    zone: DropZone,
    ui: &mut egui::Ui,
    panel: PresetPanel,
    source: &PresetSource<'_, PresetKey>,
    look: Look<'_>,
) -> (Vec<PresetEvent<PresetKey>>, Vec<PresetKey>) {
    let selected = presets.selected.get(panel.id).cloned().map(PresetKey::Item);
    let mut state = presets.browsers.get(panel.id).cloned().unwrap_or_else(|| {
        let mut state = PresetState::new();
        state.zoom = THUMB_RANGE.default_value();
        state
    });
    let mut footer = PresetFooterOptions::new().new_group(!look.flat).can_delete(selected.is_some());
    if let Some(leading) = look.leading {
        footer = footer.leading(leading);
    }
    let mut browser = PresetBrowser::new(tl!(panel.label), Bind::bound(&mut state), source);
    if let Some(key) = selected.clone() {
        browser = browser.selection(Bind::given(Selection::single(key)));
    }
    if let Some(height) = look.room_height {
        browser = browser.room_height(height);
    }
    if let Some(cell) = look.cell {
        browser = browser.cell_shape(cell);
    }
    if look.list {
        browser = browser.view_lock(PresetView::List);
    }
    if let Some(text) = look.empty {
        browser = browser.empty(text.to_owned());
    }
    if !look.flat {
        browser = browser.reorder(PresetReorder::items_and_groups());
    }
    let out = browser.browser_id(browser_id(panel)).default_open(DefaultOpen::First).thumb_range(THUMB_RANGE).drop_zone(zone).footer(footer).show(ui);
    presets.browsers.insert(panel.id.to_string(), state);
    let keys = if out.events.is_empty() { Vec::new() } else { source.rows(ui.ctx(), &Env::of(ui)).iter().map(|row| row.key.clone()).collect() };
    (out.events, keys)
}

pub(crate) fn browser_id(panel: PresetPanel) -> egui::Id {
    egui::Id::unique(("preset-browser", panel.id))
}

/// Paints `image` (cached under `key` in the framework's texture store) into `rect`.
fn picture(cx: &ContentPainterCx, rect: Rect, key: impl std::hash::Hash + 'static, image: impl FnOnce() -> ColorImage) {
    let texture = TextureCache::texture(cx.painter.ctx(), key, image);
    cx.picture(texture, rect, Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)), 0.0);
}

fn c32(c: [f32; 4]) -> Color32 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgba_unmultiplied(q(c[0]), q(c[1]), q(c[2]), q(c[3]))
}

/// A 64×64 swatch of `pattern`. Only the pixels the swatch shows are read: a pattern file can declare a padded source
/// of any size, and reading it whole to pick 4096 of its pixels is gigabytes of floats. Tiles smaller than the swatch
/// repeat; larger ones are shown shrunk.
fn pattern_image(pattern: &photocraft_doc::Pattern) -> ColorImage {
    const S: u32 = 64;
    let (w, h) = (pattern.width.max(1), pattern.height.max(1));
    let format = pattern.surface.format();
    let step = (w.max(h) as f32 / S as f32).max(1.0);
    let mut image = ColorImage::new([S as usize, S as usize], vec![Color32::TRANSPARENT; (S * S) as usize]);
    for y in 0..S {
        for x in 0..S {
            let sx = ((x as f32 * step) as u32) % w;
            let sy = ((y as f32 * step) as u32) % h;
            let px = pattern.surface.read_region(photocraft_geom::Rect::from_xywh(sx as i32, sy as i32, 1, 1));
            image.pixels[(y * S + x) as usize] = c32(photocraft_raster::to_rgba(&format, &px));
        }
    }
    image
}

/// The texture store key of `pattern`'s swatch: its id and its pixels, so a pattern replaced under the same id draws
/// anew, and a swatch drawn while a tile failed to read draws again once it reads (`crate::scratch_reads`).
fn pattern_key(pattern: &photocraft_doc::Pattern) -> PictureKey {
    ("pattern", pattern.id.clone(), crate::scratch_reads::with(pattern.surface.generation()))
}

/// A texture of `pattern`'s swatch that its holder owns: it stays while the handle lives, where a cached texture
/// lasts only while something asks for it every frame.
pub(crate) fn pattern_texture_handle(ctx: &egui::Context, pattern: &photocraft_doc::Pattern) -> egui::TextureHandle {
    ctx.load_texture(format!("photocraft/pattern-swatch/{}", pattern.id), pattern_image(pattern), egui::TextureOptions::LINEAR)
}

/// The swatch of `pattern`, keyed by its id and named by its display name.
fn pattern_swatch(pattern: &Arc<photocraft_doc::Pattern>) -> Swatch {
    Swatch { key: pattern.id.clone(), name: pattern.display_name().to_string(), picture: pattern_key(pattern), art: Art::Pattern(Arc::clone(pattern)) }
}

/// Paints the whole of `texture` into `rect`.
fn paint_texture(cx: &ContentPainterCx, rect: Rect, texture: TextureId) {
    cx.picture(texture, rect, Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)), 0.0);
}

/// A pattern panel thumbnail: the preset's swatch.
fn swatch_thumb(inputs: &PanelInputs<Vec<Swatch>>, cx: &ContentPainterCx, rect: Rect, info: ThumbInfo<'_, PresetKey>) {
    if let PresetKey::Item(key) = info.key
        && let Some(swatch) = swatch_of(&inputs.thumbs, key)
    {
        swatch.paint(cx, rect);
    }
}

// ------------------------------------------------------------------ Gradients

/// A horizontal gradient chip for the preset popup and list rows.
fn paint_gradient_strip(cx: &ContentPainterCx, rect: Rect, stops: &[(f32, [f32; 4])]) {
    let colors: Vec<(f32, Srgba)> = stops.iter().map(|&(at, c)| (at, Srgba::new(c[0], c[1], c[2], c[3]))).collect();
    let (radius, edge) = GradientRamp::chip_look(&cx.style_cx());
    GradientRamp::paint_chip(cx, rect, radius, &colors, edge);
}

/// Reorients the existing ramp's premultiplied vertex colours along the square's main diagonal.
fn diagonal_gradient_mesh(rect: Rect, colors: &[(f32, Srgba)]) -> Option<egui::Mesh> {
    use craft::behavior::Axis;
    use craft::ui::primitives::ramp;
    use craft::ui::style::DataColor;

    if !rect.is_finite() || !(rect.width() > 0.0 && rect.height() > 0.0) {
        return None;
    }
    let stops: Vec<_> = colors.iter().map(|&(at, color)| (at, DataColor::new(Color32::from(color)))).collect();
    let strip = ramp(Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)), egui::CornerRadius::ZERO, &stops, Axis::X).into_iter().find_map(|shape| match shape {
        egui::Shape::Mesh(mesh) => Some(mesh),
        _ => None,
    })?;
    // The ramp's vertices are pairs; leave an incomplete final pair out of the contour marks.
    let (pairs, _) = strip.vertices.as_chunks::<2>();
    let mut marks: Vec<_> = pairs.iter().map(|[first, _]| (first.pos.x, first.color)).collect();
    let original = marks.clone();
    // Include the contour's turn at 1/2, and enough edge samples for mesh_in's rounded corners.
    // Interpolate premultiplied sRGB vertex values just as the shared ramp does.
    for sample in 1..64 {
        let at = sample as f32 / 64.0;
        let between = original.windows(2).find_map(|pair| {
            let [a, b] = pair else { return None };
            (a.0 < at && b.0 > at).then_some((*a, *b))
        });
        if let Some((a, b)) = between {
            let color = a.1.lerp_to_gamma(b.1, (at - a.0) / (b.0 - a.0));
            marks.push((at, color));
        }
    }
    marks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut mesh = egui::Mesh::default();
    for (at, color) in marks {
        let (a, b) = if at <= 0.5 { (pos2(2.0 * at, 0.0), pos2(0.0, 2.0 * at)) } else { (pos2(1.0, 2.0 * at - 1.0), pos2(2.0 * at - 1.0, 1.0)) };
        let base = u32::try_from(mesh.vertices.len()).ok()?;
        let second = base.checked_add(1)?;
        let point = |p: Pos2| pos2(rect.left() + p.x * rect.width(), rect.top() + p.y * rect.height());
        mesh.colored_vertex(point(a), color);
        mesh.colored_vertex(point(b), color);
        if base >= 2 {
            mesh.add_triangle(base - 2, base - 1, base);
            mesh.add_triangle(base - 1, second, base);
        }
    }
    Some(mesh)
}

/// A square panel thumbnail over the theme checkerboard, with the shared chip's corners and edge.
fn paint_gradient(cx: &ContentPainterCx, rect: Rect, stops: &[(f32, [f32; 4])]) {
    use craft::ui::primitives::{Checker, PaintShape, StrokeWidth};

    let colors: Vec<_> = stops.iter().map(|&(at, c)| (at, Srgba::new(c[0], c[1], c[2], c[3]))).collect();
    let (radius, edge) = GradientRamp::chip_look(&cx.style_cx());
    if let Some(mesh) = diagonal_gradient_mesh(rect, &colors) {
        if colors.iter().any(|(_, color)| color.a < 1.0) {
            cx.checker_with(&Checker::new(), rect, radius);
        }
        cx.mesh_in(rect, radius, mesh);
    }
    cx.with_draw(|draw| draw.stroke(&PaintShape::Rect(rect, radius), StrokeWidth::Thin, edge));
}

/// Window › Gradients: a click selects the gradient for the Gradient tool, a double click opens its inline rename,
/// and a drop on the canvas applies it.
pub fn gradients_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    // PLAN: the current-gradient strip above the browser needs a painter component; the browser's selected row shows it.
    let (names, inputs) = gradient_inputs(app);
    let grid = app.ui.presets_ui.browsers.get(GRADIENTS.id).is_none_or(|state| state.view == PresetView::Grid);
    let source = if grid { panel_source(inputs, gradient_diagonal_thumb) } else { panel_source(inputs, gradient_thumb) };
    let zone = canvas_zone(app);
    let look = Look { cell: Some(if grid { CellShape::Square } else { CellShape::ratio(32, 18) }), ..Look::default() };
    let (events, keys) = show(&mut app.ui.presets_ui, zone, ui, GRADIENTS, &source, look);
    apply(app, ui.ctx(), GRADIENTS, &names, &keys, events);
}

/// The Gradients panel's presets, which the gradient picker shows too: the folder names, and the folders in the panel's
/// order with their stops resolved against the current colours.
fn gradient_inputs(app: &PhotocraftApp) -> (Vec<String>, PanelInputs<Vec<ResolvedGradient>>) {
    let (fg, bg) = (app.session.tools.foreground, app.session.tools.background);
    let groups = &app.session.presets().gradients;
    let folders: Vec<Folder> = groups
        .iter()
        .map(|group| Folder { name: group.name.clone(), items: group.items.iter().map(|preset| (preset.name.clone(), preset.name.clone())).collect() })
        .collect();
    let names = names_of(&folders);
    let stops: Vec<ResolvedGradient> = groups.iter().flat_map(|group| &group.items).map(|preset| (preset.name.clone(), preset.resolve(fg, bg))).collect();
    (names, PanelInputs::new(&app.ui.presets_ui, GRADIENTS, folders, stops))
}

/// A gradient preset's name and its stops (offset, RGBA), resolved against the current colours.
type ResolvedGradient = (String, Vec<(f32, [f32; 4])>);

/// A gradient panel thumbnail: the preset's stops, resolved against the current colours.
fn gradient_thumb(inputs: &PanelInputs<Vec<ResolvedGradient>>, cx: &ContentPainterCx, rect: Rect, info: ThumbInfo<'_, PresetKey>) {
    if let PresetKey::Item(name) = info.key
        && let Some((_, stops)) = inputs.thumbs.iter().find(|(preset, _)| preset == name)
    {
        paint_gradient_strip(cx, rect, stops);
    }
}

fn gradient_diagonal_thumb(inputs: &PanelInputs<Vec<ResolvedGradient>>, cx: &ContentPainterCx, rect: Rect, info: ThumbInfo<'_, PresetKey>) {
    if let PresetKey::Item(name) = info.key
        && let Some((_, stops)) = inputs.thumbs.iter().find(|(preset, _)| preset == name)
    {
        paint_gradient(cx, rect, stops);
    }
}

// ------------------------------------------------------------------ Patterns

/// Window › Patterns: the library's patterns in the panel's folders. A click selects, a double click or a drop on
/// the canvas fills with the pattern.
pub fn patterns_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    // Until the preset store has loaded the saved patterns, their folder entries would look deleted: don't prune
    // them yet.
    if app.services.preset_store.is_none() {
        photocraft_engine::presets::patterns::sync(&mut app.session);
    }
    let library = held_patterns(app);
    let folders: Vec<Folder> = app
        .session
        .presets()
        .pattern_groups
        .iter()
        .map(|group| Folder {
            name: group.name.clone(),
            items: group
                .items
                .iter()
                .filter_map(|id| library.iter().find(|pattern| &pattern.id == id))
                .map(|pattern| (pattern.id.clone(), pattern.display_name().to_string()))
                .collect(),
        })
        .collect();
    let names = names_of(&folders);
    let swatches: Vec<Swatch> =
        folders.iter().flat_map(|folder| &folder.items).filter_map(|(id, _)| library.iter().find(|pattern| &pattern.id == id)).map(pattern_swatch).collect();
    let source = panel_source(PanelInputs::new(&app.ui.presets_ui, PATTERNS, folders, swatches), swatch_thumb);
    let zone = canvas_zone(app);
    let (events, keys) = show(&mut app.ui.presets_ui, zone, ui, PATTERNS, &source, Look::default());
    apply(app, ui.ctx(), PATTERNS, &names, &keys, events);
}

// ------------------------------------------------------------------ Styles

/// The most height the Styles presets take before they scroll.
const STYLES_HEIGHT: f32 = 300.0;

/// The 64×64 thumbnail of `preset`, drawn over `session`'s patterns.
pub(crate) fn style_image(session: &photocraft_engine::Session, preset: &photocraft_engine::presets::styles::StylePreset) -> ColorImage {
    const S: u32 = 64;
    let px = photocraft_engine::presets::styles::thumbnail(session, preset, S);
    ColorImage::from_rgba_unmultiplied([S as usize, S as usize], &px)
}

/// What the style thumbnails draw from: every style with its picture's key, and the patterns their effects use, as the
/// app holds them when the thumbnails' presets are built.
#[derive(PlainData)]
pub(crate) struct StyleLibrary {
    /// Each style and the number its picture is keyed by in the texture store ([`style_stamp`]).
    #[plain_data(assume = "engine presets: owned values with no interior mutability")]
    styles: Vec<(u64, StylePreset)>,
    #[plain_data(assume = "the engine's pattern library: owned patterns with no interior mutability")]
    patterns: PatternLibrary,
}

/// The texture store key of `style`'s picture: everything the style holds and the pixels of the patterns its effects
/// may draw (`patterns`, a [`patterns_stamp`]), so a style or pattern edit under the same name draws anew.
fn style_stamp(style: &StylePreset, patterns: u64) -> u64 {
    let mut hasher = DefaultHasher::new();
    format!("{style:?}").hash(&mut hasher);
    patterns.hash(&mut hasher);
    hasher.finish()
}

impl StyleLibrary {
    /// The app's styles and patterns now: the held library while the presets and the patterns are unchanged, so the
    /// views keyed by it settle.
    pub(crate) fn held(app: &mut PhotocraftApp) -> Arc<Tracked<Self>> {
        let patterns = patterns_stamp(&app.session.patterns);
        let stamp = (app.session.presets().revision(), patterns);
        if let Some((held, library)) = &app.preset_art.styles
            && *held == stamp
        {
            return Arc::clone(library);
        }
        let styles = app
            .session
            .presets()
            .style_groups()
            .flat_map(|(bundled, group)| {
                group.items.iter().map(move |style| {
                    let mut item = style.clone();
                    item.name = style_key(bundled, &style.name);
                    (style_stamp(style, patterns), item)
                })
            })
            .collect();
        let library = Arc::new(Tracked::new(StyleLibrary { styles, patterns: app.session.patterns.clone() }));
        app.preset_art.styles = Some((stamp, Arc::clone(&library)));
        library
    }

    /// Paints the thumbnail of the style `name`. A picture is rendered on a texture miss only, under one key for
    /// every place that shows the style, so they share the textures.
    pub(crate) fn paint(&self, cx: &ContentPainterCx, rect: Rect, name: &str) {
        let Some((stamp, style)) = self.styles.iter().find(|(_, style)| style.name == name) else { return };
        picture(cx, rect, ("style", *stamp), || {
            let mut scratch = photocraft_engine::Session::new();
            scratch.patterns = self.patterns.clone();
            style_image(&scratch, style)
        });
    }
}

/// A Styles panel thumbnail.
fn style_thumb(inputs: &PanelInputs<Arc<Tracked<StyleLibrary>>>, cx: &ContentPainterCx, rect: Rect, info: ThumbInfo<'_, PresetKey>) {
    if let PresetKey::Item(name) = info.key {
        inputs.thumbs.paint(cx, rect, name);
    }
}

/// Window › Styles: a click applies the style to the selected layers (Shift adds its effects), a drop on the canvas
/// applies it to the active layer.
pub fn styles_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let folders = style_folders(app);
    let names = names_of(&folders);
    let library = StyleLibrary::held(app);
    let source = panel_source(PanelInputs::new(&app.ui.presets_ui, STYLES, folders, library), style_thumb);
    let zone = canvas_zone(app);
    let look = Look { room_height: Some(STYLES_HEIGHT), ..Look::default() };
    let (events, keys) = show(&mut app.ui.presets_ui, zone, ui, STYLES, &source, look);
    apply(app, ui.ctx(), STYLES, &names, &keys, events);
}

// The two pickers share item keys. A user preset may have the same label as a bundled one.
const BUNDLED: char = '\0';

fn style_key(bundled: bool, name: &str) -> String {
    if bundled { format!("{BUNDLED}{name}") } else { name.to_owned() }
}

pub(crate) fn display_name(key: &str) -> &str {
    key.strip_prefix(BUNDLED).unwrap_or(key)
}

pub(crate) fn style_request(key: &str) -> Value {
    if let Some(name) = key.strip_prefix(BUNDLED) { json!({"preset":name, "bundled":true}) } else { json!({"preset":key}) }
}

pub(crate) fn style_folders(app: &PhotocraftApp) -> Vec<Folder> {
    app.session
        .presets()
        .style_groups()
        .map(|(bundled, group)| Folder {
            name: style_key(bundled, &group.name),
            items: group.items.iter().map(|style| (style_key(bundled, &style.name), style.name.clone())).collect(),
        })
        .collect()
}

/// The pick purpose of the style library files, which keeps their last folder.
const STYLE_FILES: &str = "styles";

/// The Styles files: Load… reads a style library (`.asl`); Save… writes `export`, offered while there are styles.
fn style_files(any: bool, export: Option<PresetExport>) -> PresetFiles<'static, PresetKey> {
    PresetFiles::new(STYLE_FILES, tl!("Style Library"), &["asl"]).export(move |_| export.clone()).can_export(move |_| any)
}

/// What the Styles panel menu is built from: whether any style exists, the selected style and the browser's view.
fn styles_menu_facts(app: &PhotocraftApp) -> (bool, Option<PresetKey>, PresetView) {
    let any = app.session.presets().styles.iter().any(|group| !group.items.is_empty());
    let selected = app.ui.presets_ui.selected.get(STYLES.id).filter(|key| !key.starts_with(BUNDLED)).cloned().map(PresetKey::Item);
    let view = app.ui.presets_ui.browsers.get(STYLES.id).map_or(PresetView::Grid, |state| state.view);
    (any, selected, view)
}

/// The rows of the Styles panel menu: the framework's `PresetPanelMenu` rows. Save… writes the selected style, else
/// every style.
pub(crate) fn styles_rows(app: &PhotocraftApp) -> Vec<PanelRow> {
    let (any, selected, view) = styles_menu_facts(app);
    let files = style_files(any, None);
    PresetPanelMenu::new(view).new_group(true).files(&files).selected(selected.as_ref()).rows()
}

/// The state of each command `styles_rows` offers, read from the same rows so the two lists cannot drift.
pub(crate) fn styles_states(app: &PhotocraftApp) -> Vec<(CommandRef, CommandState)> {
    let (any, selected, view) = styles_menu_facts(app);
    let files = style_files(any, None);
    let menu = PresetPanelMenu::new(view).new_group(true).files(&files).selected(selected.as_ref());
    menu.rows()
        .into_iter()
        .filter_map(|row| {
            let PanelRow::Command(command) = row else { return None };
            let id = PresetCommands::from_ref(&command)?;
            let mut state = CommandState::new().enabled(menu.enabled(id));
            if let Some(on) = menu.checked(id) {
                state = state.checked(on);
            }
            Some((command, state))
        })
        .collect()
}

/// [`styles_states`], derived from what it reads: the presets the styles live in, the selected style and the browser's
/// view.
pub(crate) fn styles_source_states(app: &PhotocraftApp, name: &'static str) -> std::sync::Arc<crate::app::framework::SourceStates> {
    let view = app.ui.presets_ui.browsers.get(STYLES.id).map_or(PresetView::Grid, |state| state.view);
    let facts = (app.session.presets().revision(), app.ui.presets_ui.selected.get(STYLES.id), view);
    crate::app::framework::derived_states(app, name, &facts, || styles_states(app))
}

/// Runs a Styles panel menu command; `false` when `cmd` is not one of its commands.
pub(crate) fn styles_run(app: &mut PhotocraftApp, ctx: &egui::Context, cmd: &CommandRef) -> bool {
    let Some(command) = PresetCommands::from_ref(cmd) else { return false };
    let (any, selected, view) = styles_menu_facts(app);
    let files = style_files(any, None);
    let menu = PresetPanelMenu::new(view).new_group(true).files(&files).selected(selected.as_ref());
    let action = match command {
        PresetCommands::Save => export_styles(app, selected.as_ref()).and_then(|(export, count)| {
            style_files(any, Some(export)).request(PresetCommands::Save, selected.as_ref()).map(|request| (PresetMenuAction::File(request), count))
        }),
        command => menu.run_command(command).map(|action| (action, 0)),
    };
    let Some((action, count)) = action else { return true };
    let result = match action {
        PresetMenuAction::View(view) => {
            app.ui.presets_ui.browsers.entry(STYLES.id.to_string()).or_default().view = view;
            Ok(Value::Null)
        }
        PresetMenuAction::NewGroup => {
            let names = names_of(&style_folders(app));
            apply(app, ctx, STYLES, &names, &[], vec![PresetEvent::Footer(PresetFooterEvent::NewGroup)]);
            Ok(Value::Null)
        }
        PresetMenuAction::File(request) => style_file(app, request, count),
        _ => Ok(Value::Null),
    };
    if let Err(error) = result
        && error != "cancelled"
    {
        app.ui.status = error;
        app.ui.status_error = true;
    }
    true
}

/// The `.asl` of the `selected` style, else of every style, through `style.presets.exportAsl`, suggested as the
/// style's name (or "Styles") without path-illegal characters; with the number of styles it holds.
fn export_styles(app: &mut PhotocraftApp, selected: Option<&PresetKey>) -> Option<(PresetExport, u64)> {
    let name = match selected {
        Some(PresetKey::Item(name)) => Some(name.as_str()),
        _ => None,
    };
    let reply = run(app, "style.presets.exportAsl", name.map_or_else(|| json!({}), |name| json!({"styles": [name]})))?;
    let bytes = reply["data"].as_str().and_then(photocraft_engine::paint::tile::b64_decode)?;
    let stem: String = name.unwrap_or("Styles").chars().filter(|c| !matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')).collect();
    let stem = if stem.trim().is_empty() { "Styles" } else { stem.trim() };
    Some((PresetExport::new(format!("{stem}.asl"), bytes), reply["count"].as_u64().unwrap_or(0)))
}

/// Runs a Styles file request: Load… imports the picked style library, Save… writes the export (`count` styles) where
/// the user picks.
fn style_file(app: &mut PhotocraftApp, request: PresetFileRequest, count: u64) -> Result<Value, String> {
    match request {
        PresetFileRequest::Open { extensions, .. } => {
            let extensions: Vec<&str> = extensions.iter().map(String::as_str).collect();
            app.pick_file_bytes_filtered(&extensions, |app, name, bytes| match crate::preset_files_ui::open(app, &name, &bytes) {
                Some(result) => result.map(|()| Value::Null),
                None => Err(crate::i18n::fmt(tl!("{file} is not a style library (.asl)"), &[("file", &crate::file_open::display_name(&name))])),
            })
        }
        PresetFileRequest::Save { file_name, bytes, .. } => app.pick_save(&file_name, move |app, path| {
            let write = app.services.write.as_mut().ok_or("no writer configured")?;
            write(&path, &bytes)?;
            app.ui.status_error = false;
            app.ui.status = crate::i18n::fmt(
                &crate::i18n::trn(crate::i18n::current(), count, "Exported {n} style to {file}", "Exported {n} styles to {file}"),
                &[("file", &crate::file_open::display_name(&path))],
            );
            Ok(json!({"path": path, "count": count}))
        }),
        _ => Ok(Value::Null),
    }
}

fn names_of(folders: &[Folder]) -> Vec<String> {
    folders.iter().map(|folder| folder.name.clone()).collect()
}

// ------------------------------------------------------------------ Shapes

/// The 64×64 raster of a shape: its coverage as the alpha of a mid grey, which reads on a light and a dark panel
/// (`ContentPainterCx::picture` takes no tint).
pub(crate) fn shape_image(shape: &photocraft_engine::presets::shapes::ShapePreset) -> ColorImage {
    const S: u32 = 64;
    let coverage = photocraft_engine::presets::shapes::thumbnail(&shape.path, S);
    ColorImage::new(
        [S as usize, S as usize],
        coverage.iter().map(|a| Color32::from_rgba_unmultiplied(150, 150, 150, (a.clamp(0.0, 1.0) * 255.0).round() as u8)).collect(),
    )
}

/// The texture cache key of a shape's raster: its name and size of path.
fn shape_key(shape: &ShapePreset) -> PictureKey {
    let knots: usize = shape.path.subpaths.iter().map(|s| s.knots.len()).sum();
    ("shape", shape.name.clone(), u64::try_from(knots).unwrap_or(u64::MAX))
}

/// The swatch of `shape`, keyed and named by its name.
fn shape_swatch(shape: ShapePreset) -> Swatch {
    Swatch { key: shape.name.clone(), name: shape.name.clone(), picture: shape_key(&shape), art: Art::Shape(Arc::new(shape)) }
}

/// A Shapes panel thumbnail: the shape's raster, inset from the tile's edge.
fn shape_thumb(inputs: &PanelInputs<Vec<Swatch>>, cx: &ContentPainterCx, rect: Rect, info: ThumbInfo<'_, PresetKey>) {
    if let PresetKey::Item(key) = info.key
        && let Some(swatch) = swatch_of(&inputs.thumbs, key)
    {
        swatch.paint(cx, rect.shrink(2.0));
    }
}

/// Window › Shapes: a click picks the shape for the Custom Shape tool, a double click places it, and a drop on the
/// canvas places it where it lands.
pub fn shapes_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let groups = photocraft_engine::presets::shapes::all_groups(&app.session);
    let folders: Vec<Folder> = groups
        .iter()
        .map(|group| Folder { name: group.name.clone(), items: group.items.iter().map(|shape| (shape.name.clone(), shape.name.clone())).collect() })
        .collect();
    let names = names_of(&folders);
    let swatches: Vec<Swatch> = groups.into_iter().flat_map(|group| group.items).map(shape_swatch).collect();
    let source = panel_source(PanelInputs::new(&app.ui.presets_ui, SHAPES, folders, swatches), shape_thumb);
    let zone = canvas_zone(app);
    let (events, keys) = show(&mut app.ui.presets_ui, zone, ui, SHAPES, &source, Look::default());
    apply(app, ui.ctx(), SHAPES, &names, &keys, events);
}

fn shape_fill(app: &PhotocraftApp) -> Value {
    let f = app.session.tools.foreground;
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    if app.ui.tool_options.shape_fill { json!(format!("#{:02x}{:02x}{:02x}", q(f[0]), q(f[1]), q(f[2]))) } else { Value::Null }
}

/// The `shape.presets.place` params of `key`: at its default place, or in a square centred on the document point under
/// the drop at `at`.
fn shape_place(app: &PhotocraftApp, key: &str, at: Option<Pos2>) -> Value {
    let mut params = json!({"preset": key, "fill": shape_fill(app), "useAlignedRendering": app.ui.tool_options.align_edges});
    if let Some(pos) = at
        && let (Some(c), Some(d)) = (crate::canvas::document_display::doc_point_at(app, pos), app.session.active())
    {
        let side = (d.doc.size.width.min(d.doc.size.height) as f64 * 0.3).max(8.0);
        params["rect"] = json!([c.x - side / 2.0, c.y - side / 2.0, side, side]);
    }
    params
}

/// The pickers' view state, from the panel state's `browsers` (keyed by preset kind there, by `String` here).
fn picker_state(presets: &PresetUi, id: &str) -> PresetState<String> {
    let mut state = PresetState::new();
    if let Some(saved) = presets.browsers.get(id) {
        state.view = saved.view;
        state.zoom = saved.zoom;
        state.filter = saved.filter.clone();
    }
    state
}

/// Keeps the view state of a picker's popover in `browsers[id]`.
// PLAN: `browsers` holds `PresetState<PresetKey>`; a picker keys its rows by `String`, so its view, zoom and filter are copied.
fn keep_picker_state(presets: &mut PresetUi, id: &str, state: PresetState<String>) {
    let saved = presets.browsers.entry(id.to_string()).or_default();
    saved.view = state.view;
    saved.zoom = state.zoom;
    saved.filter = state.filter;
}

/// Options-bar shape picker for the Custom Shape tool.
pub fn shape_picker(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    const ID: &str = "shapePicker";
    let source = PresetSource::new(shape_picker_data(&app.session), PresetFns::new(shape_rows));
    let mut value = Some(app.ui.presets_ui.shape().to_string());
    let before = value.clone();
    let mut state = picker_state(&app.ui.presets_ui, ID);
    let _ = PresetPicker::new(tl!("Shape"), Bind::bound(&mut value), &source, Bind::bound(&mut state)).columns(7).show(ui); // the picked value comes back through `value`
    keep_picker_state(&mut app.ui.presets_ui, ID, state);
    if let Some(picked) = value.filter(|picked| before.as_ref() != Some(picked) && !picked.starts_with(SHAPE_GROUP)) {
        app.ui.presets_ui.custom_shape = picked;
    }
}

/// The key prefix of a shape group's row in the shape picker.
const SHAPE_GROUP: &str = "group:";

/// The shape picker's rows: each group, then its shapes with their rasters, named in their tooltips.
/// What the Shape picker lists: the library's groups with their swatches, and the Define Custom Shape results, which sit
/// at the top level after the last group, as in the reference application (#14296). They come from their own list, not
/// from a group's name, so a library group named like them keeps its folder.
fn shape_picker_data(session: &photocraft_engine::Session) -> (Vec<(String, Vec<Swatch>)>, Vec<Swatch>) {
    let swatches = |group: &photocraft_engine::presets::Group<ShapePreset>| (group.name.clone(), group.items.iter().cloned().map(shape_swatch).collect());
    let groups = session.presets().shapes.iter().map(swatches).collect();
    let top = photocraft_engine::presets::shapes::custom_shapes(session).into_iter().map(shape_swatch).collect();
    (groups, top)
}

/// The Shape picker's rows: each library group with its shapes, then the defined shapes at the top level.
fn shape_rows((groups, top): &(Vec<(String, Vec<Swatch>)>, Vec<Swatch>), _: &Env) -> Vec<PresetRow<String>> {
    let row = |shape: &Swatch, depth| {
        PresetRow::item(shape.key.clone(), shape.name.clone(), depth).tooltip(shape.name.clone()).preview_face(ThumbAspect::SQUARE, shape.face(2.0))
    };
    let mut rows = Vec::new();
    for (group, shapes) in groups {
        rows.push(PresetRow::group(format!("{SHAPE_GROUP}{group}"), group.clone(), 0));
        rows.extend(shapes.iter().map(|shape| row(shape, 1)));
    }
    rows.extend(top.iter().map(|shape| row(shape, 0)));
    rows
}

/// Custom Shape tool drag: places the selected shape in the dragged rect (⇧ keeps proportions).
pub fn finish_custom_shape(app: &mut PhotocraftApp, rect: [f64; 4], keep: bool, fill: Value, stroke: Value) {
    let name = app.ui.presets_ui.shape().to_string();
    let r = run(
        app,
        "shape.presets.place",
        json!({"preset": name, "rect": rect, "keepAspect": keep, "fill": fill, "stroke": stroke, "useAlignedRendering": app.ui.tool_options.align_edges}),
    );
    if let Some(r) = &r {
        // Remember which layer this drag placed: the canvas box with its eight handles goes on the
        // shape just drawn (#13472). The command's answer names the layer.
        let doc = app.session.active().map(|st| st.doc.id);
        let layer = r.get("layer").and_then(Value::as_u64);
        if let (Some(doc), Some(layer)) = (doc, layer) {
            app.ui.presets_ui.placed_custom_shape = Some((doc, layer));
        }
    }
    if r.is_none() && !photocraft_engine::presets::shapes::all_groups(&app.session).iter().any(|g| g.items.iter().any(|s| s.name == name)) {
        let template = "No custom shape \"{name}\": pick one in the options bar or Window › Shapes";
        app.ui.status = crate::i18n::fmt(tl!(template), &[("name", &name)]);
    }
}

// ------------------------------------------------------------------ Tool Presets

/// Window › Tool Presets: a click applies the preset's tool and options. Current Tool Only lists the current tool's
/// presets.
pub fn tool_presets_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let only = current_tool_only(app);
    let presets = tool_presets::listed(app);
    let source = PresetSource::new(presets.as_slice(), PresetFns::new(tool_preset_rows));
    // The footer's closure is `Fn`, so the check box's value goes through a cell.
    let flag = std::cell::Cell::new(only);
    let leading = |ui: &mut egui::Ui| {
        let mut on = flag.get();
        Checkbox::new(Bind::bound(&mut on)).label(tl!("Current Tool Only")).show(ui);
        flag.set(on);
    };
    let zone = canvas_zone(app);
    let look = Look {
        list: true,
        flat: true,
        empty: Some(if only { tl!("No tool presets are defined for the current tool.") } else { tl!("No tool presets.") }),
        leading: Some(Box::new(leading)),
        ..Look::default()
    };
    let (events, keys) = show(&mut app.ui.presets_ui, zone, ui, TOOL_PRESETS, &source, look);
    remember_current_tool_only(app, flag.get());
    apply(app, ui.ctx(), TOOL_PRESETS, &[], &keys, events);
}

/// The Tool Presets rows: each preset, as (name, tool name), with its tool's icon. The options bar's tool preset picker
/// shows the same rows.
pub(super) fn tool_preset_rows(presets: &&[(String, String)], _: &Env) -> Vec<PresetRow<PresetKey>> {
    presets
        .iter()
        .map(|(name, tool)| {
            let tool = Tool::from_name(tool);
            let icon = tool.map_or_else(|| IconId::new("settings"), crate::icons::tool_icon);
            let mut key = DefaultHasher::new();
            icon.hash(&mut key);
            let face = FacePaint::new(key.finish(), move |cx, rect| {
                cx.with_draw(|draw| draw.icon(rect.shrink(rect.height() * 0.18), &IconSpec::svg(icon.clone())));
            });
            // The preset browser draws list thumbnails from their preview face.
            let row = PresetRow::item(PresetKey::Item(name.clone()), name.clone(), 0).preview_face(ThumbAspect::SQUARE, face);
            match tool {
                Some(tool) => row.accessible_name(crate::i18n::fmt(tl!("{preset}, {tool}"), &[("preset", name), ("tool", tl!(tool.label()))])),
                None => row,
            }
            .tooltip(name.clone())
        })
        .collect()
}

struct PendingToolPresetDelete(ToolPreset);

fn ask_to_delete_tool_preset(app: &mut PhotocraftApp, name: &str) {
    let Some(preset) = app.session.presets().tool_presets.iter().find(|preset| preset.name == name).cloned() else { return };
    let question = crate::i18n::fmt(tl!("Delete the tool preset \"{name}\"?"), &[("name", name)]);
    let prompt = StandardPrompt::custom(question)
        .title(tl!("Delete Tool Preset").to_owned())
        .icon(craft::behavior::IconId::new("warning"))
        .button(PromptChoice::Proceed, tl!("OK").to_owned())
        .button(PromptChoice::Cancel, tl!("Cancel").to_owned())
        .tag(PendingToolPresetDelete(preset));
    // One question at a time: with another one open, say why nothing happened rather than drop the request.
    if crate::dialogs::alerts::open_prompt(app, prompt).is_err() {
        crate::dialogs::alerts::report_error(app, tl!("Answer the open question first, then delete the tool preset again."));
    }
}

/// Handles the hosted prompt even if the Tool Presets panel is no longer being drawn.
pub(crate) fn answer_tool_preset_delete(app: &mut PhotocraftApp, _ctx: &egui::Context, answer: &mut PromptAnswer) -> bool {
    let Some(PendingToolPresetDelete(preset)) = answer.take_tag::<PendingToolPresetDelete>() else { return false };
    if answer.choice == PromptChoice::Proceed {
        if !app.session.presets().tool_presets.contains(&preset) {
            crate::dialogs::alerts::report_error(app, tl!("The tool preset changed. Select it again to delete it."));
        } else if run(app, "tool.presets.edit", json!({"action": "delete", "preset": preset.name})).is_some() {
            app.ui.presets_ui.selected.remove(TOOL_PRESETS.id);
        }
    }
    true
}

// ------------------------------------------------------------------ events

/// What an event does: an engine command, a change of the panel's folder order (app UI state, no command), or a
/// switch of the app's tool.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Act {
    Run(String, Value),
    MoveFolder {
        from: String,
        before: Option<String>,
    },
    /// Picking a shape switches to the Custom Shape tool.
    CustomShapeTool,
    /// Apply the tool preset of this name.
    ToolPreset(String),
    ConfirmToolPresetDelete(String),
    /// Open the rename of the preset of this name.
    Rename(String),
}

/// The command `panel` runs for `event`, `None` for the events the browser keeps (open state) or that change nothing.
/// `rows` is the browser's rows in display order, `selected` the panel's selected preset. Shared by every preset panel;
/// a panel's own Select, Activate and DropAt come first in `panel_act`.
pub(crate) fn act(panel: PresetPanel, event: &PresetEvent<PresetKey>, rows: &[PresetKey], selected: Option<&str>) -> Option<Act> {
    let edit = format!("{}.edit", panel.prefix);
    let run = |params: Value| {
        if panel.id == STYLES.id && ["preset", "group", "to"].iter().any(|key| params[*key].as_str().is_some_and(|name| name.starts_with(BUNDLED))) {
            return None;
        }
        Some(Act::Run(edit.clone(), params))
    };
    let delete = |key: &str| {
        if panel.id == TOOL_PRESETS.id { Some(Act::ConfirmToolPresetDelete(key.to_owned())) } else { run(json!({"action": "delete", "preset": key})) }
    };
    match event {
        PresetEvent::Rename { key: PresetKey::Item(key), text, .. } => run(json!({"action": "rename", "preset": key, "name": text})),
        PresetEvent::Rename { key: PresetKey::Group(group), text, .. } => run(json!({"action": "renameGroup", "group": group, "name": text})),
        PresetEvent::Delete(PresetKey::Item(key)) => delete(key),
        PresetEvent::Delete(PresetKey::Group(group)) => run(json!({"action": "deleteGroup", "group": group})),
        PresetEvent::MoveTo { key: PresetKey::Item(key), group: PresetKey::Group(group), .. } => run(json!({"action": "move", "preset": key, "to": group})),
        PresetEvent::Footer(PresetFooterEvent::NewGroup) => run(json!({"action": "newGroup", "name": "Group"})),
        PresetEvent::Footer(PresetFooterEvent::New) => Some(Act::Run(format!("{}.new", panel.prefix), (panel.new_params)())),
        PresetEvent::Footer(PresetFooterEvent::Delete) => selected.and_then(delete),
        PresetEvent::Reorder(edit) if matches!(edit.phase(), Some(craft::behavior::GesturePhase::Commit) | None) => {
            let mv = edit.value()?;
            // `to` counts the rows left once the moved ones, with a moved folder's presets, are taken out.
            let mut moving_folder = false;
            let remaining: Vec<&PresetKey> = rows
                .iter()
                .filter(|key| {
                    let moved = mv.keys.contains(key);
                    if matches!(key, PresetKey::Group(_)) {
                        moving_folder = moved;
                    }
                    !moved && !(moving_folder && matches!(key, PresetKey::Item(_)))
                })
                .collect();
            match &mv.key {
                PresetKey::Group(from) => {
                    // The next folder after the landing place, in the order without the moved one.
                    let before = remaining[mv.to.min(remaining.len())..].iter().find_map(|key| match key {
                        PresetKey::Group(name) => Some(name.clone()),
                        PresetKey::Item(_) => None,
                    });
                    Some(Act::MoveFolder { from: from.clone(), before })
                }
                PresetKey::Item(key) => {
                    let head = &remaining[..mv.to.min(remaining.len())];
                    let folder = head.iter().rposition(|key| matches!(key, PresetKey::Group(_)))?;
                    let PresetKey::Group(group) = head[folder] else { return None };
                    run(json!({"action": "move", "preset": key, "to": group, "index": head.len() - folder - 1}))
                }
            }
        }
        _ => None,
    }
}

/// `panel`'s own handling of the events that use a preset (and, for Tool Presets, of New): Patterns select and fill,
/// Styles apply, Gradients select, rename on a double click and apply on a drop, Shapes pick and place, Tool Presets
/// apply.
fn panel_act(app: &PhotocraftApp, panel: PresetPanel, event: &PresetEvent<PresetKey>) -> Option<Act> {
    if panel.id == TOOL_PRESETS.id && matches!(event, PresetEvent::Footer(PresetFooterEvent::New)) {
        return Some(Act::Run(format!("{}.new", panel.prefix), tool_presets::new_params(app, app.ui.tool)));
    }
    let (key, add, at) = match event {
        PresetEvent::Select { key: PresetKey::Item(key), mods, .. } | PresetEvent::Activate { key: PresetKey::Item(key), mods, .. } => (key, mods.shift, None),
        PresetEvent::DropAt { key: PresetKey::Item(key), at, .. } => (key, false, Some(*at)),
        _ => return None,
    };
    let select = matches!(event, PresetEvent::Select { .. });
    Some(match panel.id {
        "patterns" if select => Act::Run("pattern.presets.select".into(), json!({"pattern": key})),
        "patterns" => Act::Run("pattern.presets.apply".into(), json!({"pattern": key})),
        "gradients" if select => Act::Run("gradient.presets.select".into(), json!({"preset": key})),
        // A double click's first click has selected the gradient; the second opens its rename (#17724).
        "gradients" if at.is_none() => Act::Rename(key.clone()),
        "gradients" => Act::Run("gradient.presets.apply".into(), json!({"preset": key})),
        "shapes" if select => Act::CustomShapeTool,
        "shapes" => Act::Run("shape.presets.place".into(), shape_place(app, key, at)),
        "toolPresets" if at.is_some() => return None,
        "toolPresets" => Act::ToolPreset(key.clone()),
        // A drop styles the active layer; a click the selected layers, Shift adding the effects.
        _ => {
            let mut params = style_request(key);
            if at.is_none() {
                params["add"] = json!(add);
            }
            Act::Run("style.presets.apply".into(), params)
        }
    })
}

/// Runs `events` for `panel`, in order, and keeps the panel's selection and folder order. `rows` are the keys of the
/// rows the browser showed, which the events' positions count in.
fn apply(app: &mut PhotocraftApp, ctx: &egui::Context, panel: PresetPanel, names: &[String], rows: &[PresetKey], events: Vec<PresetEvent<PresetKey>>) {
    for event in events {
        let selected = app.ui.presets_ui.selected.get(panel.id).cloned();
        let Some(act) = panel_act(app, panel, &event).or_else(|| act(panel, &event, rows, selected.as_deref())) else { continue };
        if let PresetEvent::Select { key: PresetKey::Item(key), .. }
        | PresetEvent::Activate { key: PresetKey::Item(key), .. }
        | PresetEvent::DropAt { key: PresetKey::Item(key), .. } = &event
        {
            app.ui.presets_ui.selected.insert(panel.id.into(), key.clone());
            // The Custom Shape tool draws the shape the panel last used.
            if panel.id == SHAPES.id {
                app.ui.presets_ui.custom_shape = key.clone();
            }
        }
        match act {
            Act::MoveFolder { from, before } => app.ui.presets_ui.move_group(panel.id, names, &from, before.as_deref()),
            Act::CustomShapeTool => crate::tool_memory::select(app, Tool::CustomShape),
            Act::ToolPreset(name) => tool_presets::select(app, &name),
            Act::ConfirmToolPresetDelete(name) => ask_to_delete_tool_preset(app, &name),
            Act::Rename(name) => PresetBrowser::request_rename(ctx, browser_id(panel), &PresetKey::Item(name)),
            Act::Run(command, params) => {
                let Some(reply) = run(app, &command, params) else { continue };
                after(app, ctx, panel, &event, &reply);
            }
        }
    }
}

/// What a command's reply changes in the panel: the selection follows a rename, a delete clears it, a new group and a
/// new preset open their rename.
fn after(app: &mut PhotocraftApp, ctx: &egui::Context, panel: PresetPanel, event: &PresetEvent<PresetKey>, reply: &Value) {
    let ui = &mut app.ui.presets_ui;
    match event {
        PresetEvent::Rename { key: PresetKey::Item(key), text, .. } if ui.selected.get(panel.id) == Some(key) => {
            ui.selected.insert(panel.id.into(), text.clone());
        }
        PresetEvent::Delete(PresetKey::Item(_)) | PresetEvent::Footer(PresetFooterEvent::Delete) => {
            ui.selected.remove(panel.id);
        }
        PresetEvent::Footer(PresetFooterEvent::NewGroup) => {
            let group = reply["group"].as_str().unwrap_or_default().to_string();
            PresetBrowser::request_rename(ctx, browser_id(panel), &PresetKey::Group(group));
        }
        PresetEvent::Footer(PresetFooterEvent::New) => {
            let name = reply.get("name").or(reply.get("pattern")).and_then(Value::as_str).unwrap_or_default().to_string();
            ui.selected.insert(panel.id.into(), name.clone());
            if panel.rename_new {
                PresetBrowser::request_rename(ctx, browser_id(panel), &PresetKey::Item(name));
            }
        }
        _ => {}
    }
}

// ------------------------------------------------------------------ pattern picker

/// The library's patterns as swatches, in library order. The pattern picker and the dialogs' pattern lists show these
/// through [`pattern_source`].
pub(crate) fn pattern_swatches(app: &mut PhotocraftApp) -> Vec<Swatch> {
    held_patterns(app).iter().map(pattern_swatch).collect()
}

/// The presets of `swatches`: one row per pattern, keyed by its id, with its swatch and its name as the tooltip.
pub(crate) fn pattern_source(swatches: Vec<Swatch>) -> PresetSource<'static, String> {
    PresetSource::new(swatches, PresetFns::new(|swatches, env| swatch_rows(swatches, env)))
}

/// The rows of [`pattern_source`].
fn swatch_rows(swatches: &[Swatch], _: &Env) -> Vec<PresetRow<String>> {
    swatches
        .iter()
        .map(|swatch| {
            PresetRow::item(swatch.key.clone(), swatch.name.clone(), 0).tooltip(swatch.name.clone()).preview_face(ThumbAspect::SQUARE, swatch.face(0.0))
        })
        .collect()
}

/// Photoshop's pattern picker: a swatch of the library pattern `selected` (an id) that opens the library's swatches,
/// each named in its tooltip. Returns the id of a newly picked pattern.
pub(crate) fn pattern_picker(app: &mut PhotocraftApp, ui: &mut egui::Ui, selected: &str) -> Option<String> {
    const ID: &str = "patternPicker";
    let source = pattern_source(pattern_swatches(app));
    let mut value = Some(selected.to_string()).filter(|id| app.session.patterns.items.iter().any(|pattern| &pattern.id == id));
    let before = value.clone();
    let mut state = picker_state(&app.ui.presets_ui, ID);
    let _ = PresetPicker::new(tl!("Patterns"), Bind::bound(&mut value), &source, Bind::bound(&mut state)).show(ui);
    keep_picker_state(&mut app.ui.presets_ui, ID, state);
    value.filter(|picked| before.as_ref() != Some(picked))
}

// ------------------------------------------------------------------ gradient picker

/// The gradient picker's key in `PresetUi::browsers`, where its view and zoom are kept apart from the panel's.
const GRADIENT_PICKER: &str = "gradientPicker";

/// The id of the gradient picker's browser, which its renames name.
fn gradient_picker_browser() -> egui::Id {
    egui::Id::unique(("preset-picker", GRADIENT_PICKER))
}

/// A row of the gradient picker's gear menu, or its New button.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GradientGear {
    New,
    Rename,
    Delete,
    View(PresetView),
    Load,
}

/// The gradient picker's toolbar: the gear menu, then the New button. `selected`: a gradient is selected, which
/// Rename and Delete act on.
fn gradient_gear(ui: &mut egui::Ui, view: PresetView, selected: bool) -> Option<GradientGear> {
    let label = tl!("Gradient Options").to_string();
    let gear = IconButton::new(IconId::new("settings")).label(label.clone()).tooltip(label.clone()).popup(PopupKind::Menu).show(ui);
    let new = tl!("New Gradient…").to_string();
    let entries = [
        Entry::new(GradientGear::New, new.clone()),
        Entry::new(GradientGear::Rename, tl!("Rename…").to_string()).enabled(selected),
        Entry::new(GradientGear::Delete, tl!("Delete").to_string()).enabled(selected),
        Entry::separator(),
        Entry::new(GradientGear::View(PresetView::Grid), tl!("Grid View").to_string()).checked(view == PresetView::Grid),
        Entry::new(GradientGear::View(PresetView::List), tl!("List View").to_string()).checked(view == PresetView::List),
        Entry::separator(),
        Entry::new(GradientGear::Load, tl!("Load Gradients…").to_string()),
    ];
    let picked = Menu::new(label).opened_by(&gear, Trigger::Press).pick(ui, &entries).picked;
    let add = IconButton::new(IconId::new("plus")).label(new.clone()).tooltip(new).show(ui).clicked();
    picked.or(add.then_some(GradientGear::New))
}

/// The gradient preset picker, open at screen point `at` while `open` holds; every close writes `false`. It shows the
/// Gradients panel's presets in the panel's folders and order, Basics open, with a gear menu and a New button. A
/// click selects a gradient for the Gradient tool and keeps the picker open; a double click or Enter selects it and
/// closes (`gradient.presets.select`: no history state, and the panel's selection follows). Escape or a press outside
/// closes it and selects nothing. Renames, deletes and new presets run as the panel's do.
pub(crate) fn gradient_picker_at(app: &mut PhotocraftApp, ui: &mut egui::Ui, at: Pos2, open: &mut bool) {
    let (names, inputs) = gradient_inputs(app);
    let source = panel_source(inputs, gradient_thumb);
    let selected = app.ui.presets_ui.selected.get(GRADIENTS.id).cloned().map(PresetKey::Item);
    let mut value = selected.clone();
    let mut state = app.ui.presets_ui.browsers.get(GRADIENT_PICKER).cloned().unwrap_or_else(|| {
        let mut state = PresetState::new();
        state.zoom = THUMB_RANGE.default_value();
        state
    });
    let view = state.view;
    let mut gear = None;
    let out = PresetPicker::new(tl!("Gradients"), Bind::bound(&mut value), &source, Bind::bound(&mut state))
        .cell_shape(CellShape::ratio(32, 18))
        .view(view)
        .default_open(DefaultOpen::First)
        .thumb_range(THUMB_RANGE)
        .toolbar(true)
        .search(false)
        .tools(|ui: &mut egui::Ui| gear = gradient_gear(ui, view, selected.is_some()).or(gear))
        .browser_id(gradient_picker_browser())
        .keep_open()
        .open_at(at, Bind::bound(open))
        .show(ui);
    app.ui.presets_ui.browsers.insert(GRADIENT_PICKER.to_string(), state);
    let ctx = ui.ctx().clone();
    if let Some(PresetKey::Item(name)) = out.picked
        && run(app, "gradient.presets.select", json!({"preset": name, "applyToLayer": false})).is_some()
    {
        app.ui.presets_ui.selected.insert(GRADIENTS.id.into(), name);
    }
    if !out.events.is_empty() {
        let keys: Vec<PresetKey> = source.rows(&ctx, &Env::of(ui)).iter().map(|row| row.key.clone()).collect();
        apply(app, &ctx, GRADIENTS, &names, &keys, out.events);
    }
    let selected = app.ui.presets_ui.selected.get(GRADIENTS.id).cloned().map(PresetKey::Item);
    match gear {
        // The new gradient opens its rename in the picker, not in the Gradients panel.
        Some(GradientGear::New) => {
            if let Some(reply) = run(app, &format!("{}.new", GRADIENTS.prefix), (GRADIENTS.new_params)())
                && let Some(name) = reply.get("name").and_then(Value::as_str)
            {
                app.ui.presets_ui.selected.insert(GRADIENTS.id.into(), name.to_string());
                PresetBrowser::request_rename(&ctx, gradient_picker_browser(), &PresetKey::Item(name.to_string()));
            }
        }
        Some(GradientGear::Rename) => {
            if let Some(key) = selected {
                PresetBrowser::request_rename(&ctx, gradient_picker_browser(), &key);
            }
        }
        Some(GradientGear::Delete) => apply(app, &ctx, GRADIENTS, &names, &[], vec![PresetEvent::Footer(PresetFooterEvent::Delete)]),
        Some(GradientGear::View(view)) => app.ui.presets_ui.browsers.entry(GRADIENT_PICKER.to_string()).or_default().view = view,
        Some(GradientGear::Load) => {
            let loaded = app.pick_file_bytes_filtered(&["grd"], |app, name, bytes| match crate::preset_files_ui::open(app, &name, &bytes) {
                Some(result) => result.map(|()| Value::Null),
                None => Err(crate::i18n::fmt(tl!("{file} is not a gradient library (.grd)"), &[("file", &crate::file_open::display_name(&name))])),
            });
            if let Err(error) = loaded
                && error != "cancelled"
            {
                app.ui.status = error;
                app.ui.status_error = true;
            }
        }
        None => {}
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "shape_picker_groups_tests.rs"]
mod shape_picker_groups_tests;

#[cfg(test)]
#[path = "tool_presets_delete_confirm_tests.rs"]
mod tool_presets_delete_confirm_tests;

#[cfg(test)]
#[path = "tool_presets_row_tooltip_tests.rs"]
mod tool_presets_row_tooltip_tests;

#[cfg(test)]
#[path = "tool_presets_row_icon_tests.rs"]
mod tool_presets_row_icon_tests;

#[cfg(test)]
#[path = "preset_panels/tool_presets_highlight_tests.rs"]
mod tool_presets_highlight_tests;

#[cfg(test)]
#[path = "gradients_panel_thumbnail_tests.rs"]
mod gradients_panel_thumbnail_tests;

#[cfg(test)]
#[path = "gradients_panel_double_click_tests.rs"]
mod gradients_panel_double_click_tests;
