use craft::behavior::{EditEvent, Mixed};
use craft::text::ui::DocUnit;
use craft::text::ui::character::{CharacterControls, ParagraphControls};
use craft::text::ui::type_bar::TypeBarChange;
use craft::text::ui::type_options::{TextAntiAlias, TextOrientation, TypeOptionWords};
use craft::ui::choice::{Checkbox, Segmented};
use craft::ui::contract::{Bind, Entry, GlyphLabel, LabelKind, Props as _, Show as _, ShowContainer as _, SideLabel, Sizing};
use craft::ui::form::Field;
use craft::ui::pickers::{Anchor9, ReferencePoint, ReferencePointKind, Select};
use craft::ui::runtime::env::Env;
use craft::ui::sections::Section;

use super::defaults::{apply_defaults, formatting_params, target, target_text};
use super::{PhotocraftApp, fonts, json, values};

/// The Character panel's OpenType buttons, in Photoshop's order: (feature tag, command id,
/// tooltip). The tooltips are the Type › OpenType menu labels.
pub(crate) const OPENTYPE_BUTTONS: [(&str, &str, &str); 8] = [
    ("liga", "type.openType.standardLigatures", "Standard Ligatures"),
    ("calt", "type.openType.contextualAlternates", "Contextual Alternates"),
    ("dlig", "type.openType.discretionaryLigatures", "Discretionary Ligatures"),
    ("swsh", "type.openType.swash", "Swash"),
    ("salt", "type.openType.stylisticAlternates", "Stylistic Alternates"),
    ("titl", "type.openType.titlingAlternates", "Titling Alternates"),
    ("ordn", "type.openType.ordinals", "Ordinals"),
    ("frac", "type.openType.fractions", "Fractions"),
];

/// Runs an OpenType toggle command on the Character panel's scope: the edited layer's selected
/// characters (or its whole text) while typing, else every selected type layer. The new state
/// is explicit, so it follows the button the user saw rather than the layer's first run.
pub(crate) fn toggle_opentype(app: &mut PhotocraftApp, id: &str, shown_on: bool) {
    let Some(mut p) = formatting_params(app) else {
        if let Some((tag, _, _)) = OPENTYPE_BUTTONS.iter().find(|(_, command, _)| *command == id) {
            let props = match *tag {
                "liga" => json!({"ligatures": !shown_on}),
                "dlig" => json!({"discretionaryLigatures": !shown_on}),
                _ => json!({"features": { (*tag): !shown_on }}),
            };
            apply_defaults(app, &props);
        }
        return;
    };
    p["on"] = json!(!shown_on);
    let _ = app.run(id, p);
}

/// Properties panel sections for a type layer: Character, Paragraph and Type Options (#155).
pub fn type_properties(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    type_sections(app, ui, true, true, false);
    type_options(app, ui);
}

/// Window › Character / Paragraph (#150): the same controls as Properties, in their own dock
/// group. Without a type target they edit the defaults for the next Type-tool layer.
pub fn character_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui, paragraph: bool) {
    type_sections(app, ui, !paragraph, paragraph, true);
}

/// The Character and/or Paragraph sections.
fn type_sections(app: &mut PhotocraftApp, ui: &mut egui::Ui, character: bool, paragraph: bool, standalone_panel: bool) {
    if !standalone_panel && target(app).is_none() {
        return;
    }
    let unit = values::doc_unit(app);
    if character {
        // Only the Character panel has the anti-aliasing select; Properties has it in Type Options.
        Section::new(tl!("Character")).show(ui, |ui, _| character_controls(app, ui, unit, standalone_panel));
    }
    if paragraph {
        Section::new(tl!("Paragraph")).show(ui, |ui, _| paragraph_controls(app, ui, unit, standalone_panel));
    }
}

fn character_controls(app: &mut PhotocraftApp, ui: &mut egui::Ui, unit: DocUnit, anti_alias: bool) {
    let shown = values::character_values(app);
    let families = fonts::families();
    let styles = values::style_names(app, &shown);
    let face = values::face_axes(app);
    let mut font_state = fonts::font_state(app);
    let digits = values::digit_entries();
    let languages = values::language_entries();
    let mut controls = CharacterControls::new(tl!("Character"), &shown, &families, &styles).unit(unit).digits(&digits).languages(&languages);
    controls = controls.rows(values::character_rows()).font_picker(font_state.source());
    if let Some(face) = &face {
        controls = controls.axes(face.view());
    }
    let mut out = controls.show(ui);
    fonts::finish_font_state(app, font_state);
    values::apply_character_events(app, &out.edits);
    values::follow_family(app, std::mem::take(&mut out.preview_family), out.rested_family.as_deref());
    if let Some(request) = out.requests.take_color() {
        values::pick_color(app, request.color.map(|c| [c.r, c.g, c.b]));
    }
    if target(app).is_some() {
        manga_controls(app, ui);
    }
    if anti_alias {
        anti_alias_select(app, ui);
    }
}

fn vertical_orientation_at_selection(app: &PhotocraftApp) -> Option<&'static str> {
    use photocraft_doc::text::{Orientation, is_vertical_roman};
    let (_, Some([from, to])) = target(app)? else { return None };
    let text = target_text(app)?;
    if text.orientation != Orientation::Vertical || from == to {
        return None;
    }
    let from = super::byte_of(&text.text, from);
    let to = super::byte_of(&text.text, to);
    let mut end = 0;
    let mut selected = None;
    for run in text.char_runs() {
        let start = end.max(from);
        end += run.len;
        let stop = end.min(to);
        if start >= stop || !text.text[start..stop].chars().any(is_vertical_roman) {
            continue;
        }
        let value = run.style.vertical_orientation.map_or("auto", |mode| mode.key());
        if selected.is_some_and(|prior| prior != value) {
            return Some("mixed");
        }
        selected = Some(value);
    }
    selected
}

fn manga_controls(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    if let Some(value) = vertical_orientation_at_selection(app) {
        let choices = [Entry::new("auto", tl!("Auto")), Entry::new("combined", tl!("Horizontal in Vertical")), Entry::new("upright", tl!("Upright"))];
        let shown = values::shown((value != "mixed").then_some(value));
        let out = Select::new(tl!("Character Orientation"), Bind::given(shown), &choices).placeholder("—").sizing(Sizing::FillWidth).show(ui);
        if let Some(mode) = out.events.value() {
            super::defaults::apply(app, json!({"verticalOrientation": mode}), None);
        }
    }
    let (styles, _) = values::target_styles(app);
    let on = !styles.is_empty() && styles.iter().all(|s| s.emphasis);
    let shown = Checkbox::new(Bind::given(on)).label(tl!("Emphasis Marks")).show(ui);
    if let Some(&enabled) = shown.events.value() {
        super::defaults::apply(app, json!({"emphasis":enabled}), None);
    }
}

/// The Character panel's anti-aliasing select under an "aa" mark: the Type Options methods, the Windows ones after a
/// separator. A pick goes the Type Options way: `type.antiAlias.*` on the selected type layers, else the Type tool's
/// option alone.
fn anti_alias_select(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let words = Env::of(ui).words::<TypeOptionWords>();
    let windows = |m: TextAntiAlias| matches!(m, TextAntiAlias::WindowsLcd | TextAntiAlias::Windows);
    let mut entries: Vec<Entry<TextAntiAlias>> = Vec::new();
    let mut previous = None;
    for m in values::anti_alias_methods() {
        if windows(m) && previous.is_some_and(|p| !windows(p)) {
            entries.push(Entry::separator());
        }
        entries.push(Entry::new(m, m.label(&words).clone()));
        previous = Some(m);
    }
    let side = SideLabel::new().kind(LabelKind::Glyph(GlyphLabel::text("aa")));
    let shown = Field::new(words.anti_alias.clone()).side(side).show(ui, |ui, _| {
        let method = Bind::given(values::shown(values::anti_alias(app)));
        Select::new(words.anti_alias.clone(), method, &entries).placeholder("—").sizing(Sizing::FillWidth).show(ui).events
    });
    let edits: Vec<EditEvent<TypeBarChange>> = shown.inner.unwrap_or_default().map(TypeBarChange::AntiAlias).into_iter().collect();
    values::apply_bar_events(app, &edits);
}

fn paragraph_controls(app: &mut PhotocraftApp, ui: &mut egui::Ui, unit: DocUnit, standalone_panel: bool) {
    let shown = if standalone_panel { values::paragraph_panel_values(app) } else { values::paragraph_values(app) };
    let vertical = values::orientation(app) == TextOrientation::Vertical;
    // PhotoCraft's layout does not hyphenate (#6710): the check box stays hidden.
    let out = ParagraphControls::new(tl!("Paragraph"), &shown).unit(unit).point_text(values::point_text(app)).vertical(vertical).hyphenate(false).show(ui);
    values::apply_paragraph_events(app, &out.edits);
    if let Some(text) = target_text(app)
        && matches!(text.shape, photocraft_doc::text::TextShape::Box { .. })
    {
        let current = text.block_align.grid_index().map(|i| Anchor9::ALL[i]);
        let picked = Field::new(tl!("Position")).show(ui, |ui, _| {
            ReferencePoint::new(tl!("Position"), Bind::given(current)).kind(ReferencePointKind::Alignment).show(ui).value().copied().flatten()
        });
        if let Some(point) = picked.inner.flatten() {
            let (x, y) = point.cell();
            super::defaults::apply(app, json!({"blockAlign": photocraft_doc::text::BlockAlign::GRID[3 * y + x]}), None);
        }
    }
}

/// Type Options: anti-aliasing and orientation of the whole layer (the Type menu's commands).
fn type_options(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    if target_text(app).is_none() {
        return;
    }
    let words = Env::of(ui).words::<TypeOptionWords>();
    let methods = values::anti_alias_methods();
    let method_entries: Vec<Entry<TextAntiAlias>> = methods.iter().map(|&m| Entry::new(m, m.label(&words).clone())).collect();
    let orientation_entries =
        [Entry::new(TextOrientation::Horizontal, words.horizontal.clone()), Entry::new(TextOrientation::Vertical, words.vertical.clone())];
    Section::new(tl!("Type Options")).show(ui, |ui, _| {
        let mut edits: Vec<EditEvent<TypeBarChange>> = Vec::new();
        let method = Select::new(words.anti_alias.clone(), Bind::given(values::shown(values::anti_alias(app))), &method_entries).show(ui);
        edits.extend(method.events.map(TypeBarChange::AntiAlias));
        let orientation = Segmented::new(words.orientation.clone(), Bind::given(Mixed::Same(values::orientation(app))), &orientation_entries).show(ui);
        edits.extend(orientation.events.map(TypeBarChange::Orientation));
        values::apply_bar_events(app, &edits);
    });
}

#[cfg(test)]
#[path = "character_panel_digits_tests.rs"]
mod character_panel_digits_tests;

#[cfg(test)]
#[path = "character_panel_anti_alias_tests.rs"]
mod character_panel_anti_alias_tests;

#[cfg(test)]
#[path = "character_panel_language_tests.rs"]
mod character_panel_language_tests;
