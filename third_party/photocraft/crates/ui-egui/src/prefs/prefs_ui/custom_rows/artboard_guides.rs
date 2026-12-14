//! Artboard guide colours and line styles, edited in the open Preferences draft.
use std::sync::Mutex;

use craft::theme::{Rgba, Srgba};
use craft::ui::choice::{Checkbox, Swatch};
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, ShowContainer as _};
use craft::ui::form::Field;
use craft::ui::layout_components::Row;
use craft::ui::patterns::preferences::SettingsDraft;
use craft::ui::pickers::Select;
use craft::ui::runtime::requests::ColorRequest;
use photocraft_engine::prefs::{self, GuideLineStyle};

pub(in super::super) const SHOW_INACTIVE: &str = "guidesGridAndSlices.showInactiveArtboardGuides";
pub(in super::super) const ACTIVE_COLOR: &str = "guidesGridAndSlices.artboardGuideColor";
pub(in super::super) const ACTIVE_STYLE: &str = "guidesGridAndSlices.artboardGuideStyle";
pub(in super::super) const INACTIVE_COLOR: &str = "guidesGridAndSlices.inactiveArtboardGuideColor";
pub(in super::super) const INACTIVE_STYLE: &str = "guidesGridAndSlices.inactiveArtboardGuideStyle";

const COLORS: [(&str, &str); 9] = [
    ("Light Blue", "#4a84ff"),
    ("Light Red", "#ff4a4a"),
    ("Green", "#4aff4a"),
    ("Medium Blue", "#4a4aff"),
    ("Yellow", "#ffff4a"),
    ("Magenta", "#ff4aff"),
    ("Cyan", "#4affff"),
    ("Light Gray", "#e6e6e6"),
    ("Black", "#000000"),
];

pub(super) fn rows(ui: &mut egui::Ui, draft: &mut SettingsDraft, pending: &Mutex<Option<ColorRequest>>) {
    guide_row(ui, draft, &ACTIVE, true, pending);
    let shown: bool = draft.get(SHOW_INACTIVE).unwrap_or_default();
    let mut next = shown;
    Checkbox::new(Bind::bound(&mut next)).label(tl!("Show Inactive Artboard Guides")).tooltip(tl!("Whether to show inactive Artboard guides")).show(ui);
    if next != shown {
        draft.set(SHOW_INACTIVE, &next);
    }
    guide_row(ui, draft, &INACTIVE, next, pending);
}

struct GuideRow {
    label: &'static str,
    color: &'static str,
    style: &'static str,
    color_label: &'static str,
    style_label: &'static str,
    swatch_label: &'static str,
}

const ACTIVE: GuideRow = GuideRow {
    label: "Artboard",
    color: ACTIVE_COLOR,
    style: ACTIVE_STYLE,
    color_label: "Artboard guide color",
    style_label: "Artboard guide style",
    swatch_label: "Choose artboard guide color",
};
const INACTIVE: GuideRow = GuideRow {
    label: "Inactive Artboard",
    color: INACTIVE_COLOR,
    style: INACTIVE_STYLE,
    color_label: "Inactive artboard guide color",
    style_label: "Inactive artboard guide style",
    swatch_label: "Choose inactive artboard guide color",
};

fn guide_row(ui: &mut egui::Ui, draft: &mut SettingsDraft, row: &GuideRow, enabled: bool, pending: &Mutex<Option<ColorRequest>>) {
    let hex: String = draft.get(row.color).unwrap_or_default();
    let rgb = prefs::parse_hex(&hex);
    let selected = COLORS.iter().find(|(_, color)| prefs::parse_hex(color) == rgb).map(|(_, color)| *color);
    let mut colors = vec![Entry::new(None, tl!("Custom…")), Entry::separator()];
    colors.extend(COLORS.iter().map(|(label, hex)| Entry::new(Some(*hex), tl!(label))));
    let styles = [Entry::new(GuideLineStyle::Lines, tl!("Lines")), Entry::new(GuideLineStyle::Dashed, tl!("Dashed Lines"))];
    let style: GuideLineStyle = draft.get(row.style).unwrap_or_default();
    Field::new(tl!(row.label)).id_salt(row.style).enabled(enabled).show(ui, |ui, _| {
        Row::new().show(ui, |ui, _| {
            let color = Select::new(tl!(row.color_label), Bind::given(selected), &colors).id_salt(row.color).show(ui);
            let choice = color.events.committed();
            if let Some(Some(hex)) = choice {
                draft.set(row.color, hex);
            }
            let style = Select::new(tl!(row.style_label), Bind::given(style), &styles).id_salt(row.style).show(ui);
            if let Some(picked) = style.events.committed() {
                draft.set(row.style, picked);
            }
            if let Some([r, g, b]) = rgb {
                let rgb = Srgba::from(Rgba::rgb(r, g, b));
                let swatch = Swatch::new(tl!(row.swatch_label), rgb).picker(row.color).show(ui);
                let request = swatch.pick_color.or_else(|| (choice == Some(&None)).then(|| ColorRequest::new(row.color, rgb)));
                if let Some(request) = request {
                    *pending.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(request);
                }
            }
        });
    });
}
