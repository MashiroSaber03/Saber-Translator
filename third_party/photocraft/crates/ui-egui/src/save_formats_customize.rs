//! Edit > Customize Save Dialog File Formats. Only Done commits the two lists.

use std::borrow::Cow;

use craft::behavior::{ColumnKey, ColumnWidth, DisplayOrder, DropOperation, IconId, ItemSource, Selection};
use craft::ui::buttons::Button;
use craft::ui::contract::{Bind, CollectionEvent, ColumnSpec, Props as _, SelectMode, Show as _, ShowCollection as _};
use craft::ui::dialog::{ButtonPlace, DialogId, DialogResult, DialogStack, StackDialog, dialog_id};
use craft::ui::display::{Icon, Text};
use craft::ui::list::{List, ListRow, RowInk};
use craft::ui::patterns::form_dialogs::FormDialog;
use craft::ui::primitives::IconSpec;
use craft::ui::runtime::access::{Politeness, announce};
use craft::ui::runtime::drag::{DropMark, DropTarget, DropZone, zone_target};
use craft::ui::runtime::env::Env;
use craft::ui::runtime::focus::{self, FocusTarget};
use craft::ui::sections::{DialogRole, FooterButton};
use egui::{Id, Pos2, Rect, Ui};
use photocraft_engine::prefs::save_formats::{COMMAND, SaveFormats, name, required};
use serde_json::{Value, json};

use crate::PhotocraftApp;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Enabled,
    Disabled,
}

impl Side {
    fn label(self) -> String {
        match self {
            Self::Enabled => tl!("Save Dialog File Format Options").to_string(),
            Self::Disabled => tl!("Disabled File Formats").to_string(),
        }
    }

    fn accepts(self, id: &str) -> bool {
        self == Self::Enabled || !required(id)
    }
}

fn items(orders: &SaveFormats, side: Side) -> &[String] {
    match side {
        Side::Enabled => &orders.enabled,
        Side::Disabled => &orders.disabled,
    }
}

fn items_mut(orders: &mut SaveFormats, side: Side) -> &mut Vec<String> {
    match side {
        Side::Enabled => &mut orders.enabled,
        Side::Disabled => &mut orders.disabled,
    }
}

#[derive(Clone)]
struct Move {
    id: String,
    from: Side,
}

fn move_format(orders: &mut SaveFormats, row: &Move, to: Side, before: Option<&str>) -> Option<usize> {
    if !to.accepts(&row.id) || before == Some(row.id.as_str()) {
        return None;
    }
    let from = items(orders, row.from).iter().position(|id| id == &row.id)?;
    let target = items(orders, to);
    let mut at = match before {
        Some(before) => target.iter().position(|id| id == before)?,
        None => target.len(),
    };
    if row.from == to && from < at {
        at -= 1;
    }
    if row.from == to && from == at {
        return None;
    }
    let id = items_mut(orders, row.from).remove(from);
    items_mut(orders, to).insert(at, id);
    Some(at)
}

struct Rows<'a>(&'a [String]);

impl DisplayOrder<String> for Rows<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn key(&self, at: usize) -> String {
        self.0[at].clone()
    }

    fn index_of(&self, id: &String) -> Option<usize> {
        self.0.iter().position(|candidate| candidate == id)
    }

    fn text(&self, at: usize) -> Option<Cow<'_, str>> {
        self.0.get(at).and_then(|id| name(id)).map(Cow::Borrowed)
    }
}

impl ItemSource<String> for Rows<'_> {}

struct Destination {
    side: Side,
    area: Rect,
    rows: Vec<(String, Rect)>,
}

struct Landing {
    row: Move,
    before: Option<String>,
    mark: Rect,
}

impl DropTarget<Move> for Destination {
    type Drop = Landing;

    fn accept(&self, row: &Move, at: Pos2, _: DropOperation) -> Option<Landing> {
        if !self.side.accepts(&row.id) {
            return None;
        }
        // Use a row's whole hit rectangle. Doc-style gap targeting would insert after its lower half.
        let next = self.rows.iter().find(|(_, rect)| at.y <= rect.bottom());
        let before = next.map(|(id, _)| id.clone());
        let y = next.map_or_else(|| self.rows.last().map_or(self.area.top(), |(_, row)| row.bottom()), |(_, row)| row.top());
        let mark = Rect::from_min_max(egui::pos2(self.area.left(), y - 1.0), egui::pos2(self.area.right(), y + 1.0)).intersect(self.area);
        Some(Landing { row: row.clone(), before, mark })
    }

    fn mark(&self, drop: &Landing) -> DropMark {
        DropMark::line(drop.mark.left_center(), drop.mark.right_center())
    }
}

fn show_list(ui: &mut Ui, side: Side, formats: &[String], selected: &mut Selection<String>, reveal: Option<String>) -> (Id, Option<Landing>, bool) {
    let heading = side.label();
    Text::new(heading.clone()).show(ui);
    let lead = selected.items.first().cloned();
    let list = List::<String>::new(heading)
        .keyboard_lead(Bind::given(lead))
        .select(SelectMode::Single)
        .min_rows(13)
        .max_rows(13)
        .selection(Bind::bound(selected))
        .drag_payload(move |drag| Some(Move { id: drag.grabbed.clone(), from: side }));
    let list = if let Some(key) = reveal { list.reveal(key) } else { list };
    // In a content-sized dialog, an empty list has no row from which to measure its width.
    // Keep its named list and drop area as wide as the column without adding a row or visible header.
    let list = if formats.is_empty() {
        list.columns(vec![ColumnSpec::new(ColumnKey::new("format"), "", ColumnWidth::Fixed(ui.available_width()))]).header(false)
    } else {
        list
    };
    let list = list.show_items(ui, &Rows(formats), &mut |id, _| {
        let row = ListRow::new(tl!(name(id).unwrap_or(id)).to_owned());
        if side == Side::Disabled { row.ink(RowInk::Muted) } else { row }
    });
    let mut picked = false;
    for event in list.events {
        match event {
            CollectionEvent::LeadMoved { key, by: craft::ui::contract::LeadSource::Keys } if focus::is_focused(ui.ctx(), list.response.id) => {
                *selected = Selection::single(key);
                picked = true;
            }
            CollectionEvent::Selection { .. } | CollectionEvent::Picked { .. } => picked = true,
            _ => {}
        }
    }
    let area = list.response.rect.intersect(ui.clip_rect());
    let rows = list
        .shown
        .into_iter()
        .filter_map(|row| {
            let rect = row.rect.intersect(area);
            rect.is_positive().then_some((row.key, rect))
        })
        .collect();
    let landing = zone_target::<Move, _>(ui, list.response.id.with("save-format-drop"), DropZone::new(ui.layer_id(), area), &Destination { side, area, rows });
    (list.response.id, landing, picked)
}

struct Customize {
    draft: SaveFormats,
    enabled: Selection<String>,
    disabled: Selection<String>,
    active: Side,
    /// The row a move just put down, scrolled into view once by the list it landed in.
    reveal: Option<(Side, String)>,
}

impl Customize {
    fn new(draft: SaveFormats) -> Self {
        Self { draft, enabled: Selection::default(), disabled: Selection::default(), active: Side::Enabled, reveal: None }
    }
}

impl StackDialog for Customize {
    type Result = SaveFormats;

    fn id(&self) -> DialogId {
        dialog_id("photocraft.customizeSaveFormats")
    }

    fn show(&mut self, ui: &mut Ui, _stack: &DialogStack) -> Option<DialogResult<SaveFormats>> {
        let Self { draft, enabled, disabled, active, reveal } = self;
        let revealed = reveal.take();
        let out = FormDialog::new(tl!("Customize Save Dialog File Formats").to_string(), Bind::bound(draft))
            .ok_label(tl!("Done").to_string())
            .button_place(ButtonPlace::Side)
            .alt_resets(false)
            .enter_confirms(false)
            .footer_extra(|ui| {
                ui.horizontal(|ui| {
                    Icon::new(IconSpec::svg(IconId::new("info"))).show(ui);
                    Text::new(tl!("Some file formats cannot be disabled").to_string()).show(ui);
                });
            })
            .extra_buttons([
                FooterButton::new(tl!("Restore Defaults").to_string(), DialogRole::Other),
                FooterButton::new(tl!("Clear Formats").to_string(), DialogRole::Other),
            ])
            .show(ui, |ui, _, draft| {
                Text::new(tl!("Drag and drop file formats to customize the saved lists. Save As and Save a Copy still use their standard lists.").to_string())
                    .show(ui);
                let column_width = Env::of(ui).tokens.tokens().size.plot.width;
                let (left, right) = ui
                    .horizontal_top(|ui| {
                        let left = ui
                            .vertical(|ui| {
                                ui.set_width(column_width);
                                show_list(
                                    ui,
                                    Side::Enabled,
                                    &draft.enabled,
                                    enabled,
                                    revealed.clone().filter(|(side, _)| *side == Side::Enabled).map(|(_, id)| id),
                                )
                            })
                            .inner;
                        let right = ui
                            .vertical(|ui| {
                                ui.set_width(column_width);
                                show_list(
                                    ui,
                                    Side::Disabled,
                                    &draft.disabled,
                                    disabled,
                                    revealed.clone().filter(|(side, _)| *side == Side::Disabled).map(|(_, id)| id),
                                )
                            })
                            .inner;
                        (left, right)
                    })
                    .inner;
                if left.2 {
                    *active = Side::Enabled;
                    *disabled = Selection::default();
                }
                if right.2 {
                    *active = Side::Disabled;
                    *enabled = Selection::default();
                }
                let landing = left.1.map(|drop| (Side::Enabled, drop)).or_else(|| right.1.map(|drop| (Side::Disabled, drop)));
                let keyboard = keyboard_move(ui, draft, *active, enabled, disabled);
                let movement = landing.map(|(to, land)| (land.row, to, land.before)).or(keyboard);
                if let Some((row, to, before)) = movement
                    && let Some(at) = move_format(draft, &row, to, before.as_deref())
                {
                    *active = to;
                    *reveal = Some((to, row.id.clone()));
                    let destination = match to {
                        Side::Enabled => {
                            *enabled = Selection::single(row.id.clone());
                            *disabled = Selection::default();
                            left.0
                        }
                        Side::Disabled => {
                            *disabled = Selection::single(row.id.clone());
                            *enabled = Selection::default();
                            right.0
                        }
                    };
                    focus::request(ui.ctx(), FocusTarget::Id(destination));
                    let name = name(&row.id).unwrap_or(&row.id);
                    let list = to.label();
                    let position = (at + 1).to_string();
                    announce(
                        ui.ctx(),
                        crate::i18n::fmt(tl!("{name} moved to {list}, position {position}."), &[("name", name), ("list", &list), ("position", &position)]),
                        Politeness::Polite,
                    );
                    ui.ctx().request_repaint();
                }
                true
            });
        if matches!(out.picked, Some(2 | 3)) {
            let defaults = SaveFormats::default();
            if out.picked == Some(2) {
                *draft = defaults;
            } else {
                draft.enabled.retain(|id| required(id));
                draft.disabled = defaults.enabled.into_iter().filter(|id| !required(id)).collect();
            }
            *enabled = Selection::default();
            *disabled = Selection::default();
            *active = Side::Enabled;
            ui.ctx().request_repaint();
        }
        match (out.accepted, out.closed) {
            (Some(orders), _) => Some(DialogResult::Ok(orders)),
            (None, Some(_)) => Some(DialogResult::Cancel),
            (None, None) => None,
        }
    }

    fn confirm(&mut self, _: &egui::Context) -> Option<Self::Result> {
        Some(self.draft.clone())
    }

    fn json_fields(&self) -> Option<Value> {
        Some(json!({"__command": COMMAND, "enabled": self.draft.enabled, "disabled": self.draft.disabled}))
    }
}

fn keyboard_move(
    ui: &mut Ui,
    orders: &SaveFormats,
    side: Side,
    enabled: &Selection<String>,
    disabled: &Selection<String>,
) -> Option<(Move, Side, Option<String>)> {
    let selection = match side {
        Side::Enabled => enabled,
        Side::Disabled => disabled,
    };
    let formats = items(orders, side);
    let selected = selection.items.first().and_then(|id| formats.iter().position(|format| format == id));
    let other = match side {
        Side::Enabled => Side::Disabled,
        Side::Disabled => Side::Enabled,
    };
    let mut movement = None;
    ui.horizontal(|ui| {
        let up = selected.and_then(|at| at.checked_sub(1));
        let down = selected.filter(|at| at + 1 < formats.len()).map(|at| at + 2);
        let across = selected.filter(|at| other.accepts(&formats[*at]));
        for (label, allowed, to, before) in [
            (tl!("Move Up").to_string(), up.is_some(), side, up.and_then(|at| formats.get(at))),
            (tl!("Move Down").to_string(), down.is_some(), side, down.and_then(|at| formats.get(at))),
            (if side == Side::Enabled { tl!("Disable Format").to_string() } else { tl!("Enable Format").to_string() }, across.is_some(), other, None),
        ] {
            if Button::new(label).enabled(allowed).show(ui).clicked()
                && let Some(at) = selected
            {
                movement = Some((Move { id: formats[at].clone(), from: side }, to, before.cloned()));
            }
        }
    });
    movement
}

pub(crate) fn open(app: &mut PhotocraftApp) -> DialogId {
    app.framework.dialogs.open(Customize::new(app.session.prefs().save_formats.clone()))
}

pub(super) fn take(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if let Some(DialogResult::Ok(orders)) = app.framework.dialogs.take::<Customize>()
        && let Err(error) = crate::menus::invoke(app, ctx, COMMAND, json!(orders))
    {
        app.ui.status = error;
    }
}

#[cfg(test)]
#[path = "save_formats_customize_tests.rs"]
mod tests;
