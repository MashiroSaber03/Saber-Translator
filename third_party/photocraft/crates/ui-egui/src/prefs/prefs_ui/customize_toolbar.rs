//! Edit › Toolbar…: the Customize Toolbar dialog (#14616), hosted on the framework's dialog host. It shows the stored
//! group layout (#14459) as two lists, Toolbar and Extra Tools, each a column of framed groups whose rows are the
//! tool's icon, name and current letter; Extra Tools rows are dimmed. Restore Defaults puts the default groups back and
//! empties Extra Tools; Clear Tools moves every group, in order, to Extra Tools. Both only change the dialog: Done (the
//! default button, Enter) commits the two lists with `edit.toolbar`, Cancel (Esc, the title bar's ×) leaves the toolbar
//! as it was.
//!
//! The dialog's state is its `toolbar` and `extras` fields (lists of groups of tool names) and `restored` (Restore
//! Defaults was pressed, so Done also turns every Show flag on), so `ui.inspect` reads it and `ui.dialog.set` changes it. The rail's "…" button and the Edit Toolbar row of its flyout open this dialog too.
//!
//! Drag and drop (#14618): the lists are the framework's `List`s. A tool row dropped on the line between two rows of a
//! group joins that group there; dropped on any other line it becomes a one-tool group there; within a list or across
//! to the other one, into an empty list too. The room under a group's last row (the rule between groups, the blank band
//! under the last group) drags the whole group, which lands only between groups. A group a move empties goes, so the
//! only tool of a group moves its group. While dragging, a see-through copy of the row or group follows the pointer, a
//! dragged group's rows draw dimmed and the insertion line marks the drop; nothing changes until the drop, and nothing
//! is stored until Done. The `move` field makes the same moves over the control channel (`Move::from_json`).
//!
//! A tool's letter is edited in place (#14623): its tooltip says so, and a double-click on it opens a one-character
//! field over it, shown in uppercase. Enter or Tab commits it; Escape (or another loss of focus) ends the edit without
//! committing. A character that is no letter, or a letter that a command other than a tool holds, is refused with an
//! alert titled "Customize Toolbar" and the old letter stays; a letter other tools hold is taken silently, and an empty
//! field takes the tool's letter away. Done stores the changed letters through `edit.keyboardShortcuts`, the writer the
//! Keyboard Shortcuts dialog uses; Cancel drops them. The `letters` field (tool name to letter, `""` for none) reads and
//! sets them over the control channel.
//!
//! The "Show:" row under the lists (#20034) holds four toggle buttons, all on by default: the "…" slot, the
//! foreground/background colour chips, the Quick Mask button and the Screen Mode button. Each is an icon-only toggle
//! whose tooltip is also its accessible name, reported toggled or not; on, its icon sits on a filled plate, off, the icon
//! stands alone. Done writes the four with the lists (`showMore`, `showColors`, `showQuickMask`, `showScreenMode` of
//! `edit.toolbar`); Restore Defaults turns them all on; Cancel drops the changes. The fields of those names read and set
//! them over the control channel.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use craft::behavior::{DisplayOrder, EditEvent, IconId, ItemSource};
use craft::keymap::{Chord, CommandKind};
use craft::ui::buttons::ToggleButton;
use craft::ui::contract::{
    Bind, CollectionEvent, DragScope, DropAt, DropKind, DropPlace, Gap, ListDrag, Props as _, ReorderRule, RowPreview, SelectMode, Show as _,
    ShowCollection as _, ShowContainer as _,
};
use craft::ui::dialog::{Alert, ButtonPlace, DialogId, DialogResult, DialogStack, HostedAlert, StackDialog, dialog_id};
use craft::ui::display::Text;
use craft::ui::layout::RowAlign;
use craft::ui::layout_components::{Row, Stack};
use craft::ui::list::{List, ListRow, RowInk};
use craft::ui::patterns::form_dialogs::FormDialog;
use craft::ui::primitives::IconSpec;
use craft::ui::runtime::drag;
use craft::ui::runtime::env::Label;
use craft::ui::sections::{DialogRole, FooterButton};
use egui::RichText;
use photocraft_engine::prefs::{ToolbarCustomization, ToolbarLayout};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::state::Tool;
use crate::theme::Tokens;

/// The help text above the lists, in our own words (the clean-room rule: no copied wording).
pub(super) const HELP: &str = "Arrange the tools and their groups in the Toolbar list. Tools you rarely use can go to the Extra Tools list; they then share one slot at the end of the toolbar.";

/// The tooltip over a tool's letter.
pub(super) const LETTER_TIP: &str = "Click to change the keyboard shortcut";

/// The title of the alerts the letter editor shows.
const TITLE: &str = "Customize Toolbar";

/// The width of the field that edits a letter.
const LETTER_WIDTH: f32 = 22.0;
/// The width of the slot at a row's end that holds its letter: the letter, the row's padding after it, and room for a
/// double-click on it.
const LETTER_SLOT: f32 = 30.0;

/// The Show row's toggles in the order the dialog shows them: the `edit.toolbar` flag each writes, its icon, and its
/// tooltip, which is also its accessible name.
pub(super) const SHOW: [(&str, &str, &str); 4] = [
    ("showMore", "ellipsis", "Toggle showing extra tools in the last toolbar slot"),
    ("showColors", "fg-bg-colors", "Show Foreground/Background Colors"),
    ("showQuickMask", "quick-mask-off", "Show Quick Mask Mode"),
    ("showScreenMode", "app_window", "Show Screen Mode"),
];

/// The footer index of Restore Defaults: the extra buttons count from 2, after Done and Cancel.
const RESTORE_DEFAULTS: usize = 2;
/// The footer index of Clear Tools.
const CLEAR_TOOLS: usize = 3;

fn label(text: &str) -> Label {
    Label::from(text.to_string())
}

/// The two lists the dialog edits, each a list of groups of tool names, and the Show row's four toggles.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolLists {
    pub toolbar: Vec<Vec<String>>,
    pub extras: Vec<Vec<String>>,
    /// The Show toggles as set in the dialog, in [`SHOW`] order; while `restored`, they all show on.
    pub show: [bool; 4],
    /// Restore Defaults was pressed: Done also turns the toolbar's Show flags back on, as the reference application's
    /// Restore Defaults does.
    pub restored: bool,
}

impl ToolLists {
    fn of(toolbar: &ToolbarCustomization) -> Self {
        let ToolbarLayout { toolbar: groups, extras } = toolbar.layout();
        let show = [toolbar.show_more, toolbar.show_colors, toolbar.show_quick_mask, toolbar.show_screen_mode];
        ToolLists { toolbar: groups, extras, show, restored: false }
    }

    /// Restore Defaults: the default groups and no Extra Tools (a tool the defaults leave out stays in Extra Tools, as
    /// the layout itself places it), and every Show toggle on. The toggles as they were stay behind `restored`, so
    /// taking it back over the control channel brings them back.
    pub(super) fn restore_defaults(&mut self) {
        *self = ToolLists { show: self.show, restored: true, ..ToolLists::of(&ToolbarCustomization::default()) };
    }

    /// The Show toggles as the dialog shows them and Done writes them, in [`SHOW`] order.
    pub(crate) fn shown(&self) -> [bool; 4] {
        if self.restored { [true; 4] } else { self.show }
    }

    /// Turns the Show toggle at `at` ([`SHOW`] order) on or off; the others keep what they show.
    pub(crate) fn set_shown(&mut self, at: usize, on: bool) {
        let mut show = self.shown();
        if let Some(flag) = show.get_mut(at) {
            *flag = on;
        }
        self.show = show;
        self.restored = false;
    }

    /// Clear Tools: every Toolbar group moves, in order, to the front of Extra Tools.
    pub(super) fn clear_tools(&mut self) {
        let mut extras = std::mem::take(&mut self.toolbar);
        extras.append(&mut self.extras);
        self.extras = extras;
    }
}

/// What Done commits: the two lists, and the letters the dialog changed (`None`: the tool has no letter).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Customized {
    pub lists: ToolLists,
    pub letters: Vec<(Tool, Option<String>)>,
}

/// Each tool's translated name, read from the app when the dialog opened (the host shows it without the app).
type Rows = Arc<HashMap<Tool, String>>;

/// The open letter editor: its tool, the field's text, and whether the field takes the focus in the next pass.
struct Editor {
    tool: Tool,
    draft: String,
    focus: bool,
}

/// What the rows asked for in a pass: the tool whose letter a double-click asked to edit, how the open editor ended
/// (`Some(true)`: committed with Enter or Tab, `Some(false)`: left without committing), and whether the open editor's
/// field was shown.
#[derive(Default)]
struct RowsOut {
    open: Option<Tool>,
    ended: Option<bool>,
    field_shown: bool,
}

/// What the rows read and edit: the names, the letters, the open editor and what they asked for.
struct RowsCx<'a> {
    rows: &'a Rows,
    letters: &'a HashMap<Tool, String>,
    editor: &'a mut Option<Editor>,
    out: &'a mut RowsOut,
}

/// The row height the first pass assumes, before the lists have drawn a row to measure.
const FIRST_ROW_HEIGHT: f32 = 24.0;

/// Where the height a list row took last pass is kept.
fn row_height_id() -> egui::Id {
    egui::Id::unique("customize-toolbar-row-height")
}

/// How many rows fit `height`, by the row height the lists drew last pass; at least four.
fn shown_rows(ctx: &egui::Context, height: f32) -> u16 {
    let row = ctx.data(|data| data.get_temp::<f32>(row_height_id())).filter(|row| *row > 0.0).unwrap_or(FIRST_ROW_HEIGHT);
    (height / row).floor().clamp(4.0, f32::from(u16::MAX)) as u16
}

/// The open Customize Toolbar dialog.
pub(crate) struct CustomizeToolbarDialog {
    lists: ToolLists,
    rows: Rows,
    /// Each tool's letter in the dialog: the current one as of the open, then the edits.
    letters: HashMap<Tool, String>,
    /// The letters as of the open, which Done compares with.
    opened: HashMap<Tool, String>,
    /// The plain letters that commands other than tools hold, with the command's name.
    taken: HashMap<char, String>,
    editor: Option<Editor>,
    /// A refused letter's message, which the result pump shows as an alert over the dialog.
    alert: Option<String>,
}

impl CustomizeToolbarDialog {
    /// Gives `tool` the letter `text`: an empty text takes its letter away, and a letter other tools hold is taken as it
    /// is. A character that is no letter A-Z, or a letter a command other than a tool holds, is refused with the
    /// alert's message, and the old letter stays.
    pub(super) fn set_letter(&mut self, tool: Tool, text: &str) -> Result<(), String> {
        let mut chars = text.chars();
        match (chars.next(), chars.next()) {
            (None, _) => {
                self.letters.remove(&tool);
                Ok(())
            }
            (Some(c), None) if c.is_ascii_alphabetic() => {
                let letter = c.to_ascii_uppercase();
                if let Some(command) = self.taken.get(&letter) {
                    return Err(in_use(letter, command));
                }
                self.letters.insert(tool, letter.to_string());
                Ok(())
            }
            _ => Err(crate::i18n::fmt(tl!("{char} is an invalid shortcut.  You can only use A-Z for tool shortcuts."), &[("char", text)])),
        }
    }

    /// The letters Done stores: the tools whose letter changed since the open.
    fn changed(&self) -> Vec<(Tool, Option<String>)> {
        Tool::ALL.into_iter().filter(|tool| self.letters.get(tool) != self.opened.get(tool)).map(|tool| (tool, self.letters.get(&tool).cloned())).collect()
    }

    /// What the rows asked for: the end of an edit commits it or drops it; a double-click opens the editor on a letter.
    fn handle(&mut self, out: RowsOut) {
        if let Some(commit) = out.ended
            && let Some(Editor { tool, draft, .. }) = self.editor.take()
            && commit
            && let Err(message) = self.set_letter(tool, &draft)
        {
            self.alert = Some(message);
        }
        if let Some(tool) = out.open {
            let draft = self.letters.get(&tool).cloned().unwrap_or_default();
            self.editor = Some(Editor { tool, draft, focus: true });
        }
    }

    fn customized(&self, lists: ToolLists) -> Customized {
        Customized { lists, letters: self.changed() }
    }
}

/// The alert for a letter that `command`, a command other than a tool, holds.
fn in_use(letter: char, command: &str) -> String {
    let letter = letter.to_string();
    crate::i18n::fmt(tl!("The shortcut '{letter}' is already in use by {command}."), &[("letter", letter.as_str()), ("command", tl!(command))])
}

/// The plain letters that commands other than tools hold, each with the first such command's name: the letters a tool
/// cannot take here. Read from the keymap the Keyboard Shortcuts dialog edits.
fn taken_letters(app: &PhotocraftApp) -> HashMap<char, String> {
    let keymap = super::shortcuts::draft_keymap(app);
    ('A'..='Z')
        .filter_map(|letter| {
            let chord = Chord::parse(&letter.to_string()).ok()?;
            let holder = keymap.holders(&chord).into_iter().find_map(|command| {
                let def = keymap.bindable(&command)?;
                (!matches!(def.kind, CommandKind::Tool { .. })).then(|| def.label.to_string())
            })?;
            Some((letter, holder))
        })
        .collect()
}

/// A list field set over the control channel: a list of groups of tool names; `null` is no groups. Anything else is an
/// error rather than an empty list stored as the layout (CodeRabbit on #14811).
fn parse_groups(field: &str, value: Value) -> Result<Vec<Vec<String>>, String> {
    if value.is_null() {
        return Ok(Vec::new());
    }
    serde_json::from_value(value).map_err(|e| format!("`{field}` must be a list of tool groups, each a list of tool names: {e}"))
}

/// One of the dialog's two lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    Toolbar,
    Extras,
}

impl Side {
    fn of_name(name: &str) -> Option<Side> {
        match name {
            "toolbar" => Some(Side::Toolbar),
            "extras" => Some(Side::Extras),
            _ => None,
        }
    }

    fn title(self) -> &'static str {
        match self {
            Side::Toolbar => "Toolbar",
            Side::Extras => "Extra Tools",
        }
    }
}

/// What a drag or a `move` picks up, by tool name: that tool, or the whole group it is in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Grab {
    Tool(String),
    Group(String),
}

/// Where a move lands in a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// Into the group `group`, before its entry `index` (its length: after the last).
    Into { group: usize, index: usize },
    /// A group of its own before the group `before` (the list's group count: after the last group).
    Between(usize),
}

/// Where a drag picked its tool up: the list, the group and the entry (for a group, the entry of the tool naming it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Source {
    pub(crate) side: Side,
    pub(crate) group: usize,
    pub(crate) index: usize,
}

/// One move: what, to which list, where. Drags and the `move` field both end here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Move {
    pub(crate) grab: Grab,
    pub(crate) to: Side,
    pub(crate) place: Place,
    /// Where a drag picked the tool up; `None` for the `move` field, which finds the tool by name. The lists set over
    /// the control channel may hold a tool twice, and a drag moves the row it took, not the first of that name.
    pub(crate) from: Option<Source>,
}

impl Move {
    /// The `move` field's value: `{"tool": NAME}` or `{"group": NAME}` (the group that tool is in); `"to"`: `"toolbar"`
    /// or `"extras"`; and either `"into": [group, index]` (join that group before that entry) or `"before": group` (a
    /// group of its own before that group; the list's group count puts it last).
    fn from_json(value: &Value) -> Result<Move, String> {
        // A selector that is there must be a tool name: a stray `"group": 42` beside `"tool"` is refused, not ignored.
        let selector = |key: &str| match value.get(key) {
            None => Ok(None),
            Some(Value::String(name)) => Ok(Some(name.clone())),
            Some(other) => Err(format!("field `move`: `{key}` takes a tool name, not {other}")),
        };
        let grab = match (selector("tool")?, selector("group")?) {
            (Some(tool), None) => Grab::Tool(tool),
            (None, Some(tool)) => Grab::Group(tool),
            _ => return Err("field `move` names either a `tool` or a `group` (by one of its tools)".into()),
        };
        let to = value.get("to").and_then(Value::as_str).and_then(Side::of_name).ok_or("field `move` needs `to`: \"toolbar\" or \"extras\"")?;
        let position = |value: &Value| value.as_u64().and_then(|n| usize::try_from(n).ok());
        let place = match (value.get("into"), value.get("before")) {
            (Some(into), None) => match into.as_array().map(|pair| pair.iter().map(position).collect::<Option<Vec<_>>>()) {
                Some(Some(pair)) if pair.len() == 2 => Place::Into { group: pair[0], index: pair[1] },
                _ => return Err("field `move`: `into` takes [group, index]".into()),
            },
            (None, Some(before)) => Place::Between(position(before).ok_or("field `move`: `before` takes a group position")?),
            _ => return Err("field `move` needs either `into` or `before`".into()),
        };
        Ok(Move { grab, to, place, from: None })
    }
}

/// Whether two names in the lists name the same tool.
fn same_tool(a: &str, b: &str) -> bool {
    a == b || matches!((Tool::from_name(a), Tool::from_name(b)), (Some(a), Some(b)) if a == b)
}

impl ToolLists {
    fn side(&self, side: Side) -> &Vec<Vec<String>> {
        match side {
            Side::Toolbar => &self.toolbar,
            Side::Extras => &self.extras,
        }
    }

    /// Makes `mv`; an error says why it cannot be made and changes nothing. A group lands only between groups. The
    /// group a move empties goes; a group that was empty before stays.
    pub(crate) fn apply(&mut self, mv: &Move) -> Result<(), String> {
        let Move { grab, to, place, from } = mv;
        let (Grab::Tool(name) | Grab::Group(name)) = grab;
        if matches!((grab, place), (Grab::Group(_), Place::Into { .. })) {
            return Err("a group lands only between groups".into());
        }
        let found = match from {
            Some(Source { side, group, index }) => {
                let there = self.side(*side).get(*group).and_then(|tools| tools.get(*index)).is_some_and(|tool| same_tool(tool, name));
                there.then_some((*side, *group, *index))
            }
            None => [Side::Toolbar, Side::Extras].into_iter().find_map(|side| {
                self.side(side)
                    .iter()
                    .enumerate()
                    .find_map(|(group, tools)| tools.iter().position(|tool| same_tool(tool, name)).map(|index| (side, group, index)))
            }),
        };
        let Some((from, group, index)) = found else {
            return Err(match from {
                Some(_) => format!("`{name}` is no longer where the drag picked it up"),
                None => format!("`{name}` is in neither list"),
            });
        };
        let fits = match *place {
            Place::Into { group, index } => self.side(*to).get(group).is_some_and(|tools| index <= tools.len()),
            Place::Between(before) => before <= self.side(*to).len(),
        };
        if !fits {
            return Err(format!("{place:?} is outside the {} list", to.title()));
        }
        // The moved entries leave a `None` behind, so every position stays put until they have landed; then the marks
        // go, and with them a group that holds nothing else.
        let marked = |groups: &[Vec<String>]| -> Vec<Vec<Option<String>>> { groups.iter().map(|tools| tools.iter().cloned().map(Some).collect()).collect() };
        let mut sides = [marked(&self.toolbar), marked(&self.extras)];
        let at = |side: Side| usize::from(side == Side::Extras);
        let moved: Vec<Option<String>> = match grab {
            Grab::Tool(_) => vec![sides[at(from)][group][index].take()],
            Grab::Group(_) => sides[at(from)][group].iter_mut().map(Option::take).collect(),
        };
        let target = &mut sides[at(*to)];
        match *place {
            Place::Into { group, index } => {
                target[group].splice(index..index, moved);
            }
            Place::Between(before) => target.insert(before, moved),
        }
        let sweep = |groups: Vec<Vec<Option<String>>>| -> Vec<Vec<String>> {
            groups
                .into_iter()
                .filter(|tools| tools.is_empty() || tools.iter().any(Option::is_some))
                .map(|tools| tools.into_iter().flatten().collect())
                .collect()
        };
        let [toolbar, extras] = sides;
        self.toolbar = sweep(toolbar);
        self.extras = sweep(extras);
        Ok(())
    }
}

/// One entry of a list: a tool row, or the room under a group's last row (the rule before the next group, a blank band
/// under the last group), which drags the whole group. Positions are those in the list's groups.
#[derive(Clone, Copy, Debug)]
enum Entry {
    Tool {
        group: usize,
        index: usize,
        tool: Tool,
    },
    Foot {
        group: usize,
        last: bool,
    },
    /// The one blank row of a list with no tools, which takes no press: the framework's list takes a drop from
    /// another list only over a row that senses the pointer (not over a spacer, nor in an empty list), so an empty list
    /// keeps a row to drop on.
    Empty,
}

/// A list's groups as rows, keyed by position, each group followed by its foot. Names that are no tool are left out.
struct Entries {
    entries: Vec<Entry>,
    /// The list's group count, shown or not.
    groups: usize,
}

impl Entries {
    fn of(groups: &[Vec<String>]) -> Self {
        let mut entries = Vec::new();
        for (at, group) in groups.iter().enumerate() {
            let before = entries.len();
            entries.extend(group.iter().enumerate().filter_map(|(index, name)| Tool::from_name(name).map(|tool| Entry::Tool { group: at, index, tool })));
            if entries.len() > before {
                entries.push(Entry::Foot { group: at, last: false });
            }
        }
        match entries.last_mut() {
            Some(Entry::Foot { last, .. }) => *last = true,
            _ => entries.push(Entry::Empty),
        }
        Entries { entries, groups: groups.len() }
    }

    /// What a drag of the row at `at` picks up, with the group and entry it sits at: its tool, or for a group's foot the
    /// group (named by its first tool).
    fn grab(&self, at: usize, groups: &[Vec<String>]) -> Option<(Grab, usize, usize)> {
        let name = |group: usize, index: usize| groups.get(group)?.get(index).cloned();
        match *self.entries.get(at)? {
            Entry::Tool { group, index, .. } => name(group, index).map(|name| (Grab::Tool(name), group, index)),
            Entry::Empty => None,
            Entry::Foot { group, .. } => self.entries.iter().find_map(|entry| match *entry {
                Entry::Tool { group: of, index, .. } if of == group => name(group, index).map(|name| (Grab::Group(name), group, index)),
                _ => None,
            }),
        }
    }

    /// Where a drop on the line before row `insert` lands: between two rows of one group it joins that group there; on
    /// any other line (a group's top or foot, either end of the list) it is a group of its own.
    fn place(&self, insert: usize) -> Place {
        let above = insert.checked_sub(1).and_then(|at| self.entries.get(at));
        match (above, self.entries.get(insert)) {
            (Some(Entry::Tool { group: of, .. }), Some(&Entry::Tool { group, index, .. })) if *of == group => Place::Into { group, index },
            (_, Some(&Entry::Tool { group, .. })) => Place::Between(group),
            (_, Some(&Entry::Foot { group, .. })) => Place::Between(group + 1),
            (_, Some(Entry::Empty)) => Place::Between(0),
            (_, None) => Place::Between(self.groups),
        }
    }

    /// The rows of the tools a drag from group `group`, entry `index` picks up: that row for a tool, the whole group for
    /// a group.
    fn of_grab(&self, grab: &Grab, (group, index): (usize, usize)) -> Vec<usize> {
        (0..self.entries.len())
            .filter(|&at| match (self.entries[at], grab) {
                (Entry::Tool { group: of, index: entry, .. }, Grab::Tool(_)) => (of, entry) == (group, index),
                (Entry::Tool { group: of, .. }, Grab::Group(_)) => of == group,
                _ => false,
            })
            .collect()
    }
}

impl DisplayOrder<usize> for Entries {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn key(&self, at: usize) -> usize {
        at
    }

    fn index_of(&self, key: &usize) -> Option<usize> {
        (*key < self.entries.len()).then_some(*key)
    }

    fn is_section(&self, at: usize) -> bool {
        matches!(self.entries.get(at), Some(Entry::Foot { .. }))
    }

    fn enabled(&self, at: usize) -> bool {
        !matches!(self.entries.get(at), Some(Entry::Empty))
    }

    fn text(&self, at: usize) -> Option<Cow<'_, str>> {
        match self.entries.get(at)? {
            Entry::Tool { tool, .. } => Some(Cow::Borrowed(name(*tool))),
            Entry::Foot { .. } | Entry::Empty => None,
        }
    }
}

impl ItemSource<usize> for Entries {}

/// The tool's name as the dialog lists it: its label without " Tool" ("Rectangular Marquee").
fn name(tool: Tool) -> &'static str {
    tool.label().trim_end_matches(" Tool")
}

/// What a row drag carries, for the other list to take.
#[derive(Clone, Debug)]
struct Carried {
    from: Side,
    /// The row the drag started on.
    row: usize,
    /// The group and entry the drag picked up.
    at: (usize, usize),
    grab: Grab,
}

/// Where a list keeps the drag it started last, for the move the framework reports a pass after the release, when the
/// drag is over.
fn held_id(side: Side) -> egui::Id {
    egui::Id::unique(match side {
        Side::Toolbar => "customize-toolbar-held-toolbar",
        Side::Extras => "customize-toolbar-held-extras",
    })
}

/// A tool row as the lists draw it: the tool's icon, name and letter (`None` while the field that edits it shows over
/// its slot).
fn tool_row(tool: Tool, rows: &Rows, letter: Option<&str>, ink: RowInk) -> ListRow<'static> {
    let text = rows.get(&tool).cloned().unwrap_or_else(|| name(tool).to_string());
    let mut row = ListRow::new(label(&text)).icon(IconSpec::svg(crate::icons::tool_icon(tool)));
    if let Some(letter) = letter.filter(|letter| !letter.is_empty()) {
        row = row.trailing(label(letter));
    }
    row.ink(ink)
}

/// The slot at the end of a row's `rect` that holds its letter.
fn letter_slot(rect: egui::Rect) -> egui::Rect {
    egui::Rect::from_min_max(egui::pos2(rect.right() - LETTER_SLOT, rect.top()), rect.max)
}

/// Over a shown row's letter `slot`: the letter's tooltip and the double-click that opens its editor, or the open
/// editor. The row draws the letter; this takes the click on it, and a drag that starts there still drags the row.
fn letter_spot(ui: &mut egui::Ui, row: usize, tool: Tool, slot: egui::Rect, cx: &mut RowsCx<'_>) {
    let text = cx.rows.get(&tool).map_or_else(|| name(tool).to_string(), String::clone);
    match cx.editor.as_mut() {
        Some(editor) if editor.tool == tool => {
            let mut field = ui.new_child(egui::UiBuilder::new().max_rect(slot).layout(egui::Layout::right_to_left(egui::Align::Center)));
            cx.out.field_shown = true;
            letter_field(&mut field, &text, editor, cx.out);
        }
        _ => {
            let letter = cx.letters.get(&tool).map_or("", String::as_str);
            let shown = ui.interact(slot, ui.scope_id().with(("customize-toolbar-letter", row)), egui::Sense::click());
            let name = format!("{}: {text}", tl!("Keyboard Shortcut"));
            shown.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("{name} {letter}")));
            if shown.on_hover_text(tl!(LETTER_TIP)).double_clicked() {
                cx.out.open = Some(tool);
            }
        }
    }
}

/// The open letter editor: one character, shown in uppercase. Enter or Tab commits it; Escape or another loss of focus
/// ends it without committing.
fn letter_field(ui: &mut egui::Ui, text: &str, editor: &mut Editor, out: &mut RowsOut) {
    // Focus stays in the field on Tab, which commits it instead of moving on.
    let field = egui::TextEdit::singleline(&mut editor.draft).char_limit(1).desired_width(LETTER_WIDTH).align(egui::Align2::CENTER_TOP).lock_focus(true);
    let shown = ui.add(field);
    let name = format!("{}: {text}", tl!("Keyboard Shortcut"));
    shown.widget_info(|| egui::WidgetInfo::labeled(egui::Role::TextInput, true, name.clone()));
    if std::mem::take(&mut editor.focus) {
        shown.request_focus();
    }
    // ASCII only: a character whose Unicode uppercase is a letter (the long s) stays as typed, so the check refuses it.
    let upper = editor.draft.to_ascii_uppercase();
    if upper != editor.draft {
        editor.draft = upper;
    }
    if shown.has_focus() && ui.input(|input| input.key_pressed(egui::Key::Tab)) {
        shown.surrender_focus();
        out.ended = Some(true);
    } else if shown.lost_focus() {
        out.ended = Some(ui.input(|input| input.key_pressed(egui::Key::Enter)));
    }
}

/// One list: its title over its rows; the move a drag dropped on it asks for.
fn list(ui: &mut egui::Ui, side: Side, groups: &[Vec<String>], cx: &mut RowsCx<'_>, shown_rows: u16) -> Option<Move> {
    let title = tl!(side.title());
    Text::new(label(title)).show(ui);
    let shown = Entries::of(groups);
    let carried = drag::active::<Carried>(ui.ctx()).filter(|carried| carried.from == side);
    // What the drag picked up, kept past its end: a control-channel edit during the drag can put another tool in its
    // row, and the move must name the tool the drag took, which `apply` then finds where it was or refuses.
    if let Some(carried) = carried.as_deref() {
        ui.ctx().data_mut(|data| data.insert_temp(held_id(side), carried.clone()));
    }
    let held = carried.as_deref().cloned().or_else(|| ui.ctx().data(|data| data.get_temp::<Carried>(held_id(side))));
    // The group being dragged out of this list draws dimmed until the drop.
    let dragged = match carried.as_deref() {
        Some(Carried { grab: grab @ Grab::Group(_), at, .. }) => shown.of_grab(grab, *at),
        _ => Vec::new(),
    };
    let ink = |at: usize| match side {
        _ if dragged.contains(&at) => RowInk::Dimmed,
        Side::Extras => RowInk::Muted,
        Side::Toolbar => RowInk::Normal,
    };
    let grabs: Vec<Option<(Grab, usize, usize)>> = (0..shown.entries.len()).map(|at| shown.grab(at, groups)).collect();
    let grab_at = |row: usize| grabs.get(row).and_then(Option::as_ref);
    let source = |group: usize, index: usize| Some(Source { side, group, index });
    let payloads = grabs.clone();
    // A tool lands on any line, a group only between groups.
    let lands = |grab: Option<&Grab>, insert: usize| match grab {
        Some(Grab::Group(_)) => matches!(shown.place(insert), Place::Between(_)),
        Some(Grab::Tool(_)) => true,
        None => false,
    };
    // The line the list's own drag is over this pass, with the dragged row, as its drop test saw it.
    let over = std::cell::Cell::new(None);
    let (rows, letters) = (cx.rows, cx.letters);
    let editing = cx.editor.as_ref().map(|editor| editor.tool);
    let letter = |tool: Tool| if editing == Some(tool) { None } else { letters.get(&tool).map(String::as_str) };
    let out = List::<usize>::new(label(title))
        .min_rows(shown_rows)
        .max_rows(shown_rows)
        // Entries are keyed by position, so a selection would stay on the place a moved row left: the lists select nothing.
        .select(SelectMode::None)
        .drag_scope(DragScope::Grabbed)
        .drag_preview(RowPreview::None)
        .reorder(ReorderRule::new())
        .can_drag(|key| grabs.get(*key).is_some_and(Option::is_some))
        .accepts(|drag: &ListDrag<usize>, _, insert| {
            let takes = lands(grab_at(drag.grabbed).map(|(grab, ..)| grab), insert);
            if takes {
                over.set(Some((drag.grabbed, insert)));
            }
            takes
        })
        .drag_payload(move |drag: &ListDrag<usize>| {
            payloads.get(drag.grabbed).cloned().flatten().map(|(grab, group, index)| Carried { from: side, row: drag.grabbed, at: (group, index), grab })
        })
        .takes_drop(DropKind::new(DropPlace::Between, |carried: &Carried, at: &DropAt<usize>| match at {
            DropAt::Gap { insert, .. } => carried.from != side && lands(Some(&carried.grab), *insert),
            _ => false,
        }))
        .show_items(ui, &shown, &mut |key, _| match shown.entries.get(*key) {
            Some(&Entry::Tool { tool, .. }) => tool_row(tool, rows, letter(tool), ink(*key)),
            Some(Entry::Empty) => ListRow::new(Label::Empty),
            Some(Entry::Foot { last: true, .. }) => ListRow::spacer(),
            _ => ListRow::separator(),
        });
    if let Some(row) = out.shown.iter().find(|row| matches!(shown.entries.get(row.key), Some(Entry::Tool { .. }))) {
        let height = row.rect.height();
        ui.ctx().data_mut(|data| data.insert_temp(row_height_id(), height));
    }
    // Each letter wholly in view takes its double-click, or shows the field that edits it.
    for row in &out.shown {
        if let Some(&Entry::Tool { tool, .. }) = shown.entries.get(row.key)
            && out.response.rect.contains_rect(row.rect)
        {
            letter_spot(ui, row.key, tool, letter_slot(row.rect), cx);
        }
    }
    if let Some(carried) = carried.as_deref() {
        let tools: Vec<(Tool, egui::Rect)> = shown
            .of_grab(&carried.grab, carried.at)
            .into_iter()
            .filter_map(|at| match (shown.entries[at], out.shown.iter().find(|row| row.key == at)) {
                (Entry::Tool { tool, .. }, Some(row)) => Some((tool, row.rect)),
                _ => None,
            })
            .collect();
        ghost(ui, &tools, rows, letters, if side == Side::Extras { RowInk::Muted } else { RowInk::Normal });
    }
    let moved = out.events.into_iter().find_map(|event| match event {
        CollectionEvent::Reorder(EditEvent::Set { after, .. }) => {
            let from = after.keys.first().copied()?;
            // `to` counts the rows without the moved one; the line it was dropped on counts it.
            let insert = if after.to >= from { after.to + 1 } else { after.to };
            // A drag's move names what the drag took; a key move (no drag) takes the row as it is.
            let (grab, group, index) = match held.as_ref().filter(|held| held.row == after.key) {
                Some(held) => (held.grab.clone(), held.at.0, held.at.1),
                None => grab_at(after.key)?.clone(),
            };
            Some(Move { grab, to: side, place: shown.place(insert), from: source(group, index) })
        }
        CollectionEvent::Dropped { at: DropAt::Gap { insert, .. }, payload, .. } => {
            let carried = payload.get::<Carried>()?;
            let (group, index) = carried.at;
            Some(Move { grab: carried.grab.clone(), to: side, place: shown.place(insert), from: Some(Source { side: carried.from, group, index }) })
        }
        _ => None,
    });
    // The framework takes a drop on the line just above or below the dragged row for no move and reports nothing (it
    // reports a real move a pass after the release). There a tool at its group's edge leaves the group as a group of its
    // own; for the only tool of a group that changes nothing, which `apply` leaves as it is.
    let moved = moved.or_else(|| {
        let released = ui.input(|input| input.pointer.primary_released());
        let beside = |&(grabbed, insert): &(usize, usize)| insert == grabbed || insert == grabbed + 1;
        let (grabbed, insert) = over.get().filter(|spot| released && carried.is_some() && beside(spot))?;
        let held = held.as_ref().filter(|held| held.row == grabbed)?;
        let (grab, (group, index)) = (held.grab.clone(), held.at);
        let place = shown.place(insert);
        matches!((&grab, place), (Grab::Tool(_), Place::Between(_))).then(|| Move { grab, to: side, place, from: source(group, index) })
    });
    // A drag that has made its move is done with.
    if moved.is_some() && carried.is_none() {
        ui.ctx().data_mut(|data| data.remove::<Carried>(held_id(side)));
    }
    moved
}

/// A see-through copy of the dragged rows (`tools`, with where the list shows them) as the list draws them, moved with
/// the pointer from where the drag started, so it stays under the pointer where it was grabbed.
fn ghost(ui: &egui::Ui, tools: &[(Tool, egui::Rect)], rows: &Rows, letters: &HashMap<Tool, String>, ink: RowInk) {
    let ctx = ui.ctx();
    let (Some(pointer), Some(origin)) = ctx.input(|input| (input.pointer.latest_pos(), input.pointer.press_origin())) else { return };
    let Some(source) = tools.iter().map(|(_, rect)| *rect).reduce(egui::Rect::union) else { return };
    let copy = Entries { entries: tools.iter().map(|&(tool, _)| Entry::Tool { group: 0, index: 0, tool }).collect(), groups: 1 };
    egui::Area::new(egui::Id::unique("customize-toolbar-drag-copy"))
        .order(egui::Order::Tooltip)
        .interactable(false)
        .fixed_pos(source.min + (pointer - origin))
        .show(ctx, |ui| {
            ui.set_width(source.width());
            ui.multiply_opacity(0.5);
            List::<usize>::new(label(tl!("Dragged tools"))).select(SelectMode::None).show_items(ui, &copy, &mut |key, _| match copy.entries.get(*key) {
                Some(&Entry::Tool { tool, .. }) => tool_row(tool, rows, letters.get(&tool).map(String::as_str), ink),
                _ => ListRow::spacer(),
            });
        });
}

/// The "Show:" row: its label, then one icon-only toggle per [`SHOW`] entry. A toggle's tooltip is its accessible name,
/// and the framework reports it toggled or not; on, the icon sits on the toggle's filled plate, off, it stands alone, so
/// the state reads from the plate's shape as well as its colour.
fn show_row(ui: &mut egui::Ui, lists: &mut ToolLists) {
    let shown = lists.shown();
    Row::new().align(RowAlign::Center).gap(Gap::Tight).show(ui, |ui, _| {
        Text::new(label(tl!("Show:"))).show(ui);
        for (at, ((_, icon, tip), on)) in SHOW.iter().zip(shown).enumerate() {
            let tip = tl!(tip);
            let out = ToggleButton::new(label(tip), Bind::given(on)).icon(IconSpec::svg(IconId::new(icon))).icon_only().tooltip(tip.to_owned()).show(ui);
            if let Some(&picked) = out.value()
                && picked != on
            {
                lists.set_shown(at, picked);
            }
        }
    });
}

impl StackDialog for CustomizeToolbarDialog {
    type Result = Customized;

    fn id(&self) -> DialogId {
        dialog_id("photocraft.customizeToolbar")
    }

    fn show(&mut self, ui: &mut egui::Ui, _stack: &DialogStack) -> Option<DialogResult<Customized>> {
        let mut out = RowsOut::default();
        let CustomizeToolbarDialog { lists, rows, letters, editor, .. } = self;
        let extras = [
            FooterButton::new(label(tl!("Restore Defaults")), DialogRole::Other).stays_open(true),
            FooterButton::new(label(tl!("Clear Tools")), DialogRole::Other).stays_open(true),
        ];
        // The lists take what the window has left after the title, the help text and the Show row (about 240 points), up
        // to 440 and at least 120, so the dialog fits a short window.
        let height = (ui.ctx().content_rect().height() - 240.0).clamp(120.0, 440.0);
        let shown = FormDialog::new(label(tl!("Customize Toolbar")), Bind::bound(&mut *lists))
            .ok_label(label(tl!("Done")))
            .button_place(ButtonPlace::Side)
            .alt_resets(false)
            .extra_buttons(extras)
            .show(ui, |ui, _form, lists| {
                let t = Tokens::get(ui.ctx());
                ui.set_width(640.0);
                ui.add(egui::Label::new(RichText::new(tl!(HELP)).color(t.text)).wrap());
                ui.add_space(8.0);
                // As many rows as the height leaves room for, by the row height the lists drew last pass.
                let shown_rows = shown_rows(ui.ctx(), height);
                // The two lists share the width evenly, so an empty Extra Tools list stands as wide as the Toolbar list
                // and takes drops; sized from their rows they would shrink to their names, and an empty one to nothing.
                let mut dropped = None;
                let mut cx = RowsCx { rows, letters, editor, out: &mut out };
                Row::new().fill().show(ui, |ui, _| {
                    for (side, groups) in [(Side::Toolbar, &lists.toolbar), (Side::Extras, &lists.extras)] {
                        Stack::new().fill().show(ui, |ui, _| {
                            if let Some(mv) = list(ui, side, groups, &mut cx, shown_rows) {
                                dropped = Some(mv);
                            }
                        });
                    }
                });
                if let Some(mv) = dropped {
                    // A drop the lists offered always fits the lists it was offered on.
                    let _ = lists.apply(&mv);
                }
                ui.add_space(8.0);
                show_row(ui, lists);
                true
            });
        // A field its row no longer shows wholly (scrolled away, moved, cleared) cannot lose focus where the edit sees it:
        // the edit ends without committing, and the row shows its letter again.
        if self.editor.is_some() && !out.field_shown && out.ended.is_none() {
            out.ended = Some(false);
        }
        if out.open.is_some() || out.ended.is_some() {
            ui.ctx().request_repaint();
        }
        self.handle(out);
        match shown.picked {
            Some(RESTORE_DEFAULTS) => {
                self.lists.restore_defaults();
                ui.ctx().request_repaint();
            }
            Some(CLEAR_TOOLS) => {
                self.lists.clear_tools();
                ui.ctx().request_repaint();
            }
            _ => {}
        }
        match (shown.accepted, shown.closed) {
            (Some(accepted), _) => Some(DialogResult::Ok(self.customized(accepted))),
            (None, Some(_)) => Some(DialogResult::Cancel),
            (None, None) => None,
        }
    }

    fn confirm(&mut self, _ctx: &egui::Context) -> Option<Customized> {
        Some(self.customized(self.lists.clone()))
    }

    fn json_fields(&self) -> Option<Value> {
        let letters: serde_json::Map<String, Value> =
            Tool::ALL.into_iter().map(|tool| (format!("{tool:?}"), json!(self.letters.get(&tool).map_or("", String::as_str)))).collect();
        Some(
            json!({"__command": "edit.toolbar", "toolbar": self.lists.toolbar, "extras": self.lists.extras, "restored": self.lists.restored, "letters": letters}),
        )
        .map(|mut fields| {
            for ((flag, ..), on) in SHOW.iter().zip(self.lists.shown()) {
                fields[*flag] = json!(on);
            }
            fields
        })
    }

    fn set_json_field(&mut self, ctx: &egui::Context, field: &str, value: Value) -> Result<(), String> {
        match field {
            "move" => self.lists.apply(&Move::from_json(&value)?)?,
            "toolbar" => self.lists.toolbar = parse_groups(field, value)?,
            "extras" => self.lists.extras = parse_groups(field, value)?,
            "restored" => self.lists.restored = value.as_bool().ok_or("`restored` is true or false")?,
            // Each tool's letter as the editor commits it; one refused letter changes none of them.
            "letters" => {
                let Value::Object(letters) = value else { return Err("`letters` maps tool names to a letter, or \"\" for none".to_string()) };
                let before = self.letters.clone();
                for (name, letter) in letters {
                    let result = match (Tool::from_name(&name), letter.as_str()) {
                        (None, _) => Err(format!("`letters`: `{name}` is not a tool")),
                        (Some(_), None) => Err(format!("`letters`: the letter of `{name}` is a string")),
                        (Some(tool), Some(letter)) => self.set_letter(tool, letter),
                    };
                    if let Err(error) = result {
                        self.letters = before;
                        return Err(error);
                    }
                }
            }
            // The Show toggles, by their `edit.toolbar` flag.
            _ => {
                let Some(at) = SHOW.iter().position(|(flag, ..)| *flag == field) else {
                    return Err(format!("the Customize Toolbar dialog has no field `{field}`"));
                };
                let on = value.as_bool().ok_or_else(|| format!("`{field}` is true or false"))?;
                self.lists.set_shown(at, on);
            }
        }
        ctx.request_repaint();
        Ok(())
    }
}

/// Opens the dialog on the stored layout. It needs no document.
pub(crate) fn open(app: &mut PhotocraftApp) -> DialogId {
    let lists = ToolLists::of(&app.session.prefs().toolbar);
    // The reference lists the bare names ("Rectangular Marquee"), without " Tool".
    let rows = Tool::ALL.into_iter().map(|tool| (tool, tl!(tool.label()).trim_end_matches(" Tool").to_string())).collect();
    let letters: HashMap<Tool, String> = Tool::ALL
        .into_iter()
        .filter_map(|tool| crate::tool_shortcuts::shortcut(app, tool).filter(|letter| !letter.is_empty()).map(|letter| (tool, letter)))
        .collect();
    let taken = taken_letters(app);
    let dialog = CustomizeToolbarDialog { lists, rows: Arc::new(rows), opened: letters.clone(), letters, taken, editor: None, alert: None };
    app.framework.dialogs.open(dialog)
}

/// The dialog's result pump (a `TAKERS` row). A refused letter's alert opens over the dialog. Done makes the two lists
/// the toolbar's layout and writes the four Show flags as the Show row shows them (all on after Restore Defaults); the
/// single-tool `hidden` list is cleared, so the lists say everything (a tool it held is already in Extra Tools here).
/// The changed letters go through `edit.keyboardShortcuts`; a letter back at the tool's default drops the override, so the tool keeps its group's Shift cycling. No history state.
pub(crate) fn take(app: &mut PhotocraftApp, _ctx: &egui::Context) {
    if let Some(dialog) = app.framework.dialogs.get_mut::<CustomizeToolbarDialog>()
        && let Some(message) = dialog.alert.take()
    {
        let parent = dialog.id();
        app.framework.dialogs.open_child(HostedAlert::new(Alert::new(tl!(TITLE), message)), parent);
    }
    while let Some(result) = app.framework.dialogs.take::<CustomizeToolbarDialog>() {
        let DialogResult::Ok(Customized { lists, letters }) = result else { continue };
        let mut params = json!({"toolbar": lists.toolbar, "extras": lists.extras, "hidden": []});
        for ((flag, ..), on) in SHOW.iter().zip(lists.shown()) {
            params[*flag] = json!(on);
        }
        let mut done = app.run("edit.toolbar", params).map(|_| ());
        if done.is_ok() && !letters.is_empty() {
            // A command other than a tool may have taken a letter while the dialog was open (a shortcut set over the
            // control channel): the letter is refused now, with the same alert as at the edit, and the write takes no
            // key away from another command (`removeConflicts: false`).
            let taken = taken_letters(app);
            let mut refused = None;
            let mut set = serde_json::Map::new();
            for (tool, letter) in letters {
                if let Some((c, command)) = letter.as_deref().and_then(|l| l.chars().next()).and_then(|c| taken.get(&c).map(|command| (c, command))) {
                    refused.get_or_insert_with(|| in_use(c, command));
                    continue;
                }
                let id = crate::tool_shortcuts::id(tool);
                // `null` drops only the letter's override, so the tool keeps its alternate keys and, back at its
                // default, its group's Shift cycling; `reset` would take the alternates too.
                if letter == crate::tool_shortcuts::default(tool) {
                    set.insert(id, Value::Null);
                } else {
                    set.insert(id, json!(letter.unwrap_or_default()));
                }
            }
            done = app.run("edit.keyboardShortcuts", json!({"set": set, "removeConflicts": false})).map(|_| ());
            if let Some(message) = refused {
                crate::dialogs::alerts::show(app, Alert::new(tl!(TITLE), message));
            }
        }
        if let Err(error) = done {
            crate::notices::error(app, error.to_string());
        }
    }
}

#[cfg(test)]
#[path = "../../customize_toolbar_dialog_tests.rs"]
mod customize_toolbar_dialog_tests;

#[cfg(test)]
#[path = "../../customize_toolbar_drag_drop_tests.rs"]
mod customize_toolbar_drag_drop_tests;

#[cfg(test)]
#[path = "../../customize_toolbar_inline_shortcut_tests.rs"]
mod customize_toolbar_inline_shortcut_tests;

#[cfg(test)]
#[path = "../../customize_toolbar_show_row_tests.rs"]
mod customize_toolbar_show_row_tests;
