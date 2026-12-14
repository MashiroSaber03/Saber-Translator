# UI design system

## Themes

| Theme | Intent |
|---|---|
| Pro | Photoshop-style Spectrum dark: flat charcoal panels (#323232), dark tab strips, Spectrum blue accent (#378ef0), pill buttons, checkboxes, compact 12 px type |
| Pro Medium | Photoshop-style medium-gray panels and a dark canvas |
| Studio | Dark studio style: near-black, rounded cards, pill tabs, violet accent, toggles |
| Studio Light | Studio on light surfaces |
| Classic | Windows-2000 bevels, square corners, navy selection |
| Adwaita | GNOME's libadwaita light palette on the Studio layout: white header bar and cards on a grey sidebar, GNOME blue accent (#3584e4), 6 / 9 / 12 px radii, grey (not red) close button |
| Adwaita Dark | The libadwaita dark palette on the same layout |
| Solarized Dark | Ethan Schoonover's Solarized palette: base03 canvas, base02 panels, base0 text, Solarized blue accent |
| Breeze Light | An adaptation of KDE Plasma's Breeze Light on the Studio layout: cool light blue-grey surfaces a few levels from Breeze's so the app blends into a Plasma desktop, Breeze-style blue accent, 5 px radii, red close button on hover; text and status colours are darker than Breeze's for contrast |
| Breeze Dark | The same for Breeze Dark: cool dark blue-grey surfaces (darkest canvas, then dock, cards, chrome and controls) near Breeze's, blue accent, 5 px radii; secondary text and status colours are lighter than Breeze's for contrast |
| Soft Dark | Low-contrast dark on the Studio layout: muted violet-grey surfaces (never near-black), softened off-white text, periwinkle accent, generous 7/10/14 px radii; text still holds 4.5:1 on every surface (`theme.rs` tests) |
| Soft Light | The light counterpart: pale violet-grey surfaces, softened dark-violet text instead of black, periwinkle accent, the same radii |

Both Breeze themes are our own values close to Plasma's (not a copy of its colour schemes) and put text readability first: every text colour holds 4.5:1 on every surface and on hovered, pressed and selected states (`theme.rs` tests), so their secondary text, accent and status colours are darker (Light) or lighter (Dark) than Breeze's own, and the primary button is a deeper blue with white text.

Edit → Preferences → Interface shows an Appearance Mode selector (Sync with system, Dark, Light) above separate light and dark theme cards with PhotoCraft editor previews and radio choices. Auto is opt-in and follows the operating system while the app is running. On Linux it reads the desktop portal once and then listens for its `SettingChanged` signal (no polling, and the UI repaints only when the value changes); `gsettings` runs at most once at start-up, by absolute path, when the portal gives no answer. A missing system appearance falls back to Dark. New installs keep Photoshop's default: Dark mode with Pro Medium (Pro Light is the saved light theme). Existing saved single-theme preferences migrate to a fixed Dark or Light mode with their chosen theme. Window → Appearance → Next Mode cycles Auto → Light → Dark. Window → Theme and `ui.set {"theme":"classic"}` select a theme and fix the mode to its light or dark family.

Window → Theme and macOS PhotoCraft → Appearance also offer Sync with system. Its checkmark follows the saved Auto mode rather than the displayed palette; choosing a manual theme selects its fixed appearance mode.

The toolbar's foreground and background colour chips follow the `Tokens::round_chips` flag. Pro and Classic leave it off and draw Photoshop's overlapping squares with Default Colors and Switch Colors above them. Studio, Studio Light, Solarized Dark, Adwaita, Adwaita Dark, Breeze Light, Breeze Dark, Soft Dark and Soft Light (the Studio-layout themes) turn it on and draw large round chips with a curved Switch Colors arrow centred right under them, its heads touching the chips: stacked vertically in one tool column, with Default Colors at their top-right, and side by side in two tool columns, with Default Colors at the toolbar's left edge. Another non-Pro theme can opt in by setting the flag.

## Rules

- **Colours and radii come from tokens.** Read them with `Tokens::get(ctx)`; never hard-code a colour in a widget.
- **Shared widgets are framework components:** `Section` and `PaneFrame` (panel group), `TabStrip`, `NumberField`, `Slider`, `Switch`/`Checkbox`, `Button`, `Select` (with a chevron icon), `Divider`, `FooterBar`, `LabelColumn`/`Field`, `ColorChoice`/`Swatch`, `AngleDial`.
- **A label never overflows its row.** Wrap by default. Beside a fixed-width control, or anywhere the row cannot reflow, use `Text` elision with a maximum width: a longer translation shrinks with `…` and shows the full string on hover instead of running over its neighbours (#3580). A *redundant* caption may be dropped on a narrow dock where its control already carries the meaning (e.g. the Layers lock icons); an *essential* one elides. This mirrors Photoshop: a fixed layout with elision and tooltips, not per-locale reflow. A dialog's right-aligned label column ("Width:", "Contents:" in front of the fields) uses `LabelColumn` with a `Field` per row: the column widens to the longest translation up to a cap that still leaves room for the fields, and elides past it (#9635). Never paint a right-aligned label without bounding it on the left.
- **Icons:** Lucide SVGs in `assets/icons` (ISC licence), embedded via `icon_data.rs`. Regenerate that file when you add icons.
- **Fonts:** Inter (UI) and JetBrains Mono (numbers), both OFL. Named families `medium` and `semibold` are available via `theme::medium()` and `theme::semibold()`.
- **Photoshop layout grammar (Pro):**
  - Essentials dock order: Color | Swatches, then Properties | Adjustments, then Layers | Channels | Paths (Layers fills the remaining height).
  - Options-bar labels end with a colon ("Size:").
  - Document tabs read "name @ 12.5% (RGB/8)".
  - Toolbar tool groups carry a corner triangle.
- **Verify every visual change** with `ui.screenshot`, at several window sizes and in every theme.

## Panel and dialog layout

Every panel and dialog follows these rules (#20806), so rows line up and the space between them is the same
everywhere. Values are the compact size set; every one is a theme token, never a number written in a panel.
`crates/ui-egui/src/app/sizes.json` holds PhotoCraft's overrides of the craft-libs values
(`crates/theme/sizes/*.json` there). The last column says where the framework does not give the rule's value
by itself yet; those rows are items of #20806.

| Rule | Value (compact) | Token | Component | Today |
|---|---|---|---|---|
| Base unit: every gap and pad is a multiple of it | 4 | | | |
| Panel inset, left and right | 12 | `space.pad.regular` | `PaneFrame` (`Pad::Regular`) | 8: the compact `space.pad.regular` |
| Control height | 24 | `size.control.md` | `Field`, `Select`, `NumberField`, `LinkedFields` at `ControlSize::Md` | as the rule |
| Space between rows (row pitch 32) | 8 | `space.gap.item` | `FieldGroup::gap(Gap::Item)` | `FieldGroup` defaults to `Gap::Row` (4); set `Gap::Item` |
| Label column to its controls | 8 | `space.gap.item` | `FieldGroup` label column (`LabelGap`) | 4: `LabelGap::Inline` (`space.gap.inline`) |
| Two controls sharing a row | 12 | `space.gap.section` | `Row::fill_width().gap(Gap::Section)` | `Row` defaults to `Gap::Row` (4); set the gap |
| Icon toggles in a group | 4 | `space.gap.inline` | `Row` of icon toggles | as the rule (`Gap::Row` is also 4) |
| Icon toggle | 24 x 24 | `size.button` | `ToggleButton::icon(..).icon_only()`, `IconButton` | as the rule |
| After a section header | 8 | `space.gap.item` | `Section::header_gap` | `Section` defaults to `Gap::Tight` (2) |
| After a section's last row | 12 | `space.gap.section` | `Section` | no setting yet |
| Dialog body pad | 16 | `space.pad.dialog` | `DialogFrame` (`Pad::Dialog`) | as the rule |
| OK and Cancel the same width | widest label, at least 84 | `size.dialog.button` | `FooterBar` | each button is at least 84 wide, not equal (#20855) |

- **Panels use the inspector scheme, dialogs the form scheme.** A dock panel's body runs under
  `LabelScheme::Inspector` (the `Inspector` pattern sets it, `FieldGroup::labels` sets it for a group): labels
  without a colon at the row's start, controls that fill the row. Dialogs keep `LabelScheme::Form`: labels end
  with a colon.
- **Every control has a visible label** in the label column: a word (Mode, Fill), a short word
  (`LabelKind::Short`) or a glyph (`LabelKind::Glyph`: W, H, X, Y). The accessible name starts with the visible
  label. The one exception is a short word that another control in the window already uses as its name: the
  colour-mode dropdown shows "Mode" but is named "Color Mode", because the options bar's blend dropdown is
  "Mode". The name must still contain the visible word. A row leaves its label out
  (`LabelKind::Hidden`, keeping the column) only when it continues the row above, as the bit-depth dropdown
  under Mode does.
- **One label column per section:** put the section's rows in a `FieldGroup`, which makes every beside label as
  wide as the widest. `LinkedFields` captions don't join that column yet (#20808).
- **Controls fill the row.** A single control runs from the control column to the right inset; two controls
  (W | X) split it into two equal columns. `Row::fill_width` only sizes the row: its room is shared equally
  among the children that fill (`Component::fills`), and every other child keeps its measured width. A child
  fills when it is given `.sizing(Sizing::FillWidth)` (or `Sizing::Fill`), or is a container built to fill such
  as `Stack::fill_width()`. `Field` fills by default (`Field::new` sets `Sizing::FillWidth`); a `Field` that must
  keep its measured width needs `.sizing(Sizing::Content)`. `LinkedFields`, `Button` and the other controls do
  not fill by default: give each one that must take its share, or the whole width of its column,
  `.sizing(Sizing::FillWidth)`.
  In a panel no control picks its own width; fixed-size controls (a swatch, an icon toggle) keep theirs.
- **Toggles are icons:** 24 x 24 icon toggles with a tooltip and a translated accessible name, in groups. A
  text button is for an action that opens something ("New Guide..."), and only when there is no icon for it.
  Icon names are the semantic names of craft-libs `crates/ui-contract/icons/icons.toml` (`orientation_portrait`,
  `grid_small`), not file names.
- **Sections:** `Section` with its chevron and title, a rule above every section but the first.
- **Facts are text:** a read-only value is one muted "Label: value" line at the inset
  (`Text` with `Shade::Muted`: "Resolution: 72 pixels/inch"), not a disabled field.
- **Disabled controls keep their place**, greyed at the same size, so the layout does not jump when they
  turn on.
- **Dialogs:** labels in one right-aligned column (`LabelColumn` with a `Field` per row), the dialog pad
  around the body, the footer from `FooterBar` at the bottom right, or a button column on the right where the
  reference application has one; Preview sits under the buttons.
- **A PR that changes a panel or dialog** includes before and after screenshots in its description, alongside a
  short list or an excerpt from the accessibility tree. Show each changed control's role and name and how the
  name follows the visible-label rule above. If the short-label exception applies, show the visible word in the
  accessible name and identify the other control that already uses that word as its name.

## Adding icons

```sh
curl -sfL -o assets/icons/<name>.svg https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/<name>.svg
# regenerate the embedded table
{ printf '%s\n' '//! Lucide icons (ISC licence), embedded and tinted at runtime.' '' 'pub static ICONS: &[(&str, &[u8])] = &['; \
  for f in assets/icons/*.svg; do n=$(basename $f .svg); echo "    (\"$n\", include_bytes!(\"../../../assets/icons/$n.svg\")),"; done; echo '];'; } \
  > crates/ui-egui/src/icon_data.rs
```

## Interaction models (match Photoshop CC)

| Feature | Module | Behaviour |
|---|---|---|
| Type tool | `type_tool.rs` | Click: point text with the placeholder "Lorem Ipsum" selected. Drag: paragraph box. Inline caret and selection drawn from the text engine layout. ⌥/⌘ word and line navigation, ↩ newline, ⌘↩ or Esc commits, a click outside commits. One history step per session (`coalesce`). A new layer is named after its text; an empty one is deleted. |
| Free Transform | `transform_tool.rs` | ⌘T. Corners and edges scale proportionally (⇧ frees them: an edge then stretches one axis); ⌥ scales about the reference point; ⌘-corner distorts; dragging outside rotates (⇧ snaps to 15°); dragging inside moves. Preview = document without the moving pixels + a textured 24×24 mesh. ↩ or a double-click commits via `edit.transform {rect, quad}`. With several layers selected one box frames and moves them all (`layers`; the Background is left out, Warp is one layer at a time). |
| Quick layer pick | `quick_pick.rs` | macOS: ⌘⌥⌃-click with any tool selects the topmost visible layer with pixels under the pointer (`layer.pickAt`) without switching tools; the drag and release are swallowed. Windows/Linux have no third modifier distinct from the ⌃⌥ brush resize, so the gesture is a no-op there (use the Move tool's Auto-Select). A failed pick is a status-bar error. |
| Layers rows | `panels.rs` | Double-click: on the name renames in place; on the Background makes it a normal layer; on an adjustment or fill thumbnail opens its Properties; on a Smart Object thumbnail opens its contents (Edit Contents); anywhere else on the row opens Layer Style. |
| Paint Bucket cursor | `canvas.rs`, `tool_cursor.rs` | The standard bucket cursor has the same dark/light, open-centre crosshair as the Gradient tool, just below and to the right of its drop. The crosshair centre is the exact fill/click target; the bucket image sits above-left of that point. The shared cursor primitive rasterizes the existing styled bucket SVG and crosshair into one cached bitmap with that centre as its exact hotspot. Native desktop uses the entire image as the OS cursor, so its bucket and crosshair move together independently of the frame rate; there is no separate bucket overlay. The web and scaled Wayland paint the same unified image in one frame. A rasterization failure keeps its concise error message in the dialog and status bar; its diagnostic backtrace goes to the log once when the failure is cached. Precise Other Cursors selects the crosshair alone, Caps Lock toggles that choice, and Alt/Option samples with the Eyedropper. |
| Layer masks | `panels.rs` | Clicking the mask thumbnail targets the mask (corner-bracket frame; the tab reads "Layer, Layer Mask/8"). Brush, eraser (paints background colour), gradient, bucket and moving the selected pixels (⌘-drag, `select.float`; the hole takes the background colour) then send `"target": "mask"`. Adjustment and fill layers target their mask automatically. |
| Channels selection | `channels_panel.rs` | Load channel as selection in the footer follows the highlighted channel row. When the active layer mask is targeted for painting while the underlying channel view remains Composite, it loads that layer mask; otherwise it loads the selected composite, color, alpha or vector mask channel. |
| Path thumbnails | `vector_ui.rs` | Ctrl/Cmd-click the thumbnail of a Work Path, saved path or layer path to load it as a selection; Shift adds, Alt subtracts, Shift+Alt intersects. Clicking the row name only selects the path. |
| Levels / Curves | `tone.rs` | Histogram of the image *below* the adjustment. Curves: click to add a point, drag out to delete. Every change is a coalesced `layer.setAdjustment`, so one drag = one undo step and the canvas updates at full resolution on the GPU. |
| Radial Blur: Zoom | `filter_dialog/zoom_center.rs` | A ray diagram to the left of Center X/Y sets the centre by click or drag. Diagram, sliders and numeric fields share the same coordinates; arrow keys on the diagram step by 0.01. Ray lengths follow Amount, and the existing image preview follows every edit. OK applies the filter; Cancel discards the edits. |
| Shape Stroke Options | `shape_stroke_ui.rs`, `vector_ui.rs` | Direct editing: valid changes apply immediately, with one numeric drag per undo step in Properties. Escape/outside click closes the popup and retains changes; a child dropdown keeps the parent open. The options bar sets new-shape defaults; Properties edits the selected shape. |

Shape Stroke Options (updated 2026-10-11) sizes to its content and scrolls only when necessary.
It has no Apply/Cancel footer. Solid, Dashed and Dotted are full clickable rows with line
samples and visible selection; opening the editor alone never changes a shape. Invalid pending
numeric input leaves the last valid style in effect. Fill and Stroke use clickable swatches
that open Photoshop's paint popover (paint types, Color Picker button, Recently Used Colors, swatch
folders, the Gradient tab; updated 2026-10-27), preserving alpha and offering No Color. Every other colour swatch
(`ColorChoice`/`Swatch`: Photo Filter, Black & White tint, Gradient Map stops, Content-Aware
Fill overlay, Filter Gallery glow, Save for Web colour table) opens the full Color Picker dialog,
never egui's built-in picker. The style
button remains available when no stroke is set; deliberately choosing a stroke colour or
style enables a 3 px stroke. Colours, borders and selection treatments come from theme tokens.
These tool defaults are serde state, but are not restored across app restarts. See
[`shape-strokes.md`](shape-strokes.md) for geometry, colour-management and persistence limits.

While editing type, hold Ctrl (Windows/Linux) or Command (macOS) for an oriented transform
frame. Drag inside to move, a corner to scale (Shift keeps proportions; Alt/Option scales about
the reference point), a middle handle to skew, or just outside the frame to rotate (Shift snaps
to 15°). Drag the reference point to move the rotation centre. These Type gestures follow
[Adobe's type guide](https://helpx.adobe.com/photoshop/using/creating-type.html), independently
of the Free Transform preference: Ctrl/Cmd never distorts a Type corner.

Without Ctrl/Cmd, paragraph handles resize the container and reflow its text. Temporary
transforms keep its logical dimensions and all character/paragraph styles. A drag begun with
Ctrl/Cmd owns the pointer until button release, even if the modifier is released first. Its
preview does not change the document; release applies one coalesced `type.edit`, and typing
continues in the same layer. Escape during a drag cancels that preview; focus loss or changes
to its source also discard it. Holding the modifier, moving the reference point, or returning
the pointer to its start creates no history entry. Ctrl/Cmd+T while typing still toggles the
Character panel.

Where the font lacks a symbol (e.g. ∠ ↦ ▔), draw it with the painter or use a Lucide icon; never ship
missing-glyph boxes. Check every new panel with the offscreen snapshot tool (`docs/development.md`).

## Title bar

The app's top bar (`panels::title_bar`) starts with the brand mark (the app icon, `brand.rs`), then the menus and the document title, like Photoshop's Ps tile and menu row. Nothing else sits at its far end: the workspace switcher, command search and appearance mode live in Window › Workspace, Edit › Search and Window › Appearance.

- **Windows and Linux:** the window has no OS decorations, so there is one bar, not two stacked. The top bar is the title bar (`titlebar.rs`): Minimize, Maximize/Restore and Close (red on hover, `caption_close` tokens) sit flush in the window's top-right corner, the free gap between the menus and the caption buttons drags the window and a double-click there maximizes it, and invisible 5 pt edges (12 pt corners) resize it. Close runs File › Exit, so unsaved documents are asked about first.
- **macOS:** the traffic lights sit over the integrated title strip (`integrated_titlebar`).

## Compact tool controls

The toolbar scrolls its tool rows when two columns still exceed the available height. Foreground
and background colours stay visible below those rows, together with the Quick Mask and Screen
Mode controls in every theme. Long options rows scroll horizontally. Both scrollers bring newly focused
controls into view and retain the existing tool actions and popups.

The offscreen regression fixture uses production panels, fonts and SVG loaders across every
theme, 800×480 and 1280×720 point viewports, and 1×, 1.5× and 2× display scales. To retain its
60 initial/scrolled PNGs while running the compact geometry and interaction checks:

```sh
CRAFT_UI_VISUAL_FIXTURES=/tmp/photocraft-compact cargo test -p photocraft-ui-egui --lib compact_visual_regressions -- --nocapture
```

Keyboard tests clear the configurable `window.togglePanels` canvas shortcut through preferences,
then send normal Tab and Space events through the app's shortcut dispatcher. They exercise
focus traversal and activation with that nondefault binding; default canvas Tab still toggles
panels. These offscreen checks do not establish native window or platform input acceptance.

## Menus

Horizontal and vertical ruler ticks, labels and pointer markers are clipped to their respective
strips. Their intersection is a clear origin square, including when the view is panned, flipped
or rotated; the origin square retains its ruler-unit context menu.

An embedding application's `panels.menu_bar` flag belongs to its current session. Restoring a
saved workspace or remembered panel layout preserves it, including when the serialized layout
contains its value. Panel visibility, dock layout, tabs and Timeline
visibility follow the saved layout.

The Pro status bar's Document Dimensions readout follows Preferences › Units & Rulers › Rulers,
including changes made from a ruler's context menu. It uses the document resolution for physical
units, each side's own extent for percentages and the selected point-size convention for points
and picas. The readout retains the document's pixels-per-inch value.

`menu_catalog.rs` holds Photoshop's menu tree (standard command names, order, separators, default shortcuts). Items whose id matches an engine or UI command are live; others render disabled until implemented. Give new commands the catalogue's id (for example `image.imageSize`) and they light up in the right place automatically.

Menus never run off the window: the menu bar's menus and submenus scroll with arrows (`menu_nav::level`), and long right-click menus (Layers, canvas tools, Channels, Paths, document tabs) use framework menu strips, so they move up to fit and scroll only when taller than the visible window.

## Automation for visual checks

Use `ui.click {x,y}`, `ui.move`, `ui.key` and `ui.type` (synthetic input in screen points) to open menus, popups and context menus, then `ui.screenshot`.

## Font menus

The Type options bar, Character panel, Character/Paragraph Style editors and Glyphs panel
share a searchable family picker. Each visible row shows an `AaBbCc` sample rendered by
PhotoCraft's text engine in that family (script/symbol fonts use characters they support). A family whose face also covers Arabic (alef, lam, meem, ain and the sample letters) shows a short `أبجد هوز` sample left of it, shaped right-to-left by the same engine; its row reserves the extra width once that row has been painted, and Latin-only families are unchanged.
Samples are cached with a bounded cache and follow display scale and theme text colour.
Builds without system fonts preview the bundled fonts.
While the menu is open, Up/Down applies the previous/next matching family and scrolls it into
view; Enter accepts the selection and closes the menu. Escape closes it, keeping already
applied changes (Edit › Undo restores text-layer font changes).

## Preferences

Preferences has **Apply**, **OK** and **Cancel**. Apply saves the edited sections and keeps the
dialog open; it is disabled when the values match the saved preferences. OK saves and closes.
Cancel discards only changes made since the last successful Apply. A failed Apply leaves the
draft open for correction. Settings marked for the next launch still require a restart.
On Windows and Linux, System Title Bar displays “Applies at next launch.” beneath its checkbox,
including before editing and after Apply. Saving this preference does not restart the app or
change the current window's decorations; the next launch reads the saved choice.

## High DPI and 4K displays

Edit → Preferences → Interface → UI Scale applies immediately. Auto follows the operating
system's display scale, including fractional scales such as 125%, 150% and 175% (on Linux,
Wayland's fractional scale or X11's `Xft.dpi`), and updates when the window moves between
monitors. A 4K display the system runs at 100% stays at 100% (#1278). The fixed choices (75% to
300%) set an absolute UI scale, for example 200% on an unscaled 4K display, with 105%, 110%,
115% and 120% for finer control between 100% and 125%. Canvas zoom shortcuts
continue to control the document independently of UI scaling.

On a Wayland session with a fractional display scale, the interface is sharp only in a native
Wayland window, where the window is drawn at the display's physical resolution
(`wp_fractional_scale_v1`). Through Xwayland the compositor enlarges a lower-resolution window, so
everything is blurred and looks larger than the chosen scale (#1072). A pen works in the native
Wayland window (tablet-v2, #639). The window opens through Xwayland with Preferences › Performance ›
Linux display server = X11, or with `WAYLAND_DISPLAY=` cleared; those are also the ways to get file drag and drop, which
native Wayland lacks (#386). Sharp text or drag and drop: on such a desktop it is one or the other
until winit supports Wayland drops.

Interface → UI Font Size changes interface text independently of UI Scale and canvas zoom.
Tiny, Small (the default), Medium and Large use 10/12, 1, 14/12 and 16/12 of the theme's original
font sizes, preserving the relative sizes of headings, captions and numeric fields. Apply or OK
updates text immediately; the choice persists across launches and theme changes. CJK fallback
fonts use the same size, including fonts loaded after the preference changes.

## Localisation

Strings in code stay English and are the default lookup keys. `crates/ui-egui/src/i18n.rs` maps
them to display text at render time through the `craft-i18n` crate, from the catalogs of
storytold/craft-i18n (`locales/<code>/photocraft.tsv` over the shared `common.tsv`), embedded at
build time from the commit in `craft-i18n.rev`. Command ids, menu paths used for logic, the control channel,
the CLI and MCP always use the English ids and labels.

Languages shipped (`complete_menus` marks a catalog that covers every menu string and `tl!` literal;
`cargo xtask i18n-report` lists what each catalog lacks):

- English (`en`), the source language.
- Japanese (`ja`), complete.
- Simplified Chinese (`zh-hans`; see [`localization-zh-hans.md`](localization-zh-hans.md)), complete.
- Traditional Chinese (`zh-hant`), complete, in the vocabulary used in Taiwan; `zh-TW`, `zh-HK`,
  `zh-MO` and `zh-Hant-*` locales all resolve to it. The resolver distinguishes the two Chinese
  scripts, so neither catalog is shown to the other script's locales.
- Spanish (`es`), complete.
- Russian (`ru`), complete, with three plural forms (`one|few|many`, CLDR).
- Korean (`ko`), complete, with one plural form.
- French (`fr`), complete, with two plural forms (0 and 1 use the singular).
- Czech (`cs`), complete, with three plural forms.
- Indonesian (`id`), complete, with one plural form.
- Azerbaijani (`az`, Latin script), complete, with two integer plural forms (1 / other).

- `tr(lang, s)` plain strings; `tr_ctx` when one English word needs different translations;
  `tr_id(lang, command_id, label)` for menu items (keyed by command id, English label as the
  fallback); `trn(lang, n, one, other)` for plurals; `fmt` fills `{name}` placeholders, which
  translators may reorder.
- The language is Preferences › Interface › Language (`interface.language`: `auto` or a language
  code; `auto` follows the system locale, an unknown code falls back to `auto`).
- Language changes apply without a restart; Preferences previews the chosen language until
  Apply or OK commits it. Cancel restores the committed language. Regional preference tags
  resolve through the same locale matcher. See [`localization.md`](localization.md).
- To add a language: craft-i18n gets `locales/<code>/photocraft.tsv` (with its `@id
  language.name` row), and PhotoCraft one row in `i18n::LANGUAGES`. The dropdown and locale
  matching pick it up; craft-i18n's checker keeps the rows well-formed (no duplicates, placeholders
  and ellipses agree, plural form counts). Set `complete_menus` once every menu string is
  translated. A language with more plural forms lists them all in `@plural` entries, one per CLDR
  category (Russian: `one|few|many`).
- Translations are clean-room: written from the meaning of the English text in ordinary vocabulary,
  never from another product's localisation resources.

Localised so far: menus, the command palette, dialogs and panels (literals wrapped in `tl!("…")`;
components such as `Checkbox`, `Slider`, `Select` and `Button` translate their labels
themselves). A string with no entry in a catalog shows in English; `cargo xtask i18n-report`
lists the missing strings per language, and `cargo xtask ci` prints that list without failing.
Not translated: status-bar
messages and errors (they stay English, also for agents), names that are user data (layers, styles,
documents), strings assembled with `format!` that were not converted to `fmt`/`trn`. Not done yet:
right-to-left layout inside panels and dialogs (the shell mirrors, `direction.rs`),
locale-aware number and date formats, automatic language detection on the web build (native
builds read `LANG`/`LC_*`, the macOS preferred languages and the Windows user locale).

Camera Raw has explicit coverage for all ten available languages, including Korean and
Simplified Chinese. Its contextual `cameraRaw` entries distinguish tonal regions,
colour-band names and font-weight Light. The title uses a `{layer}` placeholder; user layer
names and the universal RGB/Lab channel symbols stay unchanged. Collapse IDs use English
source keys, so switching languages preserves open sections. Mixer tabs wrap within the
panel width. Shell language-switch tests check that the panel draws in the selected language.

Native CJK font fallback follows the selected UI script and resets its cache when switching
languages; font delivery on the web remains separate work.

## Arithmetic in numeric fields

Click a numeric value and type an expression, then press Enter or move focus to finish.
Numeric fields accept `+`, `-`, `*`, `/`, remainder `%`, powers `^` or `**`, parentheses,
scientific notation, and `pi` / `tau`. For example, `1920/2` gives `960`, and `(30+15)*2`
gives `90`. Shared value fields apply plain numbers live and arithmetic when editing
finishes, preserving rounded/integer workflows. Field limits and integer rounding
still apply; invalid expressions, division by zero, and non-finite results are rejected.
Expressions are evaluated locally as arithmetic, never as scripts.
