use super::{Document, EngineError, FindCursor, LayerContent, LayerId, Result, Session, Value, bad, bool_or, json, layer_param, str_or};

use photocraft_doc::LayerPath;

#[cfg(test)]
#[path = "find_replace_hidden_tests.rs"]
mod hidden_tests;

// ------------------------------------------------------------------ Find and Replace Text

/// The history state of every replacement, as in the reference application. The window passes one `coalesce` key
/// per session, so all its replacements share one state.
const HISTORY_NAME: &str = "Find Replace";

/// In text-edit mode the replacements join the typing session's state (#14670).
const TYPE_EDIT_NAME: &str = "Edit Type Layer";

/// The most characters Find What and Change To hold, as in the reference application (#18269).
pub const FIELD_MAX_CHARS: usize = 255;

/// Text-edit mode (#14670): the window was opened while a type layer is edited. The search covers that layer alone
/// and starts at the caret. `from..to` is the selection the caret ends, in bytes.
struct TypeEdit {
    layer: LayerId,
    from: usize,
    to: usize,
}

/// The `caret` (and `anchor`) params, character indices into the `layer`'s text: `None` outside text-edit mode.
fn type_edit(s: &Session, p: &Value) -> Result<Option<TypeEdit>> {
    let cmd = "edit.findAndReplaceText";
    let Some(caret) = p.get("caret") else {
        return if p.get("anchor").is_some() { Err(bad(cmd, "`anchor` needs `caret`")) } else { Ok(None) };
    };
    let index = |key: &str, v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| bad(cmd, format!("`{key}` must be a character index")));
    let caret = index("caret", caret)?;
    let anchor = p.get("anchor").map(|v| index("anchor", v)).transpose()?.unwrap_or(caret);
    let layer = layer_param(s, p)?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let text = text_of(doc, layer).ok_or_else(|| bad(cmd, "the `layer` of a `caret` is not a type layer"))?;
    let byte = |key: &str, chars: usize| {
        text.char_indices().map(|(i, _)| i).chain([text.len()]).nth(chars).ok_or_else(|| bad(cmd, format!("`{key}` {chars} is past the end of the text")))
    };
    let (anchor, caret) = (byte("anchor", anchor)?, byte("caret", caret)?);
    Ok(Some(TypeEdit { layer, from: anchor.min(caret), to: anchor.max(caret) }))
}

/// Byte ranges of `find` in `text` (case-insensitive unless `case`; whole words only with `whole`).
pub fn find_matches(text: &str, find: &str, case: bool, whole: bool) -> Vec<(usize, usize)> {
    find_matches_with(text, find, case, whole, false)
}

/// [`find_matches`], and with `ignore_accents` a letter matches its accented forms: each character is
/// compared by its canonical decomposition with the combining marks dropped ("cafe" finds "café").
/// A match then never starts on a combining mark and takes the marks after its last letter, so a
/// replacement leaves no stray accent on decomposed text.
pub fn find_matches_with(text: &str, find: &str, case: bool, whole: bool, ignore_accents: bool) -> Vec<(usize, usize)> {
    use unicode_normalization::char::{decompose_canonical, is_combining_mark};
    if find.is_empty() {
        return Vec::new();
    }
    let norm = |c: char| -> String {
        let mut out = String::new();
        let mut push = |c: char| {
            if case {
                out.push(c);
            } else {
                out.extend(c.to_lowercase());
            }
        };
        if ignore_accents {
            decompose_canonical(c, |d| {
                if !is_combining_mark(d) {
                    push(d);
                }
            });
        } else {
            push(c);
        }
        out
    };
    let needle: String = find.chars().map(norm).collect();
    if needle.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let first = text[at..].chars().next();
        if ignore_accents && first.is_some_and(|c| norm(c).is_empty()) {
            at += first.map_or(1, char::len_utf8);
            continue;
        }
        // Compare char by char so case folding that changes byte lengths stays aligned.
        let mut hay = String::new();
        let mut end = at;
        for (i, c) in text[at..].char_indices() {
            if hay.len() >= needle.len() {
                break;
            }
            hay.push_str(&norm(c));
            end = at + i + c.len_utf8();
        }
        if hay == needle {
            if ignore_accents {
                end += text[end..].chars().take_while(|c| norm(*c).is_empty()).map(char::len_utf8).sum::<usize>();
            }
            let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
            // Ignoring accents, a mark before the match belongs to the letter it follows.
            let before = text[..at].chars().rev().find(|c| !ignore_accents || !norm(*c).is_empty());
            let after = text[end..].chars().next();
            if !whole || (!word(before) && !word(after)) {
                out.push((at, end));
                at = end;
                continue;
            }
        }
        at += first.map_or(1, char::len_utf8);
    }
    out
}

fn type_layers(doc: &Document) -> Vec<LayerId> {
    // Layers panel order: bottom to top (upward), with group contents in stack position.
    all_text_layers(doc).filter(|(path, _)| blocked(doc, path).is_none()).map(|(_, id)| id).collect()
}

/// Index in `layers` to start a new round from `active` (going upward in `doc.walk()`).
fn start_index(doc: &Document, layers: &[LayerId], active: Option<LayerId>) -> usize {
    let Some(aid) = active else { return 0 };
    if let Some(pos) = layers.iter().position(|id| *id == aid) {
        return pos;
    }
    let walk = doc.walk();
    let Some(active_walk) = walk.iter().position(|(_, _, l)| l.id == aid) else {
        return 0;
    };
    walk.iter().skip(active_walk + 1).find_map(|(_, _, l)| layers.iter().position(|id| *id == l.id)).unwrap_or(0)
}

/// The `layers` param: the layers a caller searches with Search All Layers off, as the window passes the
/// multi-selection it was opened with. `None` when the param is missing.
fn layers_param(p: &Value) -> Result<Option<Vec<LayerId>>> {
    let Some(v) = p.get("layers") else { return Ok(None) };
    let ids = v.as_array().and_then(|ids| ids.iter().map(|id| id.as_u64().map(LayerId)).collect::<Option<Vec<_>>>());
    ids.map(Some).ok_or_else(|| bad("edit.findAndReplaceText", "`layers` must be an array of layer ids"))
}

/// Takes the document's current revision as Find's own change, which keeps the saved multi-selection.
fn own_revision(s: &mut Session) {
    let revision = s.active().map(|st| st.revision);
    if let (Some(saved), Some(revision)) = (s.edit_state.find_selection.as_mut(), revision) {
        saved.revision = revision;
    }
}

pub(super) fn can_find_replace(s: &Session) -> std::result::Result<(), String> {
    let d = s.active().ok_or("no document open")?;
    // A document without type keeps the menu available (#14671). Documents whose type is all
    // locked keep their refusal; hidden type opens the window, which warns about it (#14658).
    let mut text = all_text_layers(&d.doc).peekable();
    if text.peek().is_some() && text.all(|(path, _)| d.doc.locks_at(&path).all) { Err("the document has no type layers".into()) } else { Ok(()) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockedTextLayer {
    Hidden,
    Locked,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FindReplaceWarning {
    pub layer: LayerId,
    pub name: String,
    pub reason: BlockedTextLayer,
}

fn all_text_layers(doc: &Document) -> impl Iterator<Item = (LayerPath, LayerId)> + '_ {
    doc.walk().into_iter().filter(|(_, _, l)| matches!(l.content, LayerContent::Text(_))).map(|(p, _, l)| (p, l.id))
}

fn blocked(doc: &Document, path: &[usize]) -> Option<BlockedTextLayer> {
    if !doc.shown_at(path) {
        Some(BlockedTextLayer::Hidden)
    } else if doc.locks_at(path).all {
        Some(BlockedTextLayer::Locked)
    } else {
        None
    }
}

struct Query<'a> {
    find: &'a str,
    case: bool,
    whole: bool,
    accents: bool,
    forward: bool,
    all_layers: bool,
}

impl<'a> Query<'a> {
    fn parse(params: &'a Value) -> Result<Self> {
        let find = params.get("find").and_then(Value::as_str).filter(|f| !f.is_empty()).ok_or_else(|| bad("edit.findAndReplaceText", "missing `find`"))?;
        Ok(Self {
            find,
            case: bool_or(params, "caseSensitive", false),
            whole: bool_or(params, "wholeWord", false),
            accents: bool_or(params, "ignoreAccents", false),
            forward: bool_or(params, "forward", true),
            // Text-edit mode searches the edited layer alone (#14670).
            all_layers: bool_or(params, "allLayers", true) && params.get("caret").is_none(),
        })
    }

    fn includes(&self, id: LayerId, scope: &[LayerId]) -> bool {
        self.all_layers || scope.contains(&id)
    }

    fn accepts_cursor(&self, doc: &Document, c: &FindCursor) -> bool {
        c.doc == doc.id
            && c.find == self.find
            && c.case_sensitive == self.case
            && c.whole_word == self.whole
            && c.ignore_accents == self.accents
            && c.forward == self.forward
            && c.all_layers == self.all_layers
            && doc.path_of(c.layer).is_some_and(|p| doc.shown_at(&p))
    }

    fn next_match(&self, text: &str, cursor: Option<(usize, usize)>) -> Option<(usize, usize)> {
        let matches = find_matches_with(text, self.find, self.case, self.whole, self.accents);
        if self.forward {
            matches.into_iter().find(|m| cursor.is_none_or(|(_, end)| m.0 >= end))
        } else {
            matches.into_iter().rev().find(|m| cursor.is_none_or(|(start, _)| m.1 <= start))
        }
    }
}

fn text_of(doc: &Document, id: LayerId) -> Option<&str> {
    match &doc.layer(id)?.content {
        LayerContent::Text(text) => Some(&text.text),
        _ => None,
    }
}

/// The `nextLayer` action (Enter in the window's fields) counts the layer it searches as done: the layer of the
/// current match, or the active layer before a search starts. The cursor moves to that layer's far end in the
/// search direction, so the next match is the first one of the next layer; a new round starts from there.
/// `None` when that layer is not a searchable type layer: the search then starts as a plain Find does.
fn next_layer_cursor(doc: &Document, query: &Query, cursor: Option<&FindCursor>, active: Option<LayerId>, searchable: &[LayerId]) -> Option<FindCursor> {
    let layer = cursor.filter(|c| query.accepts_cursor(doc, c)).map(|c| c.layer).or(active).filter(|id| searchable.contains(id))?;
    let at = if query.forward { text_of(doc, layer)?.len() } else { 0 };
    Some(FindCursor {
        doc: doc.id,
        layer,
        start: at,
        end: at,
        find: query.find.to_string(),
        case_sensitive: query.case,
        whole_word: query.whole,
        ignore_accents: query.accents,
        forward: query.forward,
        all_layers: query.all_layers,
    })
}

/// The blocked type layer a window would reach next. The check does not change the search cursor
/// or the document. Once the user acknowledges the warnings, the ordinary command does the work.
pub fn find_replace_warning(
    s: &Session,
    params: &Value,
    cursor: Option<&FindCursor>,
    round_start: Option<LayerId>,
    skip: impl Fn(LayerId, BlockedTextLayer) -> bool,
) -> Result<Option<FindReplaceWarning>> {
    let query = Query::parse(params)?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    // Given layers search those, from the lowest up (#18272), however many there are; otherwise the one layer.
    let scope = match layers_param(params)? {
        Some(ids) if params.get("layer").is_none() => ids,
        _ => layer_param(s, params).ok().into_iter().collect(),
    };
    let multi = !query.all_layers && scope.len() > 1;
    let active = s.active().and_then(|st| st.active_layer);
    let layers: Vec<_> = all_text_layers(doc).filter(|(_, id)| query.includes(*id, &scope)).map(|(p, id)| (id, blocked(doc, &p))).collect();

    let action = str_or(params, "action", "changeAll");
    let find = matches!(action, "find" | "nextLayer");
    let ids: Vec<_> = layers.iter().map(|(id, _)| *id).collect();
    let stepped = if action == "nextLayer" {
        let searchable: Vec<_> = layers.iter().filter(|(_, reason)| reason.is_none()).map(|(id, _)| *id).collect();
        next_layer_cursor(doc, &query, cursor, active, &searchable)
    } else {
        None
    };
    // Enter starts a new round at the layer it leaves.
    let (cursor, round_start) = if action == "nextLayer" { (stepped.as_ref(), None) } else { (cursor, round_start) };
    let cursor = cursor.filter(|c| find && query.accepts_cursor(doc, c));
    let start = cursor
        .and_then(|c| layers.iter().position(|(id, reason)| *id == c.layer && reason.is_none()))
        .unwrap_or_else(|| if find { start_index(doc, &ids, active.filter(|_| !multi)) } else { 0 });
    let origin = cursor.and(round_start).filter(|origin| layers.iter().any(|(id, reason)| id == origin && reason.is_none()));
    let mut passed_editable_layer = false;
    for &(id, reason) in layers.iter().cycle().skip(start).take(layers.len()) {
        if let Some(reason) = reason {
            if !skip(id, reason)
                && let Some(layer) = doc.layer(id)
            {
                return Ok(Some(FindReplaceWarning { layer: id, name: layer.name.clone(), reason }));
            }
            continue;
        }
        if passed_editable_layer && origin == Some(id) {
            break;
        }
        passed_editable_layer = true;
        if find {
            let range = cursor.filter(|c| c.layer == id).map(|c| (c.start, c.end));
            if text_of(doc, id).is_some_and(|text| query.next_match(text, range).is_some()) {
                break;
            }
        }
    }
    Ok(None)
}

pub(super) fn find_replace(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "edit.findAndReplaceText";
    let find = p.get("find").and_then(Value::as_str).filter(|f| !f.is_empty()).ok_or_else(|| bad(cmd, "missing `find`"))?.to_string();
    if find.chars().count() > FIELD_MAX_CHARS {
        return Err(bad(cmd, format!("`find` is longer than {FIELD_MAX_CHARS} characters")));
    }
    let replace = str_or(p, "replace", "").to_string();
    if replace.chars().count() > FIELD_MAX_CHARS {
        return Err(bad(cmd, format!("`replace` is longer than {FIELD_MAX_CHARS} characters")));
    }
    let edit = type_edit(s, p)?;
    let (case, whole, forward, all_layers) =
        (bool_or(p, "caseSensitive", false), bool_or(p, "wholeWord", false), bool_or(p, "forward", true), bool_or(p, "allLayers", true) && edit.is_none());
    let accents = bool_or(p, "ignoreAccents", false);
    let matches = |text: &str| find_matches_with(text, &find, case, whole, accents);
    let history = if edit.is_some() { TYPE_EDIT_NAME } else { HISTORY_NAME };
    let action = str_or(p, "action", "changeAll").to_string();
    let st = s.active().ok_or(EngineError::NoDocument)?;
    // A multi-selection that a Find Next narrowed counts only in its own document, until anything
    // but Find changes it (another selection, even of the match layer again, or an edit).
    let kept = s.edit_state.find_selection.as_ref().is_some_and(|saved| saved.doc == st.doc.id && saved.revision == st.revision);
    if !kept {
        s.edit_state.find_selection = None;
    }
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let (doc_id, active_layer) = (st.doc.id, st.active_layer);
    let mut layers = type_layers(&st.doc);
    // The window passes the selection it opened with; a command call searches the document's own.
    let given = layers_param(p)?;
    let selected = match (&given, &s.edit_state.find_selection) {
        (Some(given), _) => given.clone(),
        (None, Some(saved)) => saved.selected.clone(),
        (None, None) => st.selected_layers().to_vec(),
    };
    // Given layers (any number), or several selected ones, and no `layer` param: those type layers, from the lowest up.
    let multi = edit.is_none() && !all_layers && p.get("layer").is_none() && (given.is_some() || selected.len() > 1);
    let active = layer_param(s, p).ok();
    // The layers this call covers, locked ones included: a match remembered on a layer locked since keeps
    // Change's locked-layer error instead of being skipped.
    let in_scope = |id: LayerId| match &edit {
        Some(edit) => id == edit.layer,
        None if multi => selected.contains(&id),
        None => all_layers || Some(id) == active,
    };
    layers.retain(|id| in_scope(*id));
    let text_of = |doc: &Document, id: LayerId| -> Option<String> {
        match &doc.layer(id)?.content {
            LayerContent::Text(t) => Some(t.text.clone()),
            _ => None,
        }
    };
    match action.as_str() {
        "changeAll" => {
            let doc = st.doc.clone();
            let plan: Vec<(LayerId, Vec<(usize, usize)>)> =
                layers.iter().filter_map(|id| Some((*id, matches(&text_of(&doc, *id)?)))).filter(|(_, m)| !m.is_empty()).collect();
            let count: usize = plan.iter().map(|(_, m)| m.len()).sum();
            if count == 0 {
                s.end_find_round();
                return Ok(json!({"count": 0, "layers": 0, "searchEnded": true}));
            }
            s.edit(history, |doc, _| {
                let (dpi, format) = (doc.resolution_dpi, doc.pixel_format());
                for (id, matches) in &plan {
                    if let Some(LayerContent::Text(t)) = doc.layer_mut(*id).map(|l| &mut l.content) {
                        for (a, b) in matches.iter().rev() {
                            crate::type_cmds::replace_text(t, *a, *b, &replace);
                        }
                        crate::type_cmds::refresh_at(dpi, format, t);
                    }
                }
                Ok(())
            })?;
            own_revision(s);
            s.end_find_round();
            Ok(json!({"count": count, "layers": plan.len(), "searchEnded": true}))
        }
        "find" | "nextLayer" | "change" | "changeFind" => {
            let doc = st.doc.clone();
            let query = Query::parse(p)?;
            let same_query = s.edit_state.find_cursor.as_ref().is_some_and(|c| query.accepts_cursor(&doc, c));
            if !same_query {
                // A new query, or a match remembered in another document, starts a new round:
                // forget both the cursor and the round origin.
                s.edit_state.find_cursor = None;
                s.edit_state.find_start = None;
            }
            if action == "nextLayer" {
                s.edit_state.find_cursor = next_layer_cursor(&doc, &query, s.edit_state.find_cursor.as_ref(), active_layer, &layers);
                s.edit_state.find_start = None;
            }
            let cursor = s.edit_state.find_cursor.as_ref().map(|c| (c.layer, c.start, c.end));
            let mut changed = None;
            // Only a match inside the searched layers is replaced: a match remembered on another layer
            // (another edited layer, a narrower scope) is not the current one.
            if matches!(action.as_str(), "change" | "changeFind")
                && let Some((id, a, b)) = cursor
                && in_scope(id)
                && text_of(&doc, id).is_some_and(|t| matches(&t).contains(&(a, b)))
            {
                crate::type_cmds::check_text_unlocked(&doc, id)?;
                s.edit(history, |doc, _| {
                    let (dpi, format) = (doc.resolution_dpi, doc.pixel_format());
                    if let Some(LayerContent::Text(t)) = doc.layer_mut(id).map(|l| &mut l.content) {
                        crate::type_cmds::replace_text(t, a, b, &replace);
                        crate::type_cmds::refresh_at(dpi, format, t);
                    }
                    Ok(())
                })?;
                own_revision(s);
                let end = a + replace.len();
                // Collapse the cursor on the side the search moves away from, so the next search
                // skips the replaced text even when the replacement still matches.
                let c = if forward { end } else { a };
                s.edit_state.find_cursor = Some(FindCursor {
                    doc: doc_id,
                    layer: id,
                    start: c,
                    end: c,
                    find: find.clone(),
                    case_sensitive: case,
                    whole_word: whole,
                    ignore_accents: accents,
                    forward,
                    all_layers,
                });
                changed = Some((id, a, end));
                if action == "change" {
                    return Ok(json!({"changed": {"layer": id.0, "start": a, "end": end}}));
                }
            }
            if action == "change" {
                return Ok(json!({"changed": null}));
            }
            let doc = s.active().ok_or(EngineError::NoDocument)?.doc.clone();
            let cursor = s.edit_state.find_cursor.as_ref().map(|c| (c.layer, c.start, c.end));
            let hit = if let Some(edit) = edit.as_ref().filter(|edit| layers.contains(&edit.layer)) {
                // Text-edit mode (#14670): the edited layer from the caret, or from the change just made, without wrapping.
                let (a, b) = match (changed, cursor) {
                    (Some(_), Some((_, a, b))) => (a, b),
                    _ => (edit.from, edit.to),
                };
                text_of(&doc, edit.layer).and_then(|text| {
                    let ms = matches(&text);
                    let next = if forward { ms.into_iter().find(|m| m.0 >= b) } else { ms.into_iter().rev().find(|m| m.1 <= a) };
                    next.map(|m| (edit.layer, m, text, edit.layer))
                })
            } else if edit.is_none() && !layers.is_empty() {
                // Find the next match after the cursor (upward, wrapping once, stopping before the start layer).
                // Several selected layers start at the lowest one, whichever is active.
                let start = cursor
                    .and_then(|(id, _, _)| layers.iter().position(|l| *l == id))
                    .unwrap_or_else(|| start_index(&doc, &layers, active_layer.filter(|_| !multi)));
                let origin = match cursor {
                    Some(_) => s.edit_state.find_start.filter(|o| layers.contains(o)).unwrap_or(layers[start]),
                    None => layers[start],
                };
                let mut hit = None;
                for k in 0..layers.len() {
                    let Some(&id) = layers.get((start + k) % layers.len()) else { break };
                    if k > 0 && id == origin {
                        break;
                    }
                    let Some(text) = text_of(&doc, id) else { continue };
                    let ms = matches(&text);
                    let next = match (k, cursor) {
                        (0, Some((cid, a, b))) if cid == id => {
                            if forward {
                                ms.into_iter().find(|m| m.0 >= b)
                            } else {
                                ms.into_iter().rev().find(|m| m.1 <= a)
                            }
                        }
                        _ => {
                            if forward {
                                ms.into_iter().next()
                            } else {
                                ms.into_iter().next_back()
                            }
                        }
                    };
                    if let Some(m) = next {
                        hit = Some((id, m, text, origin));
                        break;
                    }
                }
                hit
            } else {
                None
            };
            if let Some((id, (a, b), text, origin)) = hit {
                s.edit_state.find_cursor = Some(FindCursor {
                    doc: doc_id,
                    layer: id,
                    start: a,
                    end: b,
                    find,
                    case_sensitive: case,
                    whole_word: whole,
                    ignore_accents: accents,
                    forward,
                    all_layers,
                });
                s.edit_state.find_start = Some(origin);
                // In text-edit mode the edited layer is the active one already.
                if edit.is_none() {
                    // A match selects only its layer; the multi-selection comes back when the search ends.
                    if multi && given.is_none() && s.edit_state.find_selection.is_none() {
                        s.edit_state.find_selection = s.active().map(|st| crate::state::FindSelection {
                            doc: st.doc.id,
                            active: st.active_layer,
                            selected: st.selection().to_vec(),
                            anchor: st.layer_anchor,
                            revision: st.revision,
                        });
                    }
                    let _ = s.select_layer(id);
                    own_revision(s);
                }
                return Ok(json!({
                    "found": {"layer": id.0, "start": a, "end": b, "text": &text[a..b]},
                    "changed": changed.map(|(l, a, b)| json!({"layer": l.0, "start": a, "end": b})),
                    "searchEnded": false,
                }));
            }
            s.end_find_round();
            // The round is over: the window shows its end-of-search message (#14665).
            Ok(json!({"found": null, "changed": changed.map(|(l, a, b)| json!({"layer": l.0, "start": a, "end": b})), "searchEnded": true}))
        }
        other => Err(bad(cmd, format!("unknown action `{other}` (find|nextLayer|change|changeFind|changeAll)"))),
    }
}

#[cfg(test)]
#[path = "find_replace_enabled_tests.rs"]
mod enabled_tests;

#[cfg(test)]
#[path = "find_replace_edit_mode_tests.rs"]
mod edit_mode_tests;

#[cfg(test)]
#[path = "find_replace_multi_selection_tests.rs"]
mod multi_selection_tests;
