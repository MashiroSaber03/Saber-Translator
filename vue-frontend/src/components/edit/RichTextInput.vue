<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Slice } from 'prosemirror-model'
import { EditorState, TextSelection, type Selection } from 'prosemirror-state'
import { Decoration, DecorationSet, EditorView } from 'prosemirror-view'
import { baseKeymap, joinBackward, splitBlockKeepMarks } from 'prosemirror-commands'
import { keymap } from 'prosemirror-keymap'
import { history, undo, redo } from 'prosemirror-history'
import type { BubbleState } from '@/types/bubble'
import { defaultParagraph, defaultRun, externalClipboardText, fromTextDocument, patchRunStyle, restoreFontRuns, textSchema, toTextDocument, type EditorFont, type RunStyle, type RunStylePatch } from './richTextDocument'

type TextScope = { active: boolean; count: number; range?: [number, number]; styles: RunStyle[] }

const props = defineProps<{ bubble: BubbleState; fonts: EditorFont[]; disabled?: boolean }>()
const emit = defineEmits<{
  update: [value: Partial<BubbleState>]
  selection: [value: TextScope]
}>()
const container = ref<HTMLElement>()
let view: EditorView | undefined
let identity: string | undefined
let previousBubble: BubbleState | undefined
let active = false
let disposed = false
const faces = new Map<string, FontFace>()
const fallback = () => defaultRun(props.bubble, props.fonts.find(f => f.id === props.bubble.fontFamily)?.style)
const plugins = () => [history(), keymap({
  'Mod-z': undo, 'Mod-y': redo, 'Mod-Shift-z': redo,
  // Reapply the DOM selection even if the logical range is unchanged: Chrome's
  // caret can move on refocus before ProseMirror observes that click.
  'Mod-a': (state, dispatch, inputView) => {
    // Select the text, keeping its paragraph and insertion marks on replacement.
    dispatch?.(state.tr.setSelection(TextSelection.create(state.doc, 1, state.doc.content.size - 1)))
    inputView?.focus()
    return true
  },
  'Mod-b': () => toggle('faux_bold'), 'Mod-i': () => toggle('faux_italic'), 'Mod-u': () => toggle('underline'),
  Enter: splitBlockKeepMarks, 'Shift-Enter': splitBlockKeepMarks,
}), keymap(baseKeymap)]

function inputState(doc: ReturnType<typeof toTextDocument>, selection?: Selection): EditorState {
  return EditorState.create({ doc, selection, plugins: plugins(),
    storedMarks: doc.textContent ? null : [textSchema.marks.run!.create({ style: doc.firstChild?.attrs.breakStyle ?? fallback() })],
  })
}

function stylesInScope(): RunStyle[] {
  if (!view) return []
  const { from, to, empty, $from } = view.state.selection
  const styles: RunStyle[] = []
  view.state.doc.nodesBetween(active && !empty ? from : 0, active && !empty ? to : view.state.doc.content.size,
    node => { if (node.isText) styles.push(node.marks[0]?.attrs.style ?? fallback()) })
  if (!styles.length) styles.push((view.state.storedMarks ?? $from.marks())[0]?.attrs.style ?? fallback())
  return styles
}

function insertionStyle(state: EditorState): RunStyle {
  const { $from } = state.selection
  return (state.storedMarks ?? $from.marks())[0]?.attrs.style
    ?? $from.parent.attrs.breakStyle ?? stylesInScope()[0] ?? fallback()
}

function clipboardSlice(text: string, state: EditorState): Slice {
  const doc = toTextDocument(
    text.replace(/\r\n?/g, '\n'), undefined, insertionStyle(state), state.selection.$from.parent.attrs.style,
  )
  return Slice.maxOpen(doc.content)
}

function selection(): void {
  if (!view) return
  const { from, to, empty } = view.state.selection
  const selected = active && !empty
  container.value?.toggleAttribute('data-selection-active', selected)
  emit('selection', { active: selected, range: selected ? [from, to] : undefined,
    count: selected ? Array.from(view.state.doc.textBetween(from, to, '\n')).length : 0, styles: stylesInScope() })
}

function formattingTransaction(state: EditorState, doc: ReturnType<typeof toTextDocument>) {
  const transaction = state.tr.removeMark(0, doc.content.size, textSchema.marks.run)
  doc.descendants((node, position) => {
    if (node.isText) node.marks.forEach(mark => transaction.addMark(position, position + node.nodeSize, mark))
    else if (node.type.name === 'paragraph') transaction.setNodeMarkup(position, undefined, node.attrs)
  })
  return transaction
}

function sync(): void {
  if (!view || view.composing) return
  const nextIdentity = props.bubble.backendBubbleId ?? props.bubble.clientMutationId ?? ''
  const doc = toTextDocument(props.bubble.translatedText, props.bubble.richText, fallback(), defaultParagraph(props.bubble))
  const previousIdentity = previousBubble?.backendBubbleId ?? previousBubble?.clientMutationId
  if (nextIdentity !== identity && nextIdentity !== previousIdentity) {
    active = false
    view.updateState(inputState(doc))
  } else if (!doc.eq(view.state.doc)) {
    const { from, to } = view.state.selection
    if (fromTextDocument(view.state.doc, fallback()).translatedText === props.bubble.translatedText) {
      // Canonical saves expand native defaults. Update marks without replacing
      // the characters: replacing the whole document would invalidate input undo.
      const transaction = formattingTransaction(view.state, doc)
      transaction.setStoredMarks(view.state.storedMarks)
      view.updateState(view.state.apply(transaction.setMeta('addToHistory', false)))
    } else {
      // A different editor/OCR changed the content. Start a fresh input history.
      view.updateState(inputState(doc, TextSelection.between(
        doc.resolve(Math.min(from, doc.content.size - 1)), doc.resolve(Math.min(to, doc.content.size - 1)))))
    }
  }
  identity = nextIdentity
  previousBubble = props.bubble
  view.setProps({ editable: () => !props.disabled })
  selection()
  void loadFonts()
}

async function loadFonts(): Promise<void> {
  const styles = props.bubble.richText?.runs.map(run => run.style) ?? [fallback()]
  const used = props.fonts.filter(font => font.id === props.bubble.fontFamily || styles.some(style =>
    style.postscript_name ? style.postscript_name === font.style.postscript_name : style.font_family === font.style.font_family))
  const ids = new Set(used.map(font => font.id))
  for (const [id, face] of faces) if (!ids.has(id)) { document.fonts.delete(face); faces.delete(id) }
  for (const font of used) {
    if (faces.has(font.id)) continue
    const face = new FontFace(String(font.style.font_family), `url("${font.url}")`, {
      weight: String(font.style.weight ?? 400), style: font.style.italic ? 'italic' : 'normal',
    })
    faces.set(font.id, face)
    try { await face.load(); if (!disposed && faces.get(font.id) === face) document.fonts.add(face) }
    catch { if (faces.get(font.id) === face) faces.delete(font.id) }
  }
}

function format(patch: RunStylePatch, replace = false): void {
  if (!view || props.disabled || view.composing) return
  const { state } = view
  const { from, to, empty } = state.selection
  const selected = active && !empty
  const apply = (style: RunStyle) => patchRunStyle(style, patch, replace)
  const transaction = state.tr
  const start = selected ? from : 0
  const end = selected ? to : state.doc.content.size
  state.doc.nodesBetween(start, end, (node, position) => {
    if (node.isText) transaction.addMark(Math.max(start, position), Math.min(end, position + node.nodeSize),
      textSchema.marks.run!.create({ style: apply(node.marks[0]?.attrs.style ?? fallback()) }))
    else if (node.type.name === 'paragraph' && (!selected || (start <= position + node.nodeSize - 1 && end > position + node.nodeSize - 1)))
      transaction.setNodeMarkup(position, undefined, { ...node.attrs, breakStyle: apply(node.attrs.breakStyle ?? fallback()) })
  })
  if (!state.doc.textContent) {
    const style = apply(state.storedMarks?.[0]?.attrs.style ?? state.doc.firstChild?.attrs.breakStyle ?? fallback())
    transaction.setNodeMarkup(0, undefined, { ...state.doc.firstChild?.attrs, breakStyle: style })
    transaction.setStoredMarks([textSchema.marks.run!.create({ style })])
  }
  view.dispatch(transaction)
}

function captureFontUndo(): (() => void) | undefined {
  if (!view || props.disabled || view.composing) return
  const original = fromTextDocument(view.state.doc, fallback())
  const originalIdentity = identity
  return () => {
    if (!view || props.disabled || view.composing || originalIdentity !== identity) return
    const current = fromTextDocument(view.state.doc, fallback())
    if (current.translatedText !== original.translatedText) return
    const runs = restoreFontRuns(current.richText.runs, original.richText.runs)
    const doc = toTextDocument(current.translatedText, { ...current.richText, runs }, fallback())
    const transaction = formattingTransaction(view.state, doc)
    if (!doc.textContent) transaction.setStoredMarks([textSchema.marks.run!.create({ style: runs[0]?.style ?? fallback() })])
    view.dispatch(transaction)
  }
}

function clearScope(event: PointerEvent): void {
  if (event.target instanceof Element && !event.target.closest('.bubble-editor, [role="listbox"], [role="dialog"]')
    && !container.value?.closest('.edit-workspace--picking-color')) { active = false; selection() }
}
function publish(): void { if (view && !disposed) emit('update', fromTextDocument(view.state.doc, fallback())) }
function toggle(field: string): boolean {
  if (!view) return false
  format({ [field]: !stylesInScope().every(style => style[field]) })
  return true
}
onMounted(() => {
  view = new EditorView(container.value!, {
    state: EditorState.create({ schema: textSchema }),
    attributes: { role: 'textbox', 'aria-label': '译文富文本', 'aria-multiline': 'true', style: 'outline:none;white-space:pre-wrap;overflow-wrap:anywhere;min-height:100%;font-size:16px;line-height:1.6' },
    // View-only feedback from the same selection used by formatting commands.
    decorations: ({ doc, selection: { from, to, empty } }) => empty ? DecorationSet.empty : DecorationSet.create(doc, [
      Decoration.inline(from, to, {
        class: 'rich-text-input__selection',
        style: 'background-color:var(--rich-text-input-selection-background, transparent)',
      }),
    ]),
    clipboardTextSerializer: slice => slice.content.textBetween(0, slice.content.size, '\n'),
    clipboardTextParser: (text, _context, _plain, editor) => clipboardSlice(text, editor.state),
    handlePaste(editor, event, slice) {
      const { state } = editor
      let insertion = slice
      if (slice.content.firstChild?.attrs.breakStyle) {
        // Replacing the whole frame keeps source paragraph attributes, including break styles.
        if (state.selection.from > 1 || state.selection.to < state.doc.content.size - 1) return false
        insertion = new Slice(slice.content, 0, 0)
      } else {
        const clipboard = event.clipboardData
        if (!clipboard) return false
        const html = clipboard.getData('text/html')
        if (!html) return false
        const text = externalClipboardText(html, clipboard.getData('text/plain'))
        if (text === null) return false
        insertion = clipboardSlice(text, state)
      }
      editor.dispatch(state.tr.replaceSelection(insertion)
        .setMeta('paste', true).setMeta('uiEvent', 'paste').scrollIntoView())
      return true
    },
    dispatchTransaction(transaction) {
      if (!view) return
      if (transaction.docChanged) {
        const style = insertionStyle(view.state)
        // Plain input/paste into an empty paragraph has no run mark to inherit.
        transaction.doc.descendants((node, position) => {
          if (node.isText && !node.marks.length)
            transaction.addMark(position, position + node.nodeSize, textSchema.marks.run!.create({ style }))
        })
      }
      // An empty frame has one style shared by saving and the next insertion,
      // including when the selection started in an empty paragraph.
      if (transaction.docChanged && !transaction.doc.textContent) {
        const style = transaction.storedMarks?.[0]?.attrs.style ?? transaction.doc.firstChild?.attrs.breakStyle ?? stylesInScope()[0] ?? fallback()
        transaction.setNodeMarkup(0, undefined, { ...transaction.doc.firstChild?.attrs, breakStyle: style })
        transaction.setStoredMarks([textSchema.marks.run!.create({ style })])
      }
      view.updateState(view.state.apply(transaction))
      if (transaction.docChanged && !view.composing) publish()
      selection()
    },
    handleDOMEvents: {
      focus: () => { active = true; selection(); return false },
      // Let ProseMirror finish its composition event in this turn. A delayed
      // timer could lose the last Chinese word when the user immediately flips pages.
      compositionend: () => { queueMicrotask(publish); return false },
    },
  })
  document.addEventListener('pointerdown', clearScope)
  sync()
})
watch(() => [props.bubble, props.fonts, props.disabled], sync, { deep: true, flush: 'post' })
onBeforeUnmount(() => {
  disposed = true
  document.removeEventListener('pointerdown', clearScope)
  view?.destroy()
  for (const face of faces.values()) document.fonts.delete(face)
  faces.clear()
})
defineExpose({
  format,
  captureFontUndo,
  getSelectedText: () => view && active && !view.state.selection.empty
    ? view.state.doc.textBetween(view.state.selection.from, view.state.selection.to, '\n') : '',
  focus: () => { active = true; view?.focus(); selection() },
  insertText: (text: string) => { if (view) view.dispatch(view.state.tr.insertText(text)) },
  deleteBackward: () => {
    if (!view) return
    const { state } = view
    if (!state.selection.empty) { view.dispatch(state.tr.deleteSelection()); return }
    if (joinBackward(state, view.dispatch, view)) return
    const before = state.selection.$from.parent.textBetween(0, state.selection.$from.parentOffset)
    const last = Array.from(new Intl.Segmenter(undefined, { granularity: 'grapheme' }).segment(before)).at(-1)?.segment
    if (last) view.dispatch(state.tr.delete(state.selection.from - last.length, state.selection.to))
  },
})
</script>

<template>
  <div ref="container" class="rich-text-input" :class="{ 'rich-text-input--disabled': disabled }" />
</template>

<style scoped>
.rich-text-input {
  --rich-text-input-max-font-size: 24px;

  padding: 10px 12px;
  height: 160px;
  overflow-y: auto;
  border: 1px solid var(--color-border-muted);
  border-radius: var(--radius-md);
  background: var(--color-surface-input);
  color: var(--color-text-default);
}
.rich-text-input:focus-within { border-color: var(--color-border-brand); box-shadow: 0 0 0 3px var(--color-focus-brand-soft); }
.rich-text-input[data-selection-active]:not(:focus-within) { --rich-text-input-selection-background: color-mix(in srgb, var(--color-action-brand) 25%, transparent); }
.rich-text-input--disabled { opacity: 0.6; pointer-events: none; }
</style>
