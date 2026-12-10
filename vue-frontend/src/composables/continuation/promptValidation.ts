const FAILURE_PREFIXES = ['生成失败:', '提示词生成失败:']

export function canDrawContinuationPage(page: {
  story_text?: string
  final_prompt: string
  drawing_notes?: string
  panels?: { action: string }[]
}): boolean {
  if (page.panels) return page.panels.length > 0 && page.panels.every(panel => panel.action.trim())
  const notes = (page.drawing_notes ?? page.final_prompt).trim()
  return Boolean(page.story_text?.trim() || (notes && !FAILURE_PREFIXES.some(prefix => notes.startsWith(prefix))))
}
