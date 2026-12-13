import type { UiIconName } from '@/components/ui/iconRegistry'

type StudioTabItem<Value extends string> = {
  id: Value
  label: string
  iconName: UiIconName
}

export const editorTabItems = [
  { id: 'overview', label: '概览', iconName: 'target' },
  { id: 'character', label: '角色设定', iconName: 'users' },
  { id: 'greetings', label: '开场与对话', iconName: 'message' },
  { id: 'lorebook', label: '世界书', iconName: 'book-open' },
  { id: 'scripts', label: '脚本任务', iconName: 'settings' },
  { id: 'export', label: '导出诊断', iconName: 'download' },
] satisfies StudioTabItem<'overview' | 'character' | 'greetings' | 'lorebook' | 'scripts' | 'export'>[]

export const scriptTabItems = [
  { id: 'regex', label: '正则脚本', iconName: 'file-text' },
  { id: 'tasks', label: '状态任务', iconName: 'clock' },
] satisfies StudioTabItem<'regex' | 'tasks'>[]

export const freezeItems = [
  { key: 'identity', label: '角色设定' },
  { key: 'greetings', label: '开场与对话' },
  { key: 'lorebook', label: '世界书' },
  { key: 'regex', label: '正则脚本' },
  { key: 'state-tasks', label: '状态任务' },
] as const

export const studioPreviewTabs = [
  { id: 'chat', label: '聊天', iconName: 'message' },
  { id: 'assistant', label: '卡片助手', iconName: 'sparkles' },
  { id: 'runtime', label: '运行日志', iconName: 'file-text' },
] satisfies StudioTabItem<'chat' | 'assistant' | 'runtime'>[]
