import { describe, expect, it } from 'vitest'

import { canDrawContinuationPage } from './promptValidation'

describe('promptValidation', () => {
  it('rejects empty and failure-marker prompts', () => {
    expect(canDrawContinuationPage({ final_prompt: '   ' })).toBe(false)
    expect(canDrawContinuationPage({ final_prompt: '生成失败: 网络错误' })).toBe(false)
    expect(canDrawContinuationPage({ final_prompt: '提示词生成失败: 未知错误' })).toBe(false)
    expect(canDrawContinuationPage({ final_prompt: '出场角色：男主' })).toBe(true)
  })

  it('allows a page with a storyboard or explicit drawing notes', () => {
    expect(canDrawContinuationPage({ final_prompt: '', story_text: '主角沿海边散步。' })).toBe(true)
    expect(canDrawContinuationPage({ final_prompt: '', drawing_notes: '整页远景' })).toBe(true)
    expect(canDrawContinuationPage({ final_prompt: '', panels: [{ action: '人物经过站台' }] })).toBe(true)
    expect(canDrawContinuationPage({ final_prompt: '原提示词', drawing_notes: '' })).toBe(false)
  })

  it('checks every storyboard panel without falling back to old notes', () => {
    const old = { final_prompt: '生成失败: 已过期', drawing_notes: '全页安排四格' }
    expect(canDrawContinuationPage({ ...old, panels: [{ action: '在路口见面' }] })).toBe(true)
    expect(canDrawContinuationPage({ ...old, panels: [{ action: '在路口见面' }, { action: ' ' }] })).toBe(false)
  })
})
