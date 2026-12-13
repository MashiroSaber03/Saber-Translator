import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia, type Pinia } from 'pinia'
import { beforeEach, describe, expect, it } from 'vitest'

import BatchSettingsTab from '@/components/insight/settings/BatchSettingsTab.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import { useInsightStore } from '@/stores/insightStore'
import type { BatchConfig } from '@/types/insight'

function latestConfig<T>(wrapper: ReturnType<typeof mount>): T {
  const latestEvent = wrapper.emitted('update:config')?.at(-1)
  if (!latestEvent) throw new Error('Missing update:config event')
  return latestEvent[0] as T
}

describe('BatchSettingsTab', () => {
  let pinia: Pinia

  beforeEach(() => {
    pinia = createPinia()
    setActivePinia(pinia)
  })

  it('shows one editable hierarchy with no preset, duplicate batch size or chapter controls', () => {
    const wrapper = mount(BatchSettingsTab, { global: { plugins: [pinia] } })
    const batch = latestConfig<BatchConfig>(wrapper)
    expect(batch.layers.map(layer => layer.unitsPerGroup)).toEqual([5, 5, 0])
    expect(wrapper.text()).not.toMatch(/模式|章节对齐|架构预览/)
    expect(wrapper.findAllComponents(UiNumberField)).toHaveLength(3)
    expect(wrapper.text()).toContain('全书总结')
    expect(wrapper.text()).toContain('汇总全部单元')
  })

  it('adds, edits and removes an intermediate layer without mutating the saved settings', async () => {
    const store = useInsightStore()
    const wrapper = mount(BatchSettingsTab, { global: { plugins: [pinia] } })
    const click = (text: string) => wrapper.findAll('button').find(b => b.text().includes(text))!.trigger('click')
    await click('添加汇总层')
    await wrapper.get('input[aria-label="第 3 层名称"]').setValue('阶段')
    const numbers = wrapper.findAllComponents(UiNumberField)
    numbers[0]!.vm.$emit('update:modelValue', 8)
    numbers[2]!.vm.$emit('update:modelValue', 4)
    numbers[3]!.vm.$emit('update:modelValue', 0)
    await flushPromises()
    const batch = latestConfig<BatchConfig>(wrapper)
    expect(batch.layers[2]).toEqual({ name: '阶段', unitsPerGroup: 4 })
    expect(batch.layers.map(l => l.unitsPerGroup)).toEqual([8, 5, 4, 0])
    expect(batch.contextBatchCount).toBe(0)
    expect(store.config.batch.layers.map(l => l.unitsPerGroup)).toEqual([5, 5, 0])
    await wrapper.get('[aria-label="删除第 2 层"]').trigger('click')
    await wrapper.get('[aria-label="删除第 2 层"]').trigger('click')
    expect(latestConfig<BatchConfig>(wrapper).layers.map(l => l.unitsPerGroup)).toEqual([8, 0])
    expect(wrapper.find('[aria-label^="删除第"]').exists()).toBe(false)
  })
})
