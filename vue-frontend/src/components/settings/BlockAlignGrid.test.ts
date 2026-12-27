import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import BlockAlignGrid from './BlockAlignGrid.vue'
import { BLOCK_POSITIONS } from '@/types/bubble'

describe('整块对齐', () => {
  it('横竖排共用同一组位置，改变行内对齐不移动整块', async () => {
    const grid = mount(BlockAlignGrid, { props: { modelValue: 'center-center', direction: 'vertical', inlineAlign: 'start' } })
    const active = () => grid.get('[aria-pressed="true"]').attributes('aria-label')
    expect(active()).toBe('文本块居中')
    await grid.setProps({ direction: 'horizontal', inlineAlign: 'end' })
    expect(active()).toBe('文本块居中')
    for (const button of grid.findAll('button')) await button.trigger('click')
    expect(grid.emitted('change')).toEqual(BLOCK_POSITIONS.map(position => [position]))
  })

  it('旧稿仅映射显示，用户选择前不改写旧值', async () => {
    const grid = mount(BlockAlignGrid, { props: { modelValue: 'center', direction: 'vertical', inlineAlign: 'start' } })
    const active = () => grid.get('[aria-pressed="true"]').attributes('aria-label')
    expect(active()).toBe('文本块靠上')
    await grid.setProps({ direction: 'horizontal' })
    expect(active()).toBe('文本块靠左')
    await grid.setProps({ direction: 'auto' })
    expect(grid.find('[aria-pressed="true"]').exists()).toBe(false)
    expect(grid.emitted('change')).toBeUndefined()
    await grid.get('[aria-label="文本块居中"]').trigger('click')
    expect(grid.emitted('change')).toEqual([['center-center']])
  })
})
