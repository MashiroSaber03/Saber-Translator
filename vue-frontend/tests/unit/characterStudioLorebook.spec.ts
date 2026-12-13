import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { defineComponent, h, ref } from 'vue'
import { mount } from '@vue/test-utils'
import { newEntry } from '@/components/insight/studio/lorebookEntries'
import LorebookTreeBranch from '@/components/insight/studio/LorebookTreeBranch.vue'
import LorebookTreeEditor from '@/components/insight/studio/LorebookTreeEditor.vue'
import ProductEmptyState from '@/components/product/ProductEmptyState.vue'
import type { LorebookEntryNode } from '@/types/characterStudio'

function buildEntry() {
  return { ...newEntry('测试条目'), id: 'entry-alpha' }
}

describe('LorebookTreeEditor import flow', () => {
  it('renders the empty tree state through the product empty-state pattern', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/insight/studio/LorebookTreeEditor.vue'),
      'utf8'
    )
    expect(source).toContain('ProductEmptyState')
    expect(source).not.toContain('class="placeholder"')
    expect(source).not.toContain('--lorebook-tree-editor-empty-text')
    expect(source).not.toMatch(/\.placeholder\b/)

    const wrapper = mount(LorebookTreeEditor, {
      props: {
        entries: [],
        importing: false,
      },
    })

    expect(wrapper.getComponent(ProductEmptyState).props()).toMatchObject({
      iconName: 'book-open',
      role: 'note',
      size: 'compact',
      title: '暂无世界书条目',
    })
  })

  it('emits selected worldbook file to parent', async () => {
    const wrapper = mount(LorebookTreeEditor, {
      props: {
        entries: [],
        importing: false,
      },
    })

    const input = wrapper.find('input[type="file"]')
    expect(input.exists()).toBe(true)

    const file = new File(['{"entries":[]}'], 'worldbook.json', { type: 'application/json' })
    Object.defineProperty(input.element, 'files', {
      value: [file],
      configurable: true,
    })
    await input.trigger('change')

    const emitted = wrapper.emitted('import-worldbook')
    expect(emitted).toBeTruthy()
    expect(emitted?.[0]?.[0]).toBe(file)
  })

  it('disables impossible branch move actions at sibling boundaries', () => {
    const wrapper = mount(LorebookTreeBranch, {
      props: {
        entry: buildEntry(),
        index: 1,
        siblingCount: 2,
      },
    })

    const downButton = wrapper.findAll('button').find(button => button.text() === '下移')
    expect(downButton?.attributes('disabled')).toBeDefined()
  })

  it('edits lorebook keywords without losing separators or reordering child entries', async () => {
    const main = { ...newEntry('动机'), constant: true, content: '好好做饭' }
    const clue = { ...newEntry('线索'), content: '找到锅盖' }
    const entries = ref([main, clue])
    const wrapper = mount(defineComponent({
      setup: () => () => h(LorebookTreeEditor, {
        entries: entries.value, importing: false,
        'onUpdate:entries': value => { entries.value = value },
      }),
    }))
    const [first, second] = wrapper.findAll('details')
    expect(first!.attributes('open')).toBeUndefined()
    expect(first!.find('input[id$="-keys"]').exists()).toBe(false)
    await second!.get('summary').trigger('click')
    const input = second!.get<HTMLInputElement>(`#lorebook-${clue.id}-keys`)
    await input.setValue('厨房，')
    expect(input.element.value).toBe('厨房，')
    await input.setValue('厨房，柜子, 餐具')
    await input.trigger('blur')
    expect(input.element.value).toBe('厨房, 柜子, 餐具')
    await second!.get(`#lorebook-${clue.id}-secondary-keys`).setValue('检查, 翻看')
    await second!.get(`#lorebook-${clue.id}-title`).setValue('盖子')
    const button = (title: string) => second!.findAll('button').find(b => b.text() === title)!
    await button('添加子项').trigger('click')
    expect(second!.get('details').attributes('open')).toBeDefined()
    await button('上移').trigger('click')
    expect(entries.value[0]).toMatchObject({
      id: clue.id, comment: '盖子', keys: ['厨房', '柜子', '餐具'],
      secondary_keys: ['检查', '翻看'], children: [{ comment: '新子条目' }],
    })
    expect(entries.value[1]).toEqual(main)
  })

  it('emits immutable tree and branch updates without mutating input props', async () => {
    const root = buildEntry()
    const editor = mount(LorebookTreeEditor, {
      props: { entries: [root], importing: false },
    })

    await editor
      .findAll('button')
      .find(button => button.text() === '添加条目')!
      .trigger('click')
    const nextEntries = editor.emitted('update:entries')?.[0]?.[0] as LorebookEntryNode[]
    expect(nextEntries).toHaveLength(2)
    expect(root.children).toEqual([])

    const branch = mount(LorebookTreeBranch, {
      props: { entry: root, index: 0, siblingCount: 1 },
    })
    await branch.find('input').setValue('更新后的条目')
    const nextEntry = branch.emitted('update:entry')?.at(-1)?.[0] as LorebookEntryNode

    expect(nextEntry.comment).toBe('更新后的条目')
    expect(root.comment).toBe('测试条目')
  })
})
