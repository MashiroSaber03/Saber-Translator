import { mount } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import ExperimentalFeaturesPanel from '@/components/insight/ExperimentalFeaturesPanel.vue'

const mocks = vi.hoisted(() => ({ push: vi.fn(), featureAllowed: vi.fn() }))
vi.mock('vue-router', () => ({ useRouter: () => ({ push: mocks.push }) }))
vi.mock('@/composables/usePublicUserAccess', () => ({
  usePublicUserAccess: () => ({ featureAllowed: mocks.featureAllowed }),
}))

describe('experimental feature entrances', () => {
  beforeEach(() => {
    mocks.push.mockReset()
    mocks.featureAllowed.mockReset().mockReturnValue(true)
  })

  it('passes the current book to both independent workspaces', async () => {
    const wrapper = mount(ExperimentalFeaturesPanel, { props: { bookId: 'book-1' } })
    const buttons = wrapper.findAll('button')
    expect(buttons.map(button => button.text())).toEqual(['打开漫画续写', '打开角色工坊'])
    await buttons[0]!.trigger('click')
    await wrapper.setProps({ bookId: 'book-2' })
    await buttons[1]!.trigger('click')

    expect(mocks.push.mock.calls).toEqual([
      [{ name: 'manga-continuation', query: { book: 'book-1' } }],
      [{ name: 'character-studio', query: { book: 'book-2' } }],
    ])
  })

  it('hides a workspace only when its own permission is denied', () => {
    mocks.featureAllowed.mockImplementation(feature => feature === 'insight')
    const wrapper = mount(ExperimentalFeaturesPanel, { props: { bookId: 'book-1' } })
    expect(wrapper.findAll('button').map(button => button.text())).toEqual(['打开漫画续写'])
  })
})
