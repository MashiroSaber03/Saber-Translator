import { describe, expect, it } from 'vitest'

import { VLM_PROVIDER_OPTIONS } from '@/components/insight/settings/types'
import { ONLINE_SUPPLIERS, supportsOnlineModelRole, type OnlineModelRole } from '@/config/onlineModels'

const suppliersFor = (role: OnlineModelRole) => ONLINE_SUPPLIERS
  .map(option => option.value)
  .filter(supplier => supportsOnlineModelRole(supplier, role))

describe('insight provider manifest', () => {
  it('filters text-to-image and image-to-image using their role rules', () => {
    expect(suppliersFor('insight_image_gen')).toEqual(['custom', 'openai', 'gpt2api', 'newapi'])
    expect(suppliersFor('insight_image_edit')).toEqual(['custom', 'openai', 'gpt2api', 'newapi'])
  })

  it('filters reranker providers by capability', () => {
    const providers = suppliersFor('insight_reranker')

    expect(providers).toContain('qwen')
    expect(providers).toContain('siliconflow')
    expect(providers).toContain('custom')
    expect(providers).not.toContain('openai')
    expect(providers).not.toContain('volcano')
    expect(providers).not.toContain('deepseek')
    expect(providers).not.toContain('gemini')
  })

  it('keeps vlm providers available while excluding rerank-only vendors', () => {
    const providers = VLM_PROVIDER_OPTIONS.map(option => option.value)

    expect(providers).toContain('openai')
    expect(providers).toContain('gemini')
    expect(providers).toContain('ollama')
    expect(providers).toContain('qwen')
    expect(providers).toContain('custom')
    expect(providers).not.toContain('jina')
    expect(providers).not.toContain('cohere')
  })
})
