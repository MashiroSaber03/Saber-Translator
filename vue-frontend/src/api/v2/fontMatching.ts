import { apiClient } from '@/api/client'
import type { components, operations } from '@/api/generated/v2'
import { newIdempotencyKey } from './content'

export type FontMatchConfiguration = components['schemas']['FontMatchConfiguration']
export type FontMatchStatus = components['schemas']['FontMatchStatus']
export type FontMatchPreview = components['schemas']['FontMatchPreview']
export type FontProfileAction = operations['buildFontProfiles']['requestBody']['content']['application/json']['action']

export function getFontMatchConfiguration(signal?: AbortSignal): Promise<FontMatchConfiguration> {
  return apiClient.get('/api/v2/font-matching/configuration', { signal })
}

export function buildFontProfiles(action: FontProfileAction, revision: string):
Promise<operations['buildFontProfiles']['responses'][202]['content']['application/json']> {
  return apiClient.post('/api/v2/font-matching/profiles', { action, revision }, {
    headers: { 'Idempotency-Key': newIdempotencyKey() },
  })
}

export function clearFontProfiles(revision: string): Promise<void> {
  return apiClient.post('/api/v2/font-matching/profiles/clear', { revision })
}

export function startFontMatch(image: Blob, idempotencyKey: string, revision: string, partial: boolean): Promise<components['schemas']['JobBatchAccepted']> {
  const body = new FormData()
  body.append('reference', image, 'reference.png')
  body.append('revision', revision)
  if (partial) body.append('partial', 'true')
  return apiClient.post('/api/v2/font-matching/jobs', body, {
    headers: { 'Idempotency-Key': idempotencyKey },
    timeout: 30_000,
  })
}

export function getFontMatch(jobId: string, signal?: AbortSignal): Promise<FontMatchStatus> {
  return apiClient.get(`/api/v2/font-matching/jobs/${encodeURIComponent(jobId)}`, { signal, timeout: 15_000 })
}

export function previewMatchedFonts(jobId: string, text: string, signal?: AbortSignal):
Promise<operations['previewMatchedFonts']['responses'][200]['content']['application/json']> {
  return apiClient.post(`/api/v2/font-matching/jobs/${encodeURIComponent(jobId)}/previews`, { text }, { signal })
}
