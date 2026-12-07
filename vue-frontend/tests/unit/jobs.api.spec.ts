import { beforeEach, describe, expect, it, vi } from 'vitest'

const { getMock, postMock } = vi.hoisted(() => ({
  getMock: vi.fn(),
  postMock: vi.fn(),
}))

vi.mock('@/api/client', () => ({
  apiClient: {
    get: getMock,
    post: postMock,
  },
}))

import { jobsApi } from '@/api/v2/jobs'

describe('jobs v2 api contracts', () => {
  beforeEach(() => {
    getMock.mockReset()
    postMock.mockReset()
  })

  it('supports one combined queue and history snapshot', async () => {
    getMock.mockResolvedValue({ items: [], nextCursor: null })

    await jobsApi.list('queue')
    await jobsApi.list('history')
    await jobsApi.list('all')

    expect(getMock).toHaveBeenNthCalledWith(1, '/api/v2/jobs?scope=queue')
    expect(getMock).toHaveBeenNthCalledWith(2, '/api/v2/jobs?scope=history&limit=200')
    expect(getMock).toHaveBeenNthCalledWith(3, '/api/v2/jobs?scope=all&limit=200')
  })

  it.each(['pause', 'continue', 'cancel'] as const)(
    'encodes the job identity for the %s command',
    async (command) => {
      postMock.mockResolvedValue({ jobId: 'job/id one' })

      await jobsApi[command]('job/id one')

      expect(postMock).toHaveBeenCalledWith(
        `/api/v2/jobs/job%2Fid%20one/${command}`,
      )
    },
  )

  it('only sends a translation channel override when explicitly requested', async () => {
    const jobId = 'job/id one'
    const endpoint = '/api/v2/jobs/job%2Fid%20one/resume'
    postMock.mockResolvedValue({ jobId, status: 'queued' })

    await jobsApi.resume(jobId)
    await jobsApi.resume(jobId, { useCurrentTranslationChannel: true })

    expect(postMock).toHaveBeenNthCalledWith(1, endpoint, undefined)
    expect(postMock).toHaveBeenNthCalledWith(2, endpoint, { useCurrentTranslationChannel: true })
  })

  it('keeps a replay key for retry commands that can create a new attempt', async () => {
    postMock.mockResolvedValue({ jobId: 'retry-1' })

    await jobsApi.retry('job/id one')

    expect(postMock).toHaveBeenCalledWith(
      '/api/v2/jobs/job%2Fid%20one/retry',
      { strategy: 'current' },
      {
        headers: {
          'Idempotency-Key': expect.stringMatching(
            /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/,
          ),
        },
      },
    )
  })

  it('deduplicates snapshot identities while preserving their order', async () => {
    getMock.mockResolvedValue({ items: [] })

    await jobsApi.snapshot(['job-1', 'job-1', 'job/id two'])

    expect(getMock).toHaveBeenCalledWith(
      '/api/v2/jobs/snapshot?job_id=job-1&job_id=job%2Fid+two',
    )
  })

  it('rejects a snapshot beyond the backend contract before issuing a request', () => {
    const jobIds = Array.from({ length: 201 }, (_, index) => `job-${index}`)

    expect(() => jobsApi.snapshot(jobIds)).toThrow('一次最多读取 200 个任务快照')
    expect(getMock).not.toHaveBeenCalled()
  })
})
