import type { PageContent } from '@/api/continuation'
import { canDrawContinuationPage } from '@/composables/continuation/promptValidation'

export type ContinuationImageVersion = PageContent['image_versions'][number]

export { canDrawContinuationPage as canDrawPage }

export function adoptedVersion(page: PageContent): ContinuationImageVersion | undefined {
  return page.image_versions.find(version => version.active)
}

export function pageThumbnail(page: PageContent): string {
  return adoptedVersion(page)?.thumbnailUrl || page.image_url
}

export function hasNewVersion(page: PageContent): boolean {
  const active = adoptedVersion(page)?.version ?? 0
  return page.image_versions.some(version => !version.automaticRepair && version.version > active)
}

export function pageStatus(page: PageContent): { label: string; tone: string } {
  if (page.status === 'failed') return { label: '出图失败', tone: 'danger' }
  if (page.status === 'generating') return { label: '出图中', tone: 'primary' }
  if (hasNewVersion(page)) return { label: '有新版', tone: 'primary' }
  if (page.status === 'stale') return { label: '分镜待更新', tone: 'warning' }
  if (adoptedVersion(page)?.review?.issues.some(issue => issue.severity === 'blocking')) return { label: '待核对', tone: 'warning' }
  if (page.lettering_pending) return { label: '排字待核对', tone: 'warning' }
  if (page.image_url) return { label: '已出图', tone: 'success' }
  return { label: canDrawContinuationPage(page) ? '待出图' : '待分镜', tone: 'neutral' }
}
