import facets from '../../../src/shared/studio_personality.json'
import type { StudioPersonalityFacet } from '@/types/characterStudio'

export const facetLabels = {
  ...facets.core, ...facets.daily, ...facets.background,
} satisfies Record<StudioPersonalityFacet, string>

const keys = (group: object) => Object.keys(group) as StudioPersonalityFacet[]
export const coreFacets = keys(facets.core)
export const allFacets = keys(facetLabels)

export const facetGroups = [
  { title: '人格与表达', items: coreFacets },
  { title: '日常与偏好', items: keys(facets.daily) },
  { title: '原作背景', items: keys(facets.background) },
]

export const personalityPresets = [
  { id: 'core', label: '纯粹人格', items: coreFacets, hint: '保留思维、语气和反应方式，不带入具体喜好、物品或身世。' },
  { id: 'daily', label: '人格与习惯', items: [...coreFacets, ...keys(facets.daily)], hint: '再保留口癖、日常习惯和喜好，不带入原作身份与经历。' },
  { id: 'all', label: '完整还原', items: allFacets, hint: '同时还原有依据的特长、外貌、身份、经历和人物关系。' },
]
