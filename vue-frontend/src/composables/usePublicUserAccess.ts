import { useAuthStore } from '@/stores/authStore'
import { useRuntimeStore } from '@/stores/runtimeStore'
import type { PublicFeatureKey, PublicModelKey } from '@/api/v2/auth'
import { localModelInstalled, requiredLocalModels, type ManagedModelKey } from '@/utils/localModelAvailability'

export function usePublicUserAccess() {
  const auth = useAuthStore()
  const runtime = useRuntimeStore()

  function restricted(): boolean {
    return runtime.capabilities?.profile === 'public' && !auth.isAdmin
  }

  function featureAllowed(feature: PublicFeatureKey): boolean {
    return !restricted() || runtime.capabilities?.publicUserPolicy.features[feature] !== false
  }

  function modelAllowed(model: PublicModelKey): boolean {
    return localModelInstalled(model, runtime.capabilities?.installedModels ?? []) &&
      modelPermitted(model)
  }

  function modelPermitted(model: ManagedModelKey): boolean {
    const policy: Partial<Record<ManagedModelKey, boolean>> | undefined = runtime.capabilities?.publicUserPolicy.models
    return !restricted() || (policy?.[model] !== false &&
      (!requiredLocalModels(model).includes('detector_default') || policy?.detector_default !== false))
  }

  function lamaDisableResizeEditable(): boolean {
    return (
      !restricted() ||
      runtime.capabilities?.publicUserPolicy.settings.lamaDisableResize.editable !== false
    )
  }

  function lamaDisableResizeValue(): boolean {
    return runtime.capabilities?.publicUserPolicy.settings.lamaDisableResize.value ?? false
  }

  function parallelAllowed(): boolean {
    return (
      !restricted() || runtime.capabilities?.publicUserPolicy.settings.parallel.allowed !== false
    )
  }

  function maxDeepLearningConcurrency(): number | null {
    if (runtime.capabilities?.profile !== 'public') return null
    return runtime.capabilities.scheduling.maxDeepLearningConcurrency
  }

  return {
    featureAllowed,
    lamaDisableResizeEditable,
    lamaDisableResizeValue,
    maxDeepLearningConcurrency,
    modelAllowed,
    modelPermitted,
    parallelAllowed,
    restricted,
  }
}
