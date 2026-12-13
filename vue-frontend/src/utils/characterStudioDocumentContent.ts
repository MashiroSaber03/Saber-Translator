import type { V2StudioDocumentContent } from '@/api/v2/studio'
import type { CharacterStudioDocument } from '@/types/characterStudio'

export function isStudioCardRegeneration({ identity, coreMessages, lorebook }: CharacterStudioDocument): boolean {
  return Boolean(identity.design && (
    identity.description || identity.personality || identity.scenario || coreMessages.first_message || lorebook.entries.length
  ))
}

export function characterStudioDocumentContent(
  document: CharacterStudioDocument,
): V2StudioDocumentContent {
  return {
    avatarAssetId: document.avatarAssetId,
    origin: document.origin,
    status: document.status,
    meta: {
      title: document.meta.title,
      tags: document.meta.tags,
    },
    identity: document.identity,
    coreMessages: document.coreMessages,
    lorebook: document.lorebook,
    regexScripts: document.regexScripts,
    stateTasks: document.stateTasks,
    exportArtifacts: document.exportArtifacts,
  }
}
