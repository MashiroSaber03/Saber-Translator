import type {
  CharacterStudioDocument,
  CharacterStudioGreetingOption,
} from '@/types/characterStudio'

export function studioCharacterName(identity: CharacterStudioDocument['identity'], unboundLabel: string) {
  return identity.design?.nameMode === 'unbound' && identity.name === '未命名角色'
    ? unboundLabel : identity.name
}

export function displayStudioText(text: string, identity: CharacterStudioDocument['identity']) {
  const name = studioCharacterName(identity, '我')
  return text.replace(/\{\{(char|user)\}\}/gi, (_, key: string) => key.toLowerCase() === 'char' ? name : '你')
}

export function buildCharacterStudioGreetingOptions(
  document: CharacterStudioDocument | null | undefined,
): CharacterStudioGreetingOption[] {
  if (!document) return []

  const greetings: CharacterStudioGreetingOption[] = []
  const firstMessage = String(document.coreMessages.first_message || '').trim()
  if (firstMessage) {
    greetings.push({
      greeting_id: 'first',
      label: '主问候',
      content: displayStudioText(firstMessage, document.identity),
      source: { type: 'first_message', index: 0 },
    })
  }

  for (const [index, item] of (document.coreMessages.alternate_greetings || []).entries()) {
    const content = String(item || '').trim()
    if (!content) continue
    greetings.push({
      greeting_id: `alternate-${index}`,
      label: `备用问候 ${index + 1}`,
      content: displayStudioText(content, document.identity),
      source: { type: 'alternate_greeting', index },
    })
  }

  return greetings
}
