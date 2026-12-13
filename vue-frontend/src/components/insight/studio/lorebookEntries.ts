import type { LorebookEntryNode } from '@/types/characterStudio'
import { createUuid } from '@/utils/uuid'

export function newEntry(comment: string): LorebookEntryNode {
  return {
    id: createUuid(),
    comment,
    keys: [],
    secondary_keys: [],
    content: '',
    enabled: true,
    constant: false,
    selective: true,
    priority: 100,
    position: 'before_char',
    depth: 4,
    probability: 100,
    prevent_recursion: true,
    children: [],
  }
}

export function moveEntry(entries: LorebookEntryNode[], index: number, offset: -1 | 1) {
  const result = [...entries]
  const [item] = result.splice(index, 1)
  result.splice(index + offset, 0, item!)
  return result
}
