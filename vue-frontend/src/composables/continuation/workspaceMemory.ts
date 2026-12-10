export function readWorkspaceMemory<T>(key: string | undefined): T | undefined {
  if (!key) return
  try {
    const value = localStorage.getItem(key)
    if (value) return JSON.parse(value) as T
  } catch {
    return
  }
}

export function writeWorkspaceMemory(key: string | undefined, value?: object): boolean {
  if (!key) return false
  try {
    if (value) localStorage.setItem(key, JSON.stringify(value))
    else localStorage.removeItem(key)
    return true
  } catch {
    return false
  }
}
