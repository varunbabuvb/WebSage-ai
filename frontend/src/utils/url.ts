export function validateClientUrl(rawUrl: string): string | null {
  const trimmed = rawUrl.trim()
  if (!trimmed) {
    return 'Enter a webpage URL to analyze.'
  }
  try {
    const parsed = new URL(trimmed)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return 'Only http:// and https:// URLs are supported.'
    }
    if (!parsed.hostname) {
      return 'Enter a valid URL including a domain name.'
    }
    return null
  } catch {
    return 'Please enter a valid URL (for example, https://example.com).'
  }
}
