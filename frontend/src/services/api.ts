import type {
  AskResponse,
  HealthResponse,
  IngestResponse,
  RetrievalMode,
  StreamAskEvent,
  StreamErrorEvent,
  StreamFinalEvent,
} from '../types/api'

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'
).replace(/\/+$/, '')

export class ApiError extends Error {
  statusCode: number

  constructor(message: string, statusCode: number = 0) {
    super(message)
    this.name = 'ApiError'
    this.statusCode = statusCode
  }
}

async function parseErrorResponse(response: Response): Promise<ApiError> {
  let detail = `Request failed with status ${response.status}`
  try {
    const data = (await response.json()) as { detail?: string }
    if (typeof data?.detail === 'string' && data.detail.trim()) {
      detail = data.detail
    }
  } catch {
    const fallbackText = await response.text().catch(() => '')
    if (fallbackText.trim()) {
      detail = fallbackText.trim()
    }
  }
  return new ApiError(detail, response.status)
}

export async function checkHealth(signal?: AbortSignal): Promise<HealthResponse> {
  try {
    const response = await fetch(`${API_BASE_URL}/health`, { signal })
    if (!response.ok) {
      throw await parseErrorResponse(response)
    }
    return (await response.json()) as HealthResponse
  } catch (error) {
    if (error instanceof ApiError) {
      throw error
    }
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw error
    }
    throw new ApiError(
      `Unable to reach backend at ${API_BASE_URL}. Make sure FastAPI is running.`,
      0,
    )
  }
}

export async function ingestUrl(
  url: string,
  signal?: AbortSignal,
  options?: { forcePlaywright?: boolean },
): Promise<IngestResponse> {
  try {
    const payload: { url: string; force_playwright?: boolean } = { url }
    if (options?.forcePlaywright) {
      payload.force_playwright = true
    }
    const response = await fetch(`${API_BASE_URL}/ingest`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    })
    if (!response.ok) {
      throw await parseErrorResponse(response)
    }
    return (await response.json()) as IngestResponse
  } catch (error) {
    if (error instanceof ApiError) {
      throw error
    }
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw error
    }
    throw new ApiError(
      `Unable to reach backend at ${API_BASE_URL}. Make sure FastAPI is running.`,
      0,
    )
  }
}

export async function deleteSession(sessionId: string): Promise<void> {
  try {
    const response = await fetch(
      `${API_BASE_URL}/sessions/${encodeURIComponent(sessionId)}`,
      { method: 'DELETE' },
    )
    if (!response.ok && response.status !== 404) {
      throw await parseErrorResponse(response)
    }
  } catch (error) {
    if (error instanceof ApiError) {
      throw error
    }
  }
}

export async function askQuestion(
  sessionId: string,
  question: string,
  retrievalMode: RetrievalMode = 'hybrid',
  signal?: AbortSignal,
): Promise<AskResponse> {
  const response = await fetch(`${API_BASE_URL}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId,
      question,
      retrieval_mode: retrievalMode,
      stream: false,
    }),
    signal,
  })
  if (!response.ok) {
    throw await parseErrorResponse(response)
  }
  return (await response.json()) as AskResponse
}

export interface StreamHandlers {
  onStatus?: (node: string) => void
  onToken?: (token: string) => void
  onFinal?: (finalEvent: StreamFinalEvent) => void
  onError?: (error: ApiError) => void
}

function parseSseBlock(block: string): StreamAskEvent | null {
  const lines = block.split('\n')
  let eventName = ''
  const dataLines: string[] = []

  for (const line of lines) {
    if (line.startsWith('event:')) {
      eventName = line.slice('event:'.length).trim()
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice('data:'.length).trim())
    }
  }

  if (dataLines.length === 0) {
    return null
  }

  const parsed = JSON.parse(dataLines.join('\n')) as StreamAskEvent
  if (!('event' in parsed) && eventName) {
    return { ...(parsed as object), event: eventName } as StreamAskEvent
  }
  return parsed
}

export async function streamQuestion(
  sessionId: string,
  question: string,
  handlers: StreamHandlers,
  retrievalMode: RetrievalMode = 'hybrid',
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/ask/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: sessionId,
      question,
      retrieval_mode: retrievalMode,
      stream: true,
    }),
    signal,
  })

  if (!response.ok) {
    throw await parseErrorResponse(response)
  }

  if (!response.body) {
    throw new ApiError('Streaming response body is unavailable.', 502)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  const dispatchEvent = (evt: StreamAskEvent) => {
    if (evt.event === 'status') {
      handlers.onStatus?.(evt.node)
    } else if (evt.event === 'token') {
      handlers.onToken?.(evt.content)
    } else if (evt.event === 'final') {
      handlers.onFinal?.(evt)
    } else if (evt.event === 'error') {
      const errPayload = evt as StreamErrorEvent
      handlers.onError?.(
        new ApiError(errPayload.detail || 'Streaming failed.', errPayload.status_code ?? 502),
      )
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    if (value) {
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n')
    }

    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const rawBlock = buffer.slice(0, boundary).trim()
      buffer = buffer.slice(boundary + 2)
      if (rawBlock) {
        const evt = parseSseBlock(rawBlock)
        if (evt) {
          dispatchEvent(evt)
        }
      }
      boundary = buffer.indexOf('\n\n')
    }

    if (done) {
      const remaining = (buffer + decoder.decode()).trim()
      if (remaining) {
        const evt = parseSseBlock(remaining)
        if (evt) {
          dispatchEvent(evt)
        }
      }
      break
    }
  }
}
