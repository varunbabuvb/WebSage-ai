export type RetrievalMode = 'dense' | 'lexical' | 'hybrid'

export type FetchMethod = 'httpx' | 'playwright'

export type AnswerStatus = 'answered' | 'out_of_scope' | 'insufficient_evidence'

export interface HealthResponse {
  status: 'ok'
  model: string
  retrieval_mode: RetrievalMode
  active_sessions: number
}

export interface IngestResponse {
  session_id: string
  url: string
  title: string
  fetch_method: FetchMethod
  summary: string
  key_points: string[]
  chunk_count: number
}

export interface Citation {
  source_url: string
  chunk_index: number
  chunk_id?: string
  excerpt: string
  score?: number | null
}

export interface AskResponse {
  answer: string
  status: AnswerStatus
  citations: Citation[]
  session_id?: string | null
}

export interface StreamStatusEvent {
  event: 'status'
  node: string
}

export interface StreamTokenEvent {
  event: 'token'
  content: string
}

export interface StreamFinalEvent {
  event: 'final'
  session_id: string
  thread_id: string
  answer: string
  status: AnswerStatus
  answerable: boolean
  citations: Citation[]
  relevance: string
}

export interface StreamErrorEvent {
  event: 'error'
  status_code?: number
  detail: string
}

export type StreamAskEvent =
  | StreamStatusEvent
  | StreamTokenEvent
  | StreamFinalEvent
  | StreamErrorEvent

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  status?: AnswerStatus
  citations?: Citation[]
  isStreaming?: boolean
  statusLabel?: string
  error?: string
}
