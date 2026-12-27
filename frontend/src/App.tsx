import { useCallback, useEffect, useRef, useState } from 'react'
import './App.css'
import { BrandLogo } from './components/BrandLogo'
import { ChatPanel } from './components/ChatPanel'
import { EmptyState } from './components/EmptyState'
import { LoadingState } from './components/LoadingState'
import { SummaryPanel } from './components/SummaryPanel'
import { UrlInputBar } from './components/UrlInputBar'
import {
  API_BASE_URL,
  ApiError,
  askQuestion,
  checkHealth,
  deleteSession,
  ingestUrl,
  streamQuestion,
} from './services/api'
import type { ChatMessage, Citation, HealthResponse, IngestResponse } from './types/api'
import { validateClientUrl } from './utils/url'

function createId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

function App() {
  const [urlInput, setUrlInput] = useState('')
  const [loadingTargetUrl, setLoadingTargetUrl] = useState('')
  const [validationError, setValidationError] = useState<string | null>(null)
  const [ingestError, setIngestError] = useState<string | null>(null)
  const [isIngesting, setIsIngesting] = useState(false)
  const [session, setSession] = useState<IngestResponse | null>(null)

  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [isAnswering, setIsAnswering] = useState(false)
  const [streamEnabled, setStreamEnabled] = useState(true)
  const [inspectedCitation, setInspectedCitation] = useState<Citation | null>(null)

  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [backendOffline, setBackendOffline] = useState(false)

  const ingestAbortRef = useRef<AbortController | null>(null)
  const ingestRequestIdRef = useRef(0)
  const askAbortRef = useRef<AbortController | null>(null)

  const refreshHealth = useCallback(async () => {
    try {
      const info = await checkHealth()
      setHealth(info)
      setBackendOffline(false)
    } catch {
      setHealth(null)
      setBackendOffline(true)
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    checkHealth(controller.signal)
      .then((info) => {
        setHealth(info)
        setBackendOffline(false)
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === 'AbortError') {
          return
        }
        setHealth(null)
        setBackendOffline(true)
      })

    return () => {
      controller.abort()
      ingestAbortRef.current?.abort()
      askAbortRef.current?.abort()
    }
  }, [])

  const runQuestionOnSession = useCallback(
    async (targetSession: IngestResponse, question: string) => {
      const userMessage: ChatMessage = {
        id: createId(),
        role: 'user',
        content: question,
      }
      const assistantId = createId()
      const assistantPlaceholder: ChatMessage = {
        id: assistantId,
        role: 'assistant',
        content: '',
        isStreaming: true,
        statusLabel: 'prepare_chunks',
      }

      setMessages((prev) => [...prev, userMessage, assistantPlaceholder])
      setIsAnswering(true)

      askAbortRef.current?.abort()
      const controller = new AbortController()
      askAbortRef.current = controller

      const mode = health?.retrieval_mode ?? 'hybrid'

      try {
        if (streamEnabled) {
          let receivedFinal = false
          await streamQuestion(
            targetSession.session_id,
            question,
            {
              onStatus: (node) => {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId ? { ...m, statusLabel: node } : m,
                  ),
                )
              },
              onToken: (token) => {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId ? { ...m, content: m.content + token } : m,
                  ),
                )
              },
              onFinal: (finalEvt) => {
                receivedFinal = true
                if (finalEvt.citations.length > 0) {
                  setInspectedCitation(finalEvt.citations[0])
                }
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId
                      ? {
                          ...m,
                          content: finalEvt.answer || m.content,
                          status: finalEvt.status,
                          citations: finalEvt.citations,
                          isStreaming: false,
                        }
                      : m,
                  ),
                )
              },
              onError: (err) => {
                receivedFinal = true
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantId
                      ? { ...m, error: err.message, isStreaming: false }
                      : m,
                  ),
                )
              },
            },
            mode,
            controller.signal,
          )
          if (!receivedFinal) {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, isStreaming: false } : m,
              ),
            )
          }
        } else {
          const answer = await askQuestion(
            targetSession.session_id,
            question,
            mode,
            controller.signal,
          )
          if (answer.citations.length > 0) {
            setInspectedCitation(answer.citations[0])
          }
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    content: answer.answer,
                    status: answer.status,
                    citations: answer.citations,
                    isStreaming: false,
                  }
                : m,
            ),
          )
        }
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    content: m.content || 'Reply stopped before completion.',
                    isStreaming: false,
                  }
                : m,
            ),
          )
          return
        }
        const message =
          error instanceof Error ? error.message : 'Unable to answer question.'
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, error: message, isStreaming: false } : m,
          ),
        )
      } finally {
        if (askAbortRef.current === controller) {
          setIsAnswering(false)
        }
      }
    },
    [health?.retrieval_mode, streamEnabled],
  )

  const handleIngest = useCallback(
    async (
      rawUrl: string,
      options?: { forcePlaywright?: boolean; retryQuestion?: string },
    ) => {
      const clientErr = validateClientUrl(rawUrl)
      if (clientErr) {
        setValidationError(clientErr)
        return
      }

      setValidationError(null)
      setIngestError(null)

      askAbortRef.current?.abort()
      ingestAbortRef.current?.abort()
      const controller = new AbortController()
      ingestAbortRef.current = controller
      const requestId = ++ingestRequestIdRef.current

      const previousSession = session
      setUrlInput(rawUrl)
      setLoadingTargetUrl(rawUrl)
      setIsIngesting(true)
      setIsAnswering(false)

      try {
        const ingested = await ingestUrl(rawUrl, controller.signal, options)
        if (ingestRequestIdRef.current !== requestId) {
          return
        }

        if (previousSession && previousSession.session_id !== ingested.session_id) {
          void deleteSession(previousSession.session_id)
        }

        setSession(ingested)
        setUrlInput(ingested.url)
        setMessages([])
        setInspectedCitation(null)
        setBackendOffline(false)
        setIsIngesting(false)
        setLoadingTargetUrl('')
        void refreshHealth()

        if (options?.retryQuestion) {
          void runQuestionOnSession(ingested, options.retryQuestion)
        }
      } catch (error) {
        if (ingestRequestIdRef.current !== requestId) {
          return
        }
        if (error instanceof DOMException && error.name === 'AbortError') {
          if (previousSession) {
            setUrlInput(previousSession.url)
          }
          return
        }

        const message =
          error instanceof Error ? error.message : 'Unable to read that webpage.'
        setIngestError(message)
        if (previousSession) {
          setUrlInput(previousSession.url)
        }
        if (error instanceof ApiError && error.statusCode === 0) {
          setBackendOffline(true)
        }
      } finally {
        if (ingestRequestIdRef.current === requestId) {
          setIsIngesting(false)
          setLoadingTargetUrl('')
        }
      }
    },
    [refreshHealth, runQuestionOnSession, session],
  )

  const handleCancelIngest = () => {
    ingestAbortRef.current?.abort()
  }

  const handleForceBrowserRender = useCallback(
    (retryQuestion?: string) => {
      if (!session || isIngesting) {
        return
      }
      void handleIngest(session.url, { forcePlaywright: true, retryQuestion })
    },
    [handleIngest, isIngesting, session],
  )

  const handleResetSession = () => {
    ingestRequestIdRef.current += 1
    askAbortRef.current?.abort()
    ingestAbortRef.current?.abort()
    if (session?.session_id) {
      void deleteSession(session.session_id)
    }
    setSession(null)
    setMessages([])
    setInspectedCitation(null)
    setUrlInput('')
    setLoadingTargetUrl('')
    setValidationError(null)
    setIngestError(null)
    setIsIngesting(false)
    setIsAnswering(false)
    void refreshHealth()
  }

  const handleSendQuestion = async (question: string) => {
    if (!session || isAnswering) {
      return
    }
    await runQuestionOnSession(session, question)
  }

  const handleCancelQuestion = () => {
    askAbortRef.current?.abort()
  }

  const inWorkspace = Boolean(session) && !isIngesting

  return (
    <div className="app-frame">
      <header className={`topbar ${inWorkspace ? 'is-workspace' : ''}`}>
        <div className="topbar-inner">
          <button
            type="button"
            className="brand-home-btn"
            onClick={inWorkspace ? handleResetSession : undefined}
            title={inWorkspace ? 'Return to start page' : 'WebSage AI'}
          >
            <BrandLogo compact={inWorkspace} />
          </button>

          {inWorkspace ? (
            <div className="topbar-url-slot">
              <UrlInputBar
                url={urlInput}
                onUrlChange={(value) => {
                  setUrlInput(value)
                  if (validationError) {
                    setValidationError(null)
                  }
                }}
                onSubmit={(submittedUrl) => void handleIngest(submittedUrl)}
                onResetSession={handleResetSession}
                isLoading={isIngesting}
                hasActiveSession={true}
                validationError={validationError}
                compact={true}
              />
            </div>
          ) : (
            <nav className="topbar-nav" aria-label="Documentation">
              <a
                href={`${API_BASE_URL}/docs`}
                target="_blank"
                rel="noopener noreferrer"
              >
                API docs
              </a>
            </nav>
          )}

          <div
            className={`status-indicator ${
              backendOffline ? 'is-offline' : health ? 'is-online' : ''
            }`}
            title={health ? `Model: ${health.model}` : undefined}
          >
            <span className="status-dot" aria-hidden="true" />
            {backendOffline ? (
              <>
                <span>API offline</span>
                <button
                  type="button"
                  className="status-retry-btn"
                  onClick={() => void refreshHealth()}
                >
                  Retry
                </button>
              </>
            ) : health ? (
              <span>
                Ready
                <span className="status-model"> ({health.model})</span>
              </span>
            ) : (
              <span>Connecting...</span>
            )}
          </div>
        </div>
      </header>

      {ingestError && (
        <div className="error-strip-wrap">
          <div className="error-strip" role="alert">
            <span>{ingestError}</span>
            <button
              type="button"
              className="error-dismiss-btn"
              onClick={() => setIngestError(null)}
              aria-label="Dismiss error"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      <div className="app-content">
        {isIngesting ? (
          <LoadingState targetUrl={loadingTargetUrl} onCancel={handleCancelIngest} />
        ) : session ? (
          <main className="workspace-split">
            <SummaryPanel
              session={session}
              inspectedCitation={inspectedCitation}
              onForceBrowserRender={handleForceBrowserRender}
              isLoading={isIngesting}
            />
            <ChatPanel
              messages={messages}
              isAnswering={isAnswering}
              streamEnabled={streamEnabled}
              onToggleStream={setStreamEnabled}
              onSendQuestion={(q) => void handleSendQuestion(q)}
              onCancelQuestion={handleCancelQuestion}
              pageTitle={session.title}
              fetchMethod={session.fetch_method}
              onRetryInBrowser={handleForceBrowserRender}
              activeCitation={inspectedCitation}
              onInspectCitation={setInspectedCitation}
            />
          </main>
        ) : (
          <main className="landing-container">
            <EmptyState
              url={urlInput}
              onUrlChange={(value) => {
                setUrlInput(value)
                if (validationError) {
                  setValidationError(null)
                }
              }}
              onSubmitUrl={(submittedUrl) => void handleIngest(submittedUrl)}
              onResetSession={handleResetSession}
              validationError={validationError}
              isLoading={isIngesting}
            />
          </main>
        )}
      </div>
    </div>
  )
}

export default App
