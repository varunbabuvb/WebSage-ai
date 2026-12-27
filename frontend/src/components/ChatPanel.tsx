import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { ChatMessage, Citation, FetchMethod } from '../types/api'
import { CitationList } from './CitationList'

interface ChatPanelProps {
  messages: ChatMessage[]
  isAnswering: boolean
  streamEnabled: boolean
  onToggleStream: (enabled: boolean) => void
  onSendQuestion: (question: string) => void
  onCancelQuestion: () => void
  pageTitle: string
  fetchMethod: FetchMethod
  onRetryInBrowser?: (retryQuestion?: string) => void
  activeCitation: Citation | null
  onInspectCitation: (citation: Citation) => void
}

const SUGGESTED_PROMPTS = [
  'What are the main takeaways on this page?',
  'Which specific names, dates, or numbers are stated?',
  'Does this page list pricing or availability?',
]

const NODE_LABELS: Record<string, string> = {
  prepare_chunks: 'Preparing page sections...',
  contextualize_query: 'Reviewing follow-up context...',
  retrieve_evidence: 'Searching relevant passages...',
  check_relevance: 'Checking question scope...',
  generate_answer: 'Writing cited reply...',
  out_of_scope: 'Checking question scope...',
  insufficient_evidence: 'Verifying available evidence...',
}

export function ChatPanel({
  messages,
  isAnswering,
  streamEnabled,
  onToggleStream,
  onSendQuestion,
  onCancelQuestion,
  pageTitle,
  fetchMethod,
  onRetryInBrowser,
  activeCitation,
  onInspectCitation,
}: ChatPanelProps) {
  const [draft, setDraft] = useState('')
  const [showJumpButton, setShowJumpButton] = useState(false)

  const scrollAreaRef = useRef<HTMLDivElement | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)
  const isNearBottomRef = useRef(true)
  const forceScrollRef = useRef(false)

  const scrollToBottom = useCallback((behavior: ScrollBehavior = 'smooth') => {
    bottomRef.current?.scrollIntoView({ behavior, block: 'end' })
    isNearBottomRef.current = true
    setShowJumpButton(false)
  }, [])

  const handleScroll = () => {
    const el = scrollAreaRef.current
    if (!el) {
      return
    }
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight
    const nearBottom = distanceFromBottom < 80
    isNearBottomRef.current = nearBottom
    setShowJumpButton(!nearBottom && messages.length > 0)
  }

  useEffect(() => {
    if (forceScrollRef.current || isNearBottomRef.current) {
      forceScrollRef.current = false
      const frame = requestAnimationFrame(() => {
        bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
      })
      return () => cancelAnimationFrame(frame)
    }
    return undefined
  }, [messages])

  const submitQuestion = (question: string) => {
    forceScrollRef.current = true
    isNearBottomRef.current = true
    setShowJumpButton(false)
    onSendQuestion(question)
  }

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const trimmed = draft.trim()
    if (!trimmed || isAnswering) {
      return
    }
    submitQuestion(trimmed)
    setDraft('')
  }

  const handleSuggestedPrompt = (prompt: string) => {
    if (isAnswering) {
      return
    }
    submitQuestion(prompt)
  }

  return (
    <section className="chat-panel" aria-label="Conversation">
      <div className="chat-header">
        <div className="chat-heading-group">
          <h2 className="chat-title">Conversation</h2>
          <p className="chat-subtitle">
            Replies stay strictly tied to <strong>{pageTitle}</strong>.
          </p>
        </div>

        <label
          className="stream-switch"
          title="Stream reply text as it is generated"
        >
          <span className="stream-label">Live streaming</span>
          <input
            type="checkbox"
            checked={streamEnabled}
            onChange={(e) => onToggleStream(e.target.checked)}
            disabled={isAnswering}
          />
          <span className="stream-state">{streamEnabled ? 'On' : 'Off'}</span>
        </label>
      </div>

      <div className="chat-scroll-wrap">
        <div
          ref={scrollAreaRef}
          onScroll={handleScroll}
          className="chat-messages"
          role="log"
          aria-live="polite"
        >
          {messages.length === 0 ? (
            <div className="chat-empty">
              <h3 className="chat-empty-title">Ask a question about this page</h3>
              <p className="chat-empty-hint">
                Start with a suggestion below or ask follow-up questions in plain language.
              </p>
              <div className="prompt-suggestions">
                {SUGGESTED_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="prompt-btn"
                    onClick={() => handleSuggestedPrompt(prompt)}
                    disabled={isAnswering}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="chat-thread">
              {messages.map((msg, msgIdx) => {
                const precedingQuestion =
                  msgIdx > 0 && messages[msgIdx - 1]?.role === 'user'
                    ? messages[msgIdx - 1].content
                    : undefined
                return (
                  <article
                    key={msg.id}
                    className={`turn ${msg.role === 'user' ? 'is-user' : 'is-assistant'}`}
                  >
                    <div className="turn-author">
                      {msg.role === 'user' ? 'You' : 'WebSage AI'}
                    </div>
                    <div className={`turn-body ${msg.error ? 'is-error' : ''}`}>
                      {msg.error ? (
                        <p className="turn-error-text">{msg.error}</p>
                      ) : msg.content ? (
                        msg.role === 'assistant' ? (
                          <div className="markdown-body">
                            <ReactMarkdown
                              remarkPlugins={[remarkGfm]}
                              components={{
                                a: ({ ...props }) => (
                                  <a
                                    {...props}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                  />
                                ),
                              }}
                            >
                              {msg.content}
                            </ReactMarkdown>
                            {msg.isStreaming && (
                              <span className="stream-cursor" aria-hidden="true" />
                            )}
                          </div>
                        ) : (
                          <p className="user-text">{msg.content}</p>
                        )
                      ) : (
                        <p className="thinking-line">
                          <span className="pulse-dot" aria-hidden="true" />
                          {msg.statusLabel
                            ? NODE_LABELS[msg.statusLabel] ?? 'Working...'
                            : 'Writing cited reply...'}
                        </p>
                      )}

                      {msg.role === 'assistant' && !msg.isStreaming && !msg.error && (
                        <CitationList
                          status={msg.status}
                          citations={msg.citations}
                          activeCitation={activeCitation}
                          onInspectCitation={onInspectCitation}
                          fetchMethod={fetchMethod}
                          onRetryInBrowser={
                            onRetryInBrowser
                              ? () => onRetryInBrowser(precedingQuestion)
                              : undefined
                          }
                          disableRetry={isAnswering}
                        />
                      )}
                    </div>
                  </article>
                )
              })}
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {showJumpButton && (
          <button
            type="button"
            className="jump-latest-btn"
            onClick={() => scrollToBottom('smooth')}
          >
            Jump to latest
          </button>
        )}
      </div>

      <form className="chat-composer" onSubmit={handleSubmit}>
        <div className="chat-composer-inner">
          <input
            type="text"
            className="chat-input"
            placeholder="Ask a follow-up question about this page..."
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            disabled={isAnswering}
            aria-label="Follow-up question"
          />
          {isAnswering ? (
            <button
              type="button"
              className="btn-stop"
              onClick={onCancelQuestion}
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              className="btn-primary"
              disabled={!draft.trim()}
            >
              Ask
            </button>
          )}
        </div>
      </form>
    </section>
  )
}
