import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { ChatMessage, Citation } from '../types/api'
import { CitationList } from './CitationList'

interface ChatPanelProps {
  messages: ChatMessage[]
  isAnswering: boolean
  streamEnabled: boolean
  onToggleStream: (enabled: boolean) => void
  onSendQuestion: (question: string) => void
  onCancelQuestion: () => void
  pageTitle: string
  activeCitation: Citation | null
  onInspectCitation: (citation: Citation) => void
}

const SUGGESTED_PROMPTS = [
  'What are the main takeaways on this page?',
  'What specific names, dates, or numbers are mentioned?',
  'Does this page mention pricing or availability?',
]

const NODE_LABELS: Record<string, string> = {
  prepare_chunks: 'Preparing page sections...',
  contextualize_query: 'Understanding follow-up context...',
  retrieve_evidence: 'Finding relevant passages...',
  check_relevance: 'Checking question scope...',
  generate_answer: 'Writing grounded answer...',
  out_of_scope: 'Checking scope...',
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
        <div className="chat-title-group">
          <div className="chat-title-row">
            <span className="chat-dot" aria-hidden="true" />
            <h2 className="chat-title">Conversation</h2>
          </div>
          <p className="chat-subtitle">
            Answers stay grounded in <strong>{pageTitle}</strong> with source excerpts.
          </p>
        </div>

        <label
          className="stream-toggle"
          title="Toggle live answer streaming vs. standard response"
        >
          <span className="toggle-kicker">Stream</span>
          <input
            type="checkbox"
            checked={streamEnabled}
            onChange={(e) => onToggleStream(e.target.checked)}
            disabled={isAnswering}
          />
          <span className="toggle-pill">{streamEnabled ? 'On' : 'Off'}</span>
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
              <p className="chat-empty-kicker">Ready for questions</p>
              <h3 className="chat-empty-title">Ask anything about this page</h3>
              <p className="chat-empty-hint">
                Pick a starter prompt below or ask follow-up questions naturally — previous turns
                stay in context.
              </p>
              <div className="prompt-chips">
                {SUGGESTED_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="prompt-chip"
                    onClick={() => handleSuggestedPrompt(prompt)}
                    disabled={isAnswering}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => (
              <article
                key={msg.id}
                className={`message-row ${msg.role === 'user' ? 'is-user' : 'is-assistant'}`}
              >
                <div className="message-meta">
                  {msg.role === 'user' ? 'You' : 'WebSage AI'}
                </div>
                <div className={`message-bubble ${msg.error ? 'is-error' : ''}`}>
                  {msg.error ? (
                    <p>{msg.error}</p>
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
                      <p className="message-text">{msg.content}</p>
                    )
                  ) : (
                    <p className="thinking-text">
                      <span className="spinner-dot" aria-hidden="true" />
                      {msg.statusLabel
                        ? NODE_LABELS[msg.statusLabel] ?? 'Working...'
                        : 'Writing grounded answer...'}
                    </p>
                  )}

                  {msg.role === 'assistant' && !msg.isStreaming && !msg.error && (
                    <CitationList
                      status={msg.status}
                      citations={msg.citations}
                      activeCitation={activeCitation}
                      onInspectCitation={onInspectCitation}
                    />
                  )}
                </div>
              </article>
            ))
          )}
          <div ref={bottomRef} />
        </div>

        {showJumpButton && (
          <button
            type="button"
            className="jump-latest-btn"
            onClick={() => scrollToBottom('smooth')}
          >
            Jump to latest ↓
          </button>
        )}
      </div>

      <form className="chat-input-form" onSubmit={handleSubmit}>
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
            className="btn-gold"
            disabled={!draft.trim()}
          >
            Ask
          </button>
        )}
      </form>
    </section>
  )
}
