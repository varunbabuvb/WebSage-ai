import { useState } from 'react'

interface PreviewCitation {
  id: number
  chunk: number
  score: string
  quote: string
}

const PREVIEW_CITATIONS: PreviewCitation[] = [
  {
    id: 1,
    chunk: 0,
    score: '1.00',
    quote:
      '“The world as we have created it is a process of our thinking. It cannot be changed without changing our thinking.” — Albert Einstein',
  },
  {
    id: 2,
    chunk: 1,
    score: '0.84',
    quote:
      '“Try not to become a man of success. Rather become a man of value.” — Albert Einstein · Tags: adulthood, success, value',
  },
]

interface ProductPreviewCardProps {
  onTryDemo: () => void
  isLoading: boolean
}

export function ProductPreviewCard({ onTryDemo, isLoading }: ProductPreviewCardProps) {
  const [selectedIdx, setSelectedIdx] = useState(0)
  const activeQuote = PREVIEW_CITATIONS[selectedIdx]

  return (
    <div className="preview-window" aria-label="Interactive workspace preview">
      <div className="preview-chrome">
        <div className="preview-dots" aria-hidden="true">
          <span />
          <span />
          <span />
        </div>
        <div className="preview-url-pill">https://quotes.toscrape.com/js/</div>
        <button
          type="button"
          className="preview-try-btn"
          onClick={onTryDemo}
          disabled={isLoading}
        >
          Try Live Demo ↗
        </button>
      </div>

      <div className="preview-body">
        <div className="preview-sidebar">
          <div className="preview-badge-row">
            <span className="preview-pill">Page Summary</span>
            <span className="preview-meta">2 chunks</span>
          </div>
          <h3 className="preview-title">Quotes to Scrape</h3>
          <p className="preview-summary">
            A dynamic collection of quotes from authors including Albert Einstein, J.K. Rowling,
            and Jane Austen, organized with topic tags.
          </p>
          <ul className="preview-points">
            <li>Features three Albert Einstein quotes on thinking and value.</li>
            <li>Each quote includes topic tags for quick filtering.</li>
          </ul>
          <div className="preview-inspector">
            <div className="preview-inspector-head">
              <span>Source Preview · Chunk #{activeQuote.chunk}</span>
              <span>Score {activeQuote.score}</span>
            </div>
            <blockquote>{activeQuote.quote}</blockquote>
          </div>
        </div>

        <div className="preview-chat">
          <div className="preview-chat-head">
            <span className="preview-chat-title">Grounded Conversation</span>
            <span className="preview-stream-tag">Live stream</span>
          </div>

          <div className="preview-user-msg">
            Which quotes by Albert Einstein appear on this page?
          </div>

          <div className="preview-ai-msg">
            <div className="preview-ai-label">
              <span className="preview-grounded">Grounded Answer</span>
            </div>
            <p>Three quotes by Albert Einstein appear on the page:</p>
            <ul>
              <li>Changing our thinking to change the world we created.</li>
              <li>Living life as though nothing is a miracle or everything is.</li>
              <li>Becoming a person of value rather than only success.</li>
            </ul>
            <div className="preview-citation-row">
              {PREVIEW_CITATIONS.map((item, idx) => (
                <button
                  key={item.id}
                  type="button"
                  className={`preview-cit-btn ${selectedIdx === idx ? 'is-active' : ''}`}
                  onClick={() => setSelectedIdx(idx)}
                >
                  Source {item.id} · Chunk #{item.chunk}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
