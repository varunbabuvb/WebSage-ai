import { useState } from 'react'

interface SpecimenSource {
  id: number
  chunk: number
  matchPercent: number
  quote: string
}

const SPECIMEN_SOURCES: SpecimenSource[] = [
  {
    id: 1,
    chunk: 0,
    matchPercent: 100,
    quote:
      '“The world as we have created it is a process of our thinking. It cannot be changed without changing our thinking.” — Albert Einstein',
  },
  {
    id: 2,
    chunk: 1,
    matchPercent: 84,
    quote:
      '“Try not to become a man of success. Rather become a man of value.” — Albert Einstein',
  },
]

interface ProductPreviewCardProps {
  onTryDemo: () => void
  isLoading: boolean
}

export function ProductPreviewCard({ onTryDemo, isLoading }: ProductPreviewCardProps) {
  const [selectedIdx, setSelectedIdx] = useState(0)
  const activeSource = SPECIMEN_SOURCES[selectedIdx]

  return (
    <aside className="specimen-pane" aria-label="Sample cited answer">
      <div className="specimen-header">
        <div>
          <p className="specimen-label">Sample verification</p>
          <p className="specimen-url">quotes.toscrape.com/js/</p>
        </div>
        <button
          type="button"
          className="specimen-load-btn"
          onClick={onTryDemo}
          disabled={isLoading}
        >
          Load this page
        </button>
      </div>

      <div className="specimen-exchange">
        <div className="specimen-question">
          <span className="specimen-role">Question</span>
          <p>Which quotes by Albert Einstein appear on this page?</p>
        </div>

        <div className="specimen-answer">
          <div className="specimen-answer-head">
            <span className="specimen-role">Grounded reply</span>
            <span className="specimen-verified">Verified in page text</span>
          </div>
          <p>Three quotes attributed to Albert Einstein appear in the rendered listing:</p>
          <ul className="specimen-bullets">
            <li>Changing our thinking to change the world we have created.</li>
            <li>Viewing life as if nothing is a miracle, or everything is.</li>
            <li>Becoming a person of value rather than chasing success alone.</li>
          </ul>

          <div className="specimen-sources-row" role="group" aria-label="Select sample passage">
            <span className="specimen-sources-label">Select a passage:</span>
            {SPECIMEN_SOURCES.map((item, idx) => (
              <button
                key={item.id}
                type="button"
                className={`specimen-source-btn ${selectedIdx === idx ? 'is-active' : ''}`}
                onClick={() => setSelectedIdx(idx)}
                aria-pressed={selectedIdx === idx}
              >
                Passage {item.id} (chunk {item.chunk})
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="specimen-excerpt-box" aria-live="polite">
        <div className="specimen-excerpt-meta">
          <span>Excerpt from chunk {activeSource.chunk}</span>
          <span>{activeSource.matchPercent}% match</span>
        </div>
        <blockquote className="specimen-blockquote">{activeSource.quote}</blockquote>
      </div>
    </aside>
  )
}
