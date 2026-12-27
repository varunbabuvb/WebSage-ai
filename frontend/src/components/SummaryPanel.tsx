import { useState } from 'react'
import type { Citation, IngestResponse } from '../types/api'

interface SummaryPanelProps {
  session: IngestResponse
  inspectedCitation: Citation | null
  onForceBrowserRender?: () => void
  isLoading?: boolean
}

export function SummaryPanel({
  session,
  inspectedCitation,
  onForceBrowserRender,
  isLoading = false,
}: SummaryPanelProps) {
  const [mobileExpanded, setMobileExpanded] = useState(false)

  const fetchLabel =
    session.fetch_method === 'playwright' ? 'Browser rendered' : 'Direct fetch'
  const passageLabel =
    session.chunk_count === 1 ? '1 passage' : `${session.chunk_count} passages`

  return (
    <aside
      className={`summary-panel ${mobileExpanded ? 'is-mobile-open' : ''}`}
      aria-label="Page summary and source excerpt"
    >
      <div className="summary-mobile-bar">
        <button
          type="button"
          className="summary-mobile-toggle"
          onClick={() => setMobileExpanded((prev) => !prev)}
          aria-expanded={mobileExpanded}
          aria-controls="summary-panel-body"
        >
          <span>Page summary and takeaways ({session.key_points.length})</span>
          <span className="toggle-state">{mobileExpanded ? 'Hide' : 'Show'}</span>
        </button>
      </div>

      <div id="summary-panel-body" className="summary-body">
        <div className="dossier-header">
          <div className="dossier-meta-row">
            <p className="dossier-meta">
              {fetchLabel}, {passageLabel}
            </p>
            {session.fetch_method === 'httpx' && onForceBrowserRender && (
              <button
                type="button"
                className="dossier-rerender-btn"
                onClick={onForceBrowserRender}
                disabled={isLoading}
                title="Re-fetch this page in a headless browser if dynamic content looks incomplete"
              >
                Re-read in browser
              </button>
            )}
          </div>
          <h2 className="dossier-title">{session.title}</h2>
          <a
            className="dossier-url"
            href={session.url}
            target="_blank"
            rel="noopener noreferrer"
            title={session.url}
          >
            {session.url}
          </a>
        </div>

        <div className="dossier-section">
          <h3 className="dossier-heading">Page summary</h3>
          <p className="dossier-summary">{session.summary}</p>
        </div>

        <div className="dossier-section">
          <h3 className="dossier-heading">Key takeaways</h3>
          {session.key_points.length > 0 ? (
            <ul className="takeaways-list">
              {session.key_points.map((point, index) => (
                <li key={index}>{point}</li>
              ))}
            </ul>
          ) : (
            <p className="dossier-muted">No key points were extracted from this page.</p>
          )}
        </div>

        <div className="excerpt-pinboard" aria-live="polite">
          <div className="excerpt-pinboard-head">
            <span className="excerpt-pinboard-title">
              {inspectedCitation
                ? `Selected passage (chunk ${inspectedCitation.chunk_index})`
                : 'Selected passage'}
            </span>
            {typeof inspectedCitation?.score === 'number' && (
              <span className="excerpt-match">
                {Math.round(Math.min(1, Math.max(0, inspectedCitation.score)) * 100)}% match
              </span>
            )}
          </div>
          {inspectedCitation ? (
            <blockquote className="excerpt-quote">“{inspectedCitation.excerpt}”</blockquote>
          ) : (
            <p className="excerpt-placeholder">
              Choose any passage button below an answer to inspect its exact webpage wording here.
            </p>
          )}
        </div>
      </div>
    </aside>
  )
}
