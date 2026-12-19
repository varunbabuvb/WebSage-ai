import { useState } from 'react'
import type { Citation, IngestResponse } from '../types/api'

interface SummaryPanelProps {
  session: IngestResponse
  inspectedCitation: Citation | null
}

export function SummaryPanel({ session, inspectedCitation }: SummaryPanelProps) {
  const [mobileExpanded, setMobileExpanded] = useState(false)

  const fetchLabel =
    session.fetch_method === 'playwright' ? 'Dynamic JS Render' : 'Standard Fetch'

  return (
    <aside
      className={`summary-panel ${mobileExpanded ? 'is-mobile-open' : ''}`}
      aria-label="Page summary and source preview"
    >
      <div className="summary-mobile-bar">
        <button
          type="button"
          className="summary-mobile-toggle"
          onClick={() => setMobileExpanded((prev) => !prev)}
          aria-expanded={mobileExpanded}
          aria-controls="summary-panel-body"
        >
          <span>Page Summary &amp; Takeaways ({session.key_points.length})</span>
          <span className="toggle-chevron" aria-hidden="true">
            {mobileExpanded ? 'Hide ▴' : 'Show ▾'}
          </span>
        </button>
      </div>

      <div id="summary-panel-body" className="summary-body">
        <div className="panel-header">
          <div className="meta-badges">
            <span className="badge badge-neutral">{fetchLabel}</span>
            <span className="badge badge-neutral">
              {session.chunk_count} {session.chunk_count === 1 ? 'chunk' : 'chunks'}
            </span>
          </div>

          <h2 className="page-title">{session.title}</h2>
          <a
            className="source-link"
            href={session.url}
            target="_blank"
            rel="noopener noreferrer"
            title={session.url}
          >
            {session.url} ↗
          </a>
        </div>

        <div className="summary-section">
          <h3 className="section-label">Page Summary</h3>
          <p className="summary-text">{session.summary}</p>
        </div>

        <div className="summary-section">
          <h3 className="section-label">Key Takeaways</h3>
          {session.key_points.length > 0 ? (
            <ul className="key-points-list">
              {session.key_points.map((point, index) => (
                <li key={index}>
                  <span className="point-num">{index + 1}</span>
                  <span>{point}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted-note">No key points extracted.</p>
          )}
        </div>

        <div className="inspector-box" aria-live="polite">
          <div className="inspector-head">
            <span className="inspector-label">
              {inspectedCitation
                ? `Source Preview · Chunk #${inspectedCitation.chunk_index}`
                : 'Source Preview'}
            </span>
            {typeof inspectedCitation?.score === 'number' && (
              <span className="inspector-score">
                Match {Math.round(Math.min(1, Math.max(0, inspectedCitation.score)) * 100)}%
              </span>
            )}
          </div>
          {inspectedCitation ? (
            <blockquote className="inspector-quote">
              “{inspectedCitation.excerpt}”
            </blockquote>
          ) : (
            <p className="inspector-placeholder">
              Select any source badge in the conversation to inspect its exact webpage excerpt.
            </p>
          )}
        </div>
      </div>
    </aside>
  )
}
