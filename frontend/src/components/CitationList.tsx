import { useState } from 'react'
import type { AnswerStatus, Citation } from '../types/api'

interface CitationListProps {
  status?: AnswerStatus
  citations?: Citation[]
  activeCitation?: Citation | null
  onInspectCitation?: (citation: Citation) => void
}

const STATUS_META: Record<AnswerStatus, { label: string; className: string }> = {
  answered: { label: 'Grounded Answer', className: 'status-answered' },
  insufficient_evidence: { label: 'Insufficient Evidence', className: 'status-insufficient' },
  out_of_scope: { label: 'Out of Scope', className: 'status-out-of-scope' },
}

export function CitationList({
  status,
  citations = [],
  activeCitation,
  onInspectCitation,
}: CitationListProps) {
  const [expandedIndices, setExpandedIndices] = useState<Record<number, boolean>>({})

  if (!status && citations.length === 0) {
    return null
  }

  const handleClickCitation = (citation: Citation, idx: number) => {
    setExpandedIndices((prev) => ({ ...prev, [idx]: !prev[idx] }))
    onInspectCitation?.(citation)
  }

  const statusMeta = status ? STATUS_META[status] : null

  return (
    <div className="citations-block">
      <div className="citations-header">
        {statusMeta && (
          <span className={`status-pill ${statusMeta.className}`}>
            {statusMeta.label}
          </span>
        )}
        {citations.length > 0 && (
          <span className="citations-prefix">Sources:</span>
        )}
        {citations.map((citation, idx) => {
          const isOpen = Boolean(expandedIndices[idx])
          const isInspected =
            activeCitation?.chunk_index === citation.chunk_index &&
            activeCitation?.excerpt === citation.excerpt
          return (
            <button
              key={`${citation.chunk_index}-${idx}`}
              type="button"
              className={`citation-pill ${isOpen ? 'is-open' : ''} ${
                isInspected ? 'is-inspected' : ''
              }`}
              onClick={() => handleClickCitation(citation, idx)}
              aria-expanded={isOpen}
            >
              <span>
                Source {idx + 1} · Chunk #{citation.chunk_index}
              </span>
              <span className="chevron" aria-hidden="true">
                {isOpen ? '▴' : '▾'}
              </span>
            </button>
          )
        })}
      </div>

      {citations.some((_, idx) => expandedIndices[idx]) && (
        <div className="citation-excerpts">
          {citations.map((citation, idx) => {
            if (!expandedIndices[idx]) {
              return null
            }
            return (
              <div key={`excerpt-${citation.chunk_index}-${idx}`} className="citation-card">
                <div className="citation-card-head">
                  <span className="citation-chunk-id">
                    Source {idx + 1} · Chunk #{citation.chunk_index}
                  </span>
                  {typeof citation.score === 'number' && (
                    <span className="citation-score">
                      Relevance {citation.score.toFixed(2)}
                    </span>
                  )}
                </div>
                <blockquote className="citation-quote">“{citation.excerpt}”</blockquote>
                {citation.source_url && (
                  <a
                    className="citation-source"
                    href={citation.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    Open source webpage ↗
                  </a>
                )}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
