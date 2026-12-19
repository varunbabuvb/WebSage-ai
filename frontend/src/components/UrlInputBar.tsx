import type { FormEvent } from 'react'

interface UrlInputBarProps {
  url: string
  onUrlChange: (value: string) => void
  onSubmit: (url: string) => void
  onResetSession: () => void
  isLoading: boolean
  hasActiveSession: boolean
  validationError: string | null
  compact?: boolean
}

export function UrlInputBar({
  url,
  onUrlChange,
  onSubmit,
  onResetSession,
  isLoading,
  hasActiveSession,
  validationError,
  compact = false,
}: UrlInputBarProps) {
  const handleFormSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    onSubmit(url.trim())
  }

  return (
    <div className={`url-bar-card ${compact ? 'is-compact' : ''}`}>
      <form className="url-form" onSubmit={handleFormSubmit} noValidate>
        <div className="url-input-wrap">
          <span className="url-prefix" aria-hidden="true">
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" />
              <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" />
            </svg>
          </span>
          <input
            type="url"
            className="url-input"
            placeholder="Paste any public webpage URL (https://...)"
            value={url}
            onChange={(e) => onUrlChange(e.target.value)}
            disabled={isLoading}
            aria-label="Public webpage URL"
            aria-invalid={Boolean(validationError)}
          />
        </div>
        <div className="url-actions">
          <button
            type="submit"
            className="btn-gold"
            disabled={isLoading || !url.trim()}
          >
            {isLoading ? 'Analyzing...' : hasActiveSession ? 'Load Page' : 'Analyze Page'}
          </button>
          {hasActiveSession && (
            <button
              type="button"
              className="btn-outline"
              onClick={onResetSession}
              disabled={isLoading}
              title="Close current webpage session"
            >
              Clear
            </button>
          )}
        </div>
      </form>
      {validationError && (
        <p className="inline-error" role="alert">
          {validationError}
        </p>
      )}
    </div>
  )
}
