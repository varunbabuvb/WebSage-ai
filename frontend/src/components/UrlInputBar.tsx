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
    <div className={`url-bar-shell ${compact ? 'is-compact' : ''}`}>
      <form className="url-form" onSubmit={handleFormSubmit} noValidate>
        <div className="url-input-wrap">
          <input
            type="url"
            className="url-input"
            placeholder="https://example.com/article"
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
            className="btn-primary"
            disabled={isLoading || !url.trim()}
          >
            {isLoading ? 'Reading page...' : hasActiveSession ? 'Load page' : 'Analyze page'}
          </button>
          {hasActiveSession && (
            <button
              type="button"
              className="btn-secondary"
              onClick={onResetSession}
              disabled={isLoading}
              title="Close active webpage"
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
