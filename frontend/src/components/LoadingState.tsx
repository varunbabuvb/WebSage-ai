interface LoadingStateProps {
  targetUrl: string
  onCancel: () => void
}

export function LoadingState({ targetUrl, onCancel }: LoadingStateProps) {
  return (
    <section className="loading-desk" aria-live="polite" aria-busy="true">
      <div className="loading-meter" aria-hidden="true">
        <div className="loading-meter-bar" />
      </div>
      <h2 className="loading-title">Reading webpage</h2>
      <p className="loading-description">
        Fetching the page, rendering dynamic sections if required, and indexing passages for cited
        Q&amp;A.
      </p>
      {targetUrl && (
        <p className="loading-url" title={targetUrl}>
          {targetUrl}
        </p>
      )}
      <button type="button" className="btn-secondary" onClick={onCancel}>
        Cancel
      </button>
    </section>
  )
}
