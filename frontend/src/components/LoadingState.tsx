interface LoadingStateProps {
  targetUrl: string
  onCancel: () => void
}

export function LoadingState({ targetUrl, onCancel }: LoadingStateProps) {
  return (
    <section className="loading-card" aria-live="polite" aria-busy="true">
      <div className="loading-orb" aria-hidden="true">
        <div className="loading-spinner" />
      </div>
      <h2>Analyzing webpage</h2>
      <p className="loading-description">
        Fetching page content, rendering dynamic sections if needed, and preparing a grounded
        summary with key takeaways.
      </p>
      {targetUrl && (
        <div className="loading-url-pill" title={targetUrl}>
          {targetUrl}
        </div>
      )}
      <button type="button" className="btn-outline" onClick={onCancel}>
        Cancel
      </button>
    </section>
  )
}
