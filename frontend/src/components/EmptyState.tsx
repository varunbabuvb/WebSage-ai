import { ProductPreviewCard } from './ProductPreviewCard'
import { UrlInputBar } from './UrlInputBar'

interface DemoSample {
  label: string
  tag: string
  url: string
}

const DEMO_SAMPLES: DemoSample[] = [
  {
    label: 'Quotes JS Demo ↗',
    tag: 'Dynamic JavaScript Page',
    url: 'https://quotes.toscrape.com/js/',
  },
  {
    label: 'Books to Scrape ↗',
    tag: 'Product Page',
    url: 'https://books.toscrape.com/catalogue/the-coming-woman-a-novel-based-on-the-life-of-the-infamous-feminist-victoria-woodhull_993/index.html',
  },
  {
    label: 'Wikipedia Article ↗',
    tag: 'Long Multi-Section Article',
    url: 'https://en.wikipedia.org/wiki/Narendra_Modi',
  },
]

interface EmptyStateProps {
  url: string
  onUrlChange: (value: string) => void
  onSubmitUrl: (url: string) => void
  onResetSession: () => void
  validationError: string | null
  isLoading: boolean
}

export function EmptyState({
  url,
  onUrlChange,
  onSubmitUrl,
  onResetSession,
  validationError,
  isLoading,
}: EmptyStateProps) {
  return (
    <section className="landing-wrap" aria-label="Analyze a public webpage">
      <div className="hero-centered">
        <div className="hero-glow" aria-hidden="true" />

        <div className="kicker-pill">
          <span className="kicker-dot" aria-hidden="true" />
          AI Webpage Research · Grounded in Sources
        </div>

        <h1 className="hero-headline">
          Read any webpage,
          <br />
          ask with <span className="hero-serif">evidence.</span>
        </h1>

        <p className="hero-description">
          Paste any public URL to extract a concise summary, scan key takeaways, and ask follow-up
          questions answered directly from verifiable page excerpts.
        </p>

        <div className="hero-url-slot">
          <UrlInputBar
            url={url}
            onUrlChange={onUrlChange}
            onSubmit={onSubmitUrl}
            onResetSession={onResetSession}
            isLoading={isLoading}
            hasActiveSession={false}
            validationError={validationError}
          />
        </div>

        <div className="sample-strip">
          <span className="sample-label">Try a sample page:</span>
          {DEMO_SAMPLES.map((sample) => (
            <button
              key={sample.url}
              type="button"
              className="sample-chip"
              onClick={() => onSubmitUrl(sample.url)}
              disabled={isLoading}
              title={sample.tag}
            >
              {sample.label}
            </button>
          ))}
        </div>
      </div>

      <ProductPreviewCard
        onTryDemo={() => onSubmitUrl(DEMO_SAMPLES[0].url)}
        isLoading={isLoading}
      />
    </section>
  )
}
