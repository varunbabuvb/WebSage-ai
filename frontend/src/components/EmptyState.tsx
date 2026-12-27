import { ProductPreviewCard } from './ProductPreviewCard'
import { UrlInputBar } from './UrlInputBar'

interface DemoSample {
  phrase: string
  url: string
}

const DEMO_SAMPLES: DemoSample[] = [
  {
    phrase: 'a dynamic JavaScript quote list',
    url: 'https://quotes.toscrape.com/js/',
  },
  {
    phrase: 'a book catalog page',
    url: 'https://books.toscrape.com/catalogue/the-coming-woman-a-novel-based-on-the-life-of-the-infamous-feminist-victoria-woodhull_993/index.html',
  },
  {
    phrase: 'a long Wikipedia biography',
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
    <section className="landing-split" aria-label="Analyze a public webpage">
      <div className="landing-primary">
        <h1 className="landing-headline">
          Read any webpage and verify every answer against its text.
        </h1>

        <p className="landing-lead">
          Paste a public link to summarize key points, ask follow-up questions, and inspect exact
          verbatim passages behind every reply. When a page lacks evidence, WebSage tells you what
          is missing instead of guessing.
        </p>

        <div className="landing-input-block">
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

        <p className="landing-samples">
          <span>Try one now: </span>
          {DEMO_SAMPLES.map((sample, index) => (
            <span key={sample.url}>
              <button
                type="button"
                className="sample-text-btn"
                onClick={() => onSubmitUrl(sample.url)}
                disabled={isLoading}
              >
                {sample.phrase}
              </button>
              {index < DEMO_SAMPLES.length - 1 ? ', ' : '.'}
            </span>
          ))}
        </p>
      </div>

      <ProductPreviewCard
        onTryDemo={() => onSubmitUrl(DEMO_SAMPLES[0].url)}
        isLoading={isLoading}
      />
    </section>
  )
}
