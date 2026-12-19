interface BrandLogoProps {
  compact?: boolean
}

export function BrandLogo({ compact = false }: BrandLogoProps) {
  const iconSize = compact ? 32 : 38

  return (
    <div className="brand-lockup">
      <svg
        xmlns="http://www.w3.org/2000/svg"
        width={iconSize}
        height={iconSize}
        viewBox="0 0 128 128"
        aria-hidden="true"
        className="brand-svg"
      >
        <defs>
          <linearGradient id="meridianGold" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#F5D78E" />
            <stop offset="0.55" stopColor="#E2B659" />
            <stop offset="1" stopColor="#B9872C" />
          </linearGradient>
        </defs>
        <path
          d="M38 22 H74 L94 42 V104 H38 Z"
          fill="#0F141D"
          stroke="#F5F2EB"
          strokeWidth="4.5"
          strokeLinejoin="round"
        />
        <path
          d="M74 22 V42 H94"
          fill="none"
          stroke="#F5F2EB"
          strokeWidth="4"
          strokeLinejoin="round"
        />
        <line
          x1="50"
          y1="58"
          x2="82"
          y2="58"
          stroke="#E2B659"
          strokeWidth="4"
          strokeLinecap="round"
        />
        <line
          x1="50"
          y1="72"
          x2="76"
          y2="72"
          stroke="rgba(245, 242, 235, 0.68)"
          strokeWidth="4"
          strokeLinecap="round"
        />
        <line
          x1="50"
          y1="86"
          x2="68"
          y2="86"
          stroke="rgba(245, 242, 235, 0.4)"
          strokeWidth="4"
          strokeLinecap="round"
        />
        <ellipse
          cx="64"
          cy="64"
          rx="54"
          ry="22"
          transform="rotate(-24 64 64)"
          fill="none"
          stroke="url(#meridianGold)"
          strokeWidth="3.8"
        />
        <circle cx="106" cy="40" r="5.5" fill="#F5D78E" />
      </svg>

      <div className="brand-wordmark">
        <div className="brand-title-row">
          <span className="brand-name">WebSage</span>
          <span className="brand-ai">AI</span>
        </div>
        {!compact && (
          <div className="brand-subtitle">Cited Webpage Analysis</div>
        )}
      </div>
    </div>
  )
}
