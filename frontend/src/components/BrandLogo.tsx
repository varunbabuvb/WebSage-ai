interface BrandLogoProps {
  compact?: boolean
}

export function BrandLogo({ compact = false }: BrandLogoProps) {
  const iconSize = compact ? 28 : 32

  return (
    <div className="brand-lockup">
      <svg
        xmlns="http://www.w3.org/2000/svg"
        width={iconSize}
        height={iconSize}
        viewBox="0 0 64 64"
        aria-hidden="true"
        className="brand-svg"
      >
        <path
          d="M14 10 H40 L50 20 V54 H14 Z"
          fill="#FFFFFF"
          stroke="#12161C"
          strokeWidth="3.5"
          strokeLinejoin="round"
        />
        <path
          d="M40 10 V20 H50"
          fill="#EAECEF"
          stroke="#12161C"
          strokeWidth="3.5"
          strokeLinejoin="round"
        />
        <line
          x1="22"
          y1="30"
          x2="42"
          y2="30"
          stroke="#1C40D6"
          strokeWidth="4"
          strokeLinecap="round"
        />
        <line
          x1="22"
          y1="38"
          x2="42"
          y2="38"
          stroke="#434B56"
          strokeWidth="3"
          strokeLinecap="round"
        />
        <line
          x1="22"
          y1="45"
          x2="34"
          y2="45"
          stroke="#66707D"
          strokeWidth="3"
          strokeLinecap="round"
        />
      </svg>

      <div className="brand-wordmark">
        <span className="brand-name">WebSage AI</span>
        {!compact && (
          <span className="brand-tagline">Cited webpage reading</span>
        )}
      </div>
    </div>
  )
}
