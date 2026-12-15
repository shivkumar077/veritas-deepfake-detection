/**
 * Foreground brutalist cyber-spire rising from the lower canyon to overlap
 * ONLY the lower stem of the letter "I" in VERITAS — creating a genuine
 * Apple Lock Screen-style foreground/background depth overlap while keeping
 * every letter (including V and S) 100% readable.
 */
export function ForegroundSpire() {
  return (
    <div className="foreground-spire-wrap" aria-hidden="true">
      <svg
        className="foreground-spire-svg"
        viewBox="0 0 120 420"
        preserveAspectRatio="xMidYMax meet"
      >
        <defs>
          <linearGradient id="spireBody" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#080a0d" />
            <stop offset="52%" stopColor="#12161c" />
            <stop offset="68%" stopColor="#191f28" />
            <stop offset="100%" stopColor="#07090b" />
          </linearGradient>
          <linearGradient id="spireRimCyan" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="#75e5f2" stopOpacity="0.85" />
            <stop offset="65%" stopColor="#329ec2" stopOpacity="0.45" />
            <stop offset="100%" stopColor="#0a1218" stopOpacity="0" />
          </linearGradient>
          <linearGradient id="spireRimRed" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="#e62429" stopOpacity="0.9" />
            <stop offset="70%" stopColor="#94181c" stopOpacity="0.4" />
            <stop offset="100%" stopColor="#0a0708" stopOpacity="0" />
          </linearGradient>
        </defs>

        {/* Antenna / rooftop beacon */}
        <line x1="60" y1="6" x2="60" y2="38" stroke="#222832" strokeWidth="2" />
        <circle cx="60" cy="6" r="2.2" fill="#e62429" className="spire-beacon" />

        {/* Upper narrow spire crown */}
        <polygon points="48,38 72,38 76,120 44,120" fill="url(#spireBody)" />

        {/* Mid stepped brutalist shoulders */}
        <polygon points="38,120 82,120 88,240 32,240" fill="url(#spireBody)" />

        {/* Lower base receding into canyon mist */}
        <polygon points="24,240 96,240 104,420 16,420" fill="url(#spireBody)" />

        {/* Architectural edge light strips matching the city */}
        <rect x="44" y="42" width="1.6" height="90" fill="url(#spireRimCyan)" />
        <rect x="81" y="126" width="1.8" height="125" fill="url(#spireRimRed)" />

        {/* Subtle illuminated window slits */}
        <g fill="#e6dfd3" opacity="0.42">
          <rect x="52" y="54" width="6" height="1.5" />
          <rect x="62" y="68" width="5" height="1.5" />
          <rect x="50" y="88" width="7" height="1.5" />
          <rect x="46" y="138" width="8" height="1.8" />
          <rect x="62" y="154" width="9" height="1.8" />
          <rect x="44" y="176" width="6" height="1.8" />
          <rect x="64" y="198" width="8" height="1.8" />
          <rect x="42" y="262" width="10" height="2" />
          <rect x="66" y="284" width="9" height="2" />
        </g>
        <g fill="#75e5f2" opacity="0.35">
          <rect x="63" y="138" width="5" height="1.8" />
          <rect x="48" y="216" width="7" height="1.8" />
        </g>
      </svg>
    </div>
  );
}
