import neonCityFgUrl from './assets/neon-city-foreground.webp';
import neonCityUrl from './assets/neon-city-hero.webp';
import { CityAtmosphere } from './components/CityAtmosphere';
import { FlyingTraffic3D } from './components/FlyingTraffic3D';
import { ForegroundSpire } from './components/ForegroundSpire';
import { GlitchText } from './components/GlitchText';

export function App() {
  return (
    <main className="cinema-screen">
      {/* Layer 1: Full futuristic neon megacity backdrop */}
      <div
        className="cinema-city-bg"
        style={{ backgroundImage: `url(${neonCityUrl})` }}
        aria-hidden="true"
      />

      {/* Layer 2: Living city atmosphere + far-side orbiting flying vehicles */}
      <CityAtmosphere />
      <div className="cinema-readability" aria-hidden="true" />

      {/* Layer 3: Integrated editorial typography (all 7 letters VERITAS clearly visible) */}
      <div className="cinema-identity">
        <GlitchText
          as="h1"
          text="VERITAS"
          variant="wordmark"
          className="cinema-wordmark"
          repeatWhileHovered
        />
        <GlitchText
          as="p"
          text="SEE BEYOND THE FRAME."
          variant="tagline"
          className="cinema-tagline"
        />
      </div>

      {/* Layer 4: Far-edge towers + new foreground spire overlapping lower stem of 'I' */}
      <div
        className="cinema-city-fg"
        style={{ backgroundImage: `url(${neonCityFgUrl})` }}
        aria-hidden="true"
      />
      <ForegroundSpire />

      {/* Layer 5: Near-side flying vehicles + front haze + vignette + 35mm grain */}
      <FlyingTraffic3D />
      <div className="cinema-front-haze" aria-hidden="true" />
      <div className="cinema-vignette" aria-hidden="true" />

      <svg className="cinema-grain" aria-hidden="true">
        <filter id="veritas-film-grain">
          <feTurbulence
            type="fractalNoise"
            baseFrequency="0.78"
            numOctaves="3"
            stitchTiles="stitch"
          />
          <feColorMatrix type="saturate" values="0" />
        </filter>
        <rect width="100%" height="100%" filter="url(#veritas-film-grain)" />
      </svg>

      {/* Layer 6: Lower-middle scroll instruction */}
      <div className="cinema-scroll-wrap">
        <GlitchText
          as="p"
          text="SCROLL TO INSPECT"
          variant="scroll"
          className="cinema-scroll"
        />
      </div>
    </main>
  );
}

export default App;
