import { GlitchText } from './components/GlitchText';

export function App() {
  return (
    <main className="cinema-screen">
      <div className="cinema-light" aria-hidden="true" />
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
