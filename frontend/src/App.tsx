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
        <h1 className="cinema-wordmark">VERITAS</h1>
        <p className="cinema-tagline">SEE BEYOND THE FRAME.</p>
      </div>

      <p className="cinema-scroll">SCROLL TO INSPECT</p>
    </main>
  );
}

export default App;
