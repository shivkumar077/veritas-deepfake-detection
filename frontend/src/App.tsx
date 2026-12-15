import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { useEffect, useRef, useState } from 'react';
import neonCityFgUrl from './assets/neon-city-foreground.webp';
import neonCityUrl from './assets/neon-city-hero.webp';
import { AnalysisWorkspace } from './components/AnalysisWorkspace';
import { CityAtmosphere } from './components/CityAtmosphere';
import { FlyingTraffic3D } from './components/FlyingTraffic3D';
import { ForegroundSpire } from './components/ForegroundSpire';
import { GlitchText } from './components/GlitchText';
import type { HealthResponse } from './types/analysis';

gsap.registerPlugin(ScrollTrigger);

export function App() {
  const rootRef = useRef<HTMLDivElement>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: HealthResponse | null) => {
        if (active && data) setHealth(data);
      })
      .catch(() => {
        if (active) setHealth(null);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced || !rootRef.current) return;

    const ctx = gsap.context(() => {
      // 1. Scrubbed VERITAS exit on scroll down -> smooth return on scroll up
      gsap.to('.cinema-identity', {
        scale: 0.72,
        opacity: 0,
        y: -90,
        ease: 'none',
        scrollTrigger: {
          trigger: '.cinema-screen',
          start: 'top top',
          end: '75% top',
          scrub: true,
        },
      });

      gsap.to('.cinema-scroll-wrap', {
        opacity: 0,
        y: 18,
        ease: 'none',
        scrollTrigger: {
          trigger: '.cinema-screen',
          start: 'top top',
          end: '28% top',
          scrub: true,
        },
      });

      gsap.to('.foreground-spire-wrap', {
        y: -55,
        ease: 'none',
        scrollTrigger: {
          trigger: '.cinema-screen',
          start: 'top top',
          end: 'bottom top',
          scrub: true,
        },
      });

      // 2. Forensic laser scanline seam sweep
      gsap.fromTo(
        '.lab-seam-beam',
        { scaleX: 0, opacity: 0.2 },
        {
          scaleX: 1,
          opacity: 1,
          ease: 'power2.out',
          scrollTrigger: {
            trigger: '#workspace',
            start: 'top 92%',
            end: 'top 55%',
            scrub: true,
          },
        }
      );

      // 3. 3D perspective camera-tilt settle into the Forensics Workspace
      gsap.fromTo(
        '.workspace-stage',
        {
          opacity: 0,
          y: 64,
          scale: 0.96,
          rotateX: 7,
          transformPerspective: 1200,
        },
        {
          opacity: 1,
          y: 0,
          scale: 1,
          rotateX: 0,
          duration: 0.95,
          ease: 'power3.out',
          scrollTrigger: {
            trigger: '#workspace',
            start: 'top 80%',
            end: 'top 35%',
            scrub: 0.6,
          },
        }
      );
    }, rootRef);

    return () => ctx.revert();
  }, []);

  const scrollToWorkspace = () => {
    document.getElementById('workspace')?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <div ref={rootRef} className="veritas-root">
      <main className="cinema-screen">
        {/* Layer 1: Full futuristic neon megacity backdrop */}
        <div
          className="cinema-city-bg"
          style={{ backgroundImage: `url(${neonCityUrl})` }}
          aria-hidden="true"
        />

        {/* Layer 2: Living city atmosphere + 4 background trails */}
        <CityAtmosphere />
        <FlyingTraffic3D />
        <div className="cinema-readability" aria-hidden="true" />

        {/* Layer 3: Integrated editorial typography */}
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

        {/* Layer 4: Far-edge towers + foreground spire on 'I' */}
        <div
          className="cinema-city-fg"
          style={{ backgroundImage: `url(${neonCityFgUrl})` }}
          aria-hidden="true"
        />
        <ForegroundSpire />

        {/* Layer 5: Front haze + vignette + 35mm grain */}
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

        {/* Layer 6: Lower scroll cue (clickable to jump smoothly to workspace) */}
        <div
          className="cinema-scroll-wrap"
          onClick={scrollToWorkspace}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') scrollToWorkspace();
          }}
        >
          <GlitchText
            as="p"
            text="SCROLL TO INSPECT"
            variant="scroll"
            className="cinema-scroll"
          />
        </div>
      </main>

      {/* Forensic scanline transition seam */}
      <div className="lab-seam" aria-hidden="true">
        <div className="lab-seam-beam" />
      </div>

      {/* Forensics Video Upload & Analysis Workspace */}
      <AnalysisWorkspace health={health} />
    </div>
  );
}

export default App;
