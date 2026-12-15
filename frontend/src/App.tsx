import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { useEffect, useRef } from 'react';
import neonCityFgUrl from './assets/neon-city-foreground.webp';
import neonCityUrl from './assets/neon-city-hero.webp';
import { AboutMe } from './components/AboutMe';
import { AnalysisWorkspace } from './components/AnalysisWorkspace';
import { CityAtmosphere } from './components/CityAtmosphere';
import { FlyingTraffic3D } from './components/FlyingTraffic3D';
import { ForegroundSpire } from './components/ForegroundSpire';
import { GlitchText } from './components/GlitchText';
import { HowItWorks } from './components/HowItWorks';

gsap.registerPlugin(ScrollTrigger);

export function App() {
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced || !rootRef.current) return;

    const ctx = gsap.context(() => {
      // 1. VERITAS & tagline disappear smoothly as you scroll down (and return on scroll up)
      gsap.to('.cinema-identity', {
        scale: 0.78,
        opacity: 0,
        y: -110,
        ease: 'none',
        scrollTrigger: {
          trigger: '.cinema-screen',
          start: 'top top',
          end: '68% top',
          scrub: true,
        },
      });

      gsap.to('.cinema-scroll-wrap', {
        opacity: 0,
        y: 22,
        ease: 'none',
        scrollTrigger: {
          trigger: '.cinema-screen',
          start: 'top top',
          end: '28% top',
          scrub: true,
        },
      });

      // 2. Gently blur and soften the living city backdrop as the upload workspace enters
      gsap.to('.cinema-backdrop-blur', {
        opacity: 1,
        ease: 'none',
        scrollTrigger: {
          trigger: '.cinema-screen',
          start: '20% top',
          end: 'bottom top',
          scrub: true,
        },
      });

      gsap.to('.foreground-spire-wrap', {
        opacity: 0.25,
        y: -36,
        ease: 'none',
        scrollTrigger: {
          trigger: '.cinema-screen',
          start: '15% top',
          end: '90% top',
          scrub: true,
        },
      });

      // 3. Smooth 3D glass workspace entrance
      gsap.fromTo(
        '.workspace-stage',
        {
          opacity: 0,
          y: 52,
          scale: 0.97,
        },
        {
          opacity: 1,
          y: 0,
          scale: 1,
          ease: 'power2.out',
          scrollTrigger: {
            trigger: '#workspace',
            start: 'top 84%',
            end: 'top 38%',
            scrub: 0.5,
          },
        }
      );

      // 4. Smooth How It Works entrance
      gsap.fromTo(
        '.how-stage',
        {
          opacity: 0,
          y: 48,
          scale: 0.97,
        },
        {
          opacity: 1,
          y: 0,
          scale: 1,
          ease: 'power2.out',
          scrollTrigger: {
            trigger: '#how-it-works',
            start: 'top 84%',
            end: 'top 42%',
            scrub: 0.5,
          },
        }
      );

      // 5. Smooth About Me entrance
      gsap.fromTo(
        '.about-stage',
        {
          opacity: 0,
          y: 48,
          scale: 0.97,
        },
        {
          opacity: 1,
          y: 0,
          scale: 1,
          ease: 'power2.out',
          scrollTrigger: {
            trigger: '#about-me',
            start: 'top 84%',
            end: 'top 42%',
            scrub: 0.5,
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
      {/* Persistent Living City Backdrop (stays alive across the entire page) */}
      <div className="cinema-backdrop" aria-hidden="true">
        <div
          className="cinema-city-bg"
          style={{ backgroundImage: `url(${neonCityUrl})` }}
        />
        <CityAtmosphere />
        <FlyingTraffic3D />
        <div className="cinema-readability" />
        <div
          className="cinema-city-fg"
          style={{ backgroundImage: `url(${neonCityFgUrl})` }}
        />
        <ForegroundSpire />
        <div className="cinema-front-haze" />
        <div className="cinema-vignette" />
        <svg className="cinema-grain">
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

        {/* Scroll-driven soft blur + dimming veil over the city */}
        <div className="cinema-backdrop-blur" />
      </div>

      {/* Screen 1: Hero Typography Overlay */}
      <main className="cinema-screen">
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

      {/* Screen 2: Minimalist Apple-Glass Video Upload Workspace */}
      <AnalysisWorkspace />

      {/* Screen 3: How It Works */}
      <HowItWorks />

      {/* Screen 4: About Me */}
      <AboutMe />
    </div>
  );
}

export default App;
