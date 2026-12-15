import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { ArrowDown, ArrowRight, ScanFace } from 'lucide-react';
import { useEffect, useRef } from 'react';

gsap.registerPlugin(ScrollTrigger);

const FILM_FRAMES = [
  { id: '01', time: '00:00.20', tag: 'PROBE CONTAINER' },
  { id: '02', time: '00:01.00', tag: 'ORIENTATION LOCK' },
  { id: '03', time: '00:02.40', tag: 'H.264 NORMALIZED' },
  { id: '04', time: '00:03.80', tag: '224×224 RGB' },
  { id: '05', time: '00:05.10', tag: 'MOBILENETV2' },
  { id: '06', time: '00:06.50', tag: 'MEAN / STD AGG' },
  { id: '07', time: '00:07.90', tag: 'MAMDANI FUZZY' },
  { id: '08', time: '00:09.20', tag: 'RISK REPORT' },
];

export function CinematicHero() {
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (prefersReduced || !rootRef.current) {
      return;
    }

    const ctx = gsap.context(() => {
      // Initial entrance
      gsap.from('.hero-wordmark', {
        y: 28,
        opacity: 0,
        duration: 0.9,
        ease: 'power3.out',
      });
      gsap.from('.hero-tagline, .hero-editorial-reveal', {
        y: 18,
        opacity: 0,
        duration: 0.75,
        stagger: 0.12,
        delay: 0.15,
        ease: 'power2.out',
      });

      // Scroll-linked hero scale & fade
      gsap.to('.hero-wordmark', {
        scale: 0.78,
        opacity: 0.25,
        y: -36,
        scrollTrigger: {
          trigger: '.hero-stage',
          start: 'top top',
          end: 'bottom top',
          scrub: true,
        },
      });

      // Horizontal film-strip scroll travel
      gsap.to('.filmstrip-track', {
        xPercent: -24,
        ease: 'none',
        scrollTrigger: {
          trigger: '.filmstrip-band',
          start: 'top bottom',
          end: 'bottom top',
          scrub: true,
        },
      });

      // Continuous subtle scanning beam in forensics visual
      gsap.to('.scan-beam', {
        top: '82%',
        duration: 2.2,
        repeat: -1,
        yoyo: true,
        ease: 'sine.inOut',
      });

      // Face-tracking bracket pulse on scroll entry
      gsap.from('.scanner-box', {
        y: 24,
        opacity: 0,
        duration: 0.8,
        ease: 'power2.out',
        scrollTrigger: {
          trigger: '.scanner-section',
          start: 'top 80%',
          once: true,
        },
      });
    }, rootRef);

    return () => ctx.revert();
  }, []);

  return (
    <div ref={rootRef} id="overview" className="hero-wrapper">
      <section className="hero-stage container">
        <div className="hero-grid-bg" aria-hidden="true" />

        <div className="hero-top-meta">
          <span>VERITAS // VIDEO FORENSICS PROTOTYPE</span>
          <span>MOBILENETV2 + MAMDANI FUZZY ENGINE</span>
        </div>

        <div className="hero-center">
          <h1 className="hero-wordmark">VERITAS</h1>
          <p className="hero-tagline">SEE BEYOND THE FRAME.</p>
          <p className="hero-editorial-reveal">
            An academic deepfake video assessment laboratory combining FFmpeg stream
            normalization, bounded frame sampling, MobileNetV2 transfer learning,
            and explainable Mamdani fuzzy risk scoring.
          </p>
        </div>

        <div className="hero-bottom">
          <a href="#workspace" className="primary-cta">
            Open Analysis Workspace <ArrowRight size={16} />
          </a>
          <a href="#filmstrip" className="scroll-cue">
            Scroll to Inspect <ArrowDown size={14} />
          </a>
        </div>
      </section>

      {/* Horizontal Film-Strip Sequence */}
      <section id="filmstrip" className="filmstrip-band" aria-label="Forensic frame pipeline">
        <div className="filmstrip-track">
          {FILM_FRAMES.map((frame) => (
            <div key={frame.id} className="film-frame">
              <div className="film-sprockets" aria-hidden="true">
                {Array.from({ length: 6 }).map((_, idx) => (
                  <span key={idx} className="sprocket" />
                ))}
              </div>
              <div className="film-viewport">
                <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--accent)' }}>
                  {frame.tag}
                </span>
              </div>
              <div className="film-meta">
                <span>FRM #{frame.id}</span>
                <span>{frame.time}</span>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Face-Scanning Forensics Visual */}
      <section className="section scanner-section">
        <div className="container scanner-grid">
          <div className="scanner-box" aria-label="Frame sampling and scanning visualization">
            <div className="scan-beam" aria-hidden="true" />
            <svg
              viewBox="0 0 320 190"
              width="100%"
              height="100%"
              role="img"
              aria-label="Forensic bounding bracket diagram"
            >
              {/* Frame corner brackets */}
              <path d="M 24 44 L 24 24 L 44 24" fill="none" stroke="var(--text-muted)" strokeWidth="1.5" />
              <path d="M 276 24 L 296 24 L 296 44" fill="none" stroke="var(--text-muted)" strokeWidth="1.5" />
              <path d="M 24 146 L 24 166 L 44 166" fill="none" stroke="var(--text-muted)" strokeWidth="1.5" />
              <path d="M 276 166 L 296 166 L 296 146" fill="none" stroke="var(--text-muted)" strokeWidth="1.5" />

              {/* Target tracking bracket */}
              <rect
                x="110"
                y="42"
                width="100"
                height="106"
                fill="none"
                stroke="var(--accent)"
                strokeWidth="1.5"
                strokeDasharray="6 4"
              />
              <circle cx="160" cy="86" r="24" fill="none" stroke="var(--text-muted)" strokeWidth="1.2" />
              <line x1="160" y1="30" x2="160" y2="160" stroke="var(--border-strong)" strokeWidth="1" />
              <line x1="90" y1="95" x2="230" y2="95" stroke="var(--border-strong)" strokeWidth="1" />
              <text x="115" y="164" fill="var(--accent)" fontSize="9" fontFamily="IBM Plex Mono, monospace">
                224x224 RGB // 5 SAMPLED FRAMES
              </text>
            </svg>
          </div>

          <div>
            <p className="eyebrow">01 // FORENSIC DISCIPLINE</p>
            <h2 className="section-title">
              Bounded sampling, not brute-force guesswork.
            </h2>
            <p style={{ color: 'var(--text-muted)', marginBottom: '1.25rem' }}>
              Instead of loading entire videos into memory or trusting file extensions,
              VERITAS normalizes incoming containers, extracts 5 evenly spaced 224×224 RGB
              frames, and pairs neural scores with inter-frame consistency rules.
            </p>
            <div className="status-pill">
              <ScanFace size={14} color="var(--accent)" />
              <span>REAL = 0 · FAKE = 1 · Threshold = 0.50</span>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
