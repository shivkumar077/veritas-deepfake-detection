import { useCallback, useEffect, useRef, useState } from 'react';

type GlitchVariant = 'wordmark' | 'tagline' | 'scroll';

interface GlitchTextProps {
  text: string;
  as: 'h1' | 'p';
  variant: GlitchVariant;
  className?: string;
}

const BURST_DURATION_MS: Record<GlitchVariant, number> = {
  wordmark: 580,
  tagline: 440,
  scroll: 400,
};

const INITIAL_DELAY_MS: Record<GlitchVariant, number> = {
  wordmark: 900,
  tagline: 1850,
  scroll: 2650,
};

export function GlitchText({
  text,
  as: Tag,
  variant,
  className = '',
}: GlitchTextProps) {
  const [isGlitching, setIsGlitching] = useState(false);
  const burstTimerRef = useRef<number | null>(null);
  const nextBurstTimerRef = useRef<number | null>(null);

  const clearTimers = useCallback(() => {
    if (burstTimerRef.current !== null) {
      window.clearTimeout(burstTimerRef.current);
      burstTimerRef.current = null;
    }
    if (nextBurstTimerRef.current !== null) {
      window.clearTimeout(nextBurstTimerRef.current);
      nextBurstTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return;

    let cancelled = false;

    const runCycle = () => {
      if (cancelled) return;
      setIsGlitching(true);

      burstTimerRef.current = window.setTimeout(() => {
        if (cancelled) return;
        setIsGlitching(false);
        burstTimerRef.current = null;

        // Automatic 3-4 second interval between bursts
        const delayMs = 3000 + Math.floor(Math.random() * 1000);
        nextBurstTimerRef.current = window.setTimeout(() => {
          nextBurstTimerRef.current = null;
          runCycle();
        }, delayMs);
      }, BURST_DURATION_MS[variant]);
    };

    nextBurstTimerRef.current = window.setTimeout(() => {
      nextBurstTimerRef.current = null;
      runCycle();
    }, INITIAL_DELAY_MS[variant]);

    return () => {
      cancelled = true;
      clearTimers();
    };
  }, [clearTimers, variant]);

  return (
    <Tag
      className={`glitch-target glitch-${variant} ${isGlitching ? 'is-glitching' : ''} ${className}`.trim()}
      data-text={text}
    >
      {text}
      <span className="glitch-cut" aria-hidden="true" />
    </Tag>
  );
}
