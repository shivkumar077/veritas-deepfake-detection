import { useCallback, useEffect, useRef, useState } from 'react';

type GlitchVariant = 'wordmark' | 'tagline' | 'scroll';

interface GlitchTextProps {
  text: string;
  as: 'h1' | 'p';
  variant: GlitchVariant;
  className?: string;
  repeatWhileHovered?: boolean;
}

const BURST_DURATION_MS: Record<GlitchVariant, number> = {
  wordmark: 460,
  tagline: 340,
  scroll: 320,
};

export function GlitchText({
  text,
  as: Tag,
  variant,
  className = '',
  repeatWhileHovered = false,
}: GlitchTextProps) {
  const [isGlitching, setIsGlitching] = useState(false);
  const isHoveredRef = useRef(false);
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

  const prefersReducedMotion = () =>
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const triggerBurst = useCallback(() => {
    if (prefersReducedMotion()) return;

    // Reset any pending burst-end timer cleanly so each burst lasts its full window.
    if (burstTimerRef.current !== null) {
      window.clearTimeout(burstTimerRef.current);
    }

    setIsGlitching(true);
    burstTimerRef.current = window.setTimeout(() => {
      setIsGlitching(false);
      burstTimerRef.current = null;

      if (repeatWhileHovered && isHoveredRef.current) {
        const delayMs = 1400 + Math.floor(Math.random() * 1200);
        nextBurstTimerRef.current = window.setTimeout(() => {
          nextBurstTimerRef.current = null;
          if (isHoveredRef.current) {
            triggerBurst();
          }
        }, delayMs);
      }
    }, BURST_DURATION_MS[variant]);
  }, [repeatWhileHovered, variant]);

  useEffect(() => {
    return () => clearTimers();
  }, [clearTimers]);

  const handlePointerEnter = () => {
    isHoveredRef.current = true;
    if (!isGlitching) {
      triggerBurst();
    }
  };

  const handlePointerLeave = () => {
    isHoveredRef.current = false;
    // Stop scheduling future bursts; allow any active burst to settle naturally.
    if (nextBurstTimerRef.current !== null) {
      window.clearTimeout(nextBurstTimerRef.current);
      nextBurstTimerRef.current = null;
    }
  };

  const handleFocus = () => {
    if (!isGlitching) {
      triggerBurst();
    }
  };

  const handleBlur = () => {
    isHoveredRef.current = false;
    if (nextBurstTimerRef.current !== null) {
      window.clearTimeout(nextBurstTimerRef.current);
      nextBurstTimerRef.current = null;
    }
  };

  const handlePointerDown = (e: React.PointerEvent) => {
    if (e.pointerType === 'touch') {
      triggerBurst();
    }
  };

  return (
    <Tag
      className={`glitch-target glitch-${variant} ${isGlitching ? 'is-glitching' : ''} ${className}`.trim()}
      data-text={text}
      tabIndex={0}
      onPointerEnter={handlePointerEnter}
      onPointerLeave={handlePointerLeave}
      onPointerDown={handlePointerDown}
      onFocus={handleFocus}
      onBlur={handleBlur}
    >
      {text}
    </Tag>
  );
}
