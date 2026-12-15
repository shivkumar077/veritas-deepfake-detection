import { useEffect, useRef } from 'react';

interface BackgroundTrail {
  angle: number;
  speed: number;
  rxFactor: number;
  ryFactor: number;
  tilt: number;
  yOffsetFactor: number;
  tailColor: string;
  headColor: string;
  trailLen: number;
  size: number;
}

// 4 restrained background-only trails passing behind VERITAS (never in front of the text)
const BACKGROUND_TRAILS: BackgroundTrail[] = [
  { angle: 0.3, speed: 0.34, rxFactor: 0.34, ryFactor: 0.055, tilt: -0.07, yOffsetFactor: -0.06, tailColor: 'rgba(235, 42, 46, 0.9)', headColor: 'rgba(120, 232, 255, 0.95)', trailLen: 54, size: 2.0 },
  { angle: 2.6, speed: -0.29, rxFactor: 0.37, ryFactor: 0.065, tilt: 0.08, yOffsetFactor: -0.04, tailColor: 'rgba(117, 229, 242, 0.88)', headColor: 'rgba(255, 246, 230, 0.92)', trailLen: 58, size: 1.9 },
  { angle: 4.5, speed: 0.25, rxFactor: 0.31, ryFactor: 0.048, tilt: 0.05, yOffsetFactor: -0.075, tailColor: 'rgba(235, 42, 46, 0.85)', headColor: 'rgba(255, 244, 224, 0.9)', trailLen: 48, size: 1.8 },
  { angle: 1.4, speed: -0.22, rxFactor: 0.4, ryFactor: 0.085, tilt: -0.09, yOffsetFactor: -0.02, tailColor: 'rgba(235, 42, 46, 0.78)', headColor: 'rgba(135, 225, 255, 0.85)', trailLen: 42, size: 1.6 },
];

export function FlyingTraffic3D() {
  const backCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return;

    const canvas = backCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let width = 0;
    let height = 0;
    let dpr = 1;

    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener('resize', resize);

    const state = BACKGROUND_TRAILS.map((t) => ({ ...t }));
    let rafId = 0;
    let lastTime = performance.now();

    const drawTrail = (t: BackgroundTrail, cx: number, cy: number) => {
      const rx = width * t.rxFactor;
      const ry = height * t.ryFactor;

      const posAt = (ang: number) => {
        const lx = Math.cos(ang) * rx;
        const ly = Math.sin(ang) * ry;
        return {
          x: cx + lx * Math.cos(t.tilt) - ly * Math.sin(t.tilt),
          y: cy + lx * Math.sin(t.tilt) + ly * Math.cos(t.tilt),
        };
      };

      const curr = posAt(t.angle);
      const prev = posAt(t.angle - Math.sign(t.speed) * 0.14);
      const depthFade = 0.55 + (Math.sin(t.angle) + 1) * 0.18;

      const dx = curr.x - prev.x;
      const dy = curr.y - prev.y;
      const dist = Math.hypot(dx, dy) || 1;
      const ux = dx / dist;
      const uy = dy / dist;

      const tailX = curr.x - ux * t.trailLen;
      const tailY = curr.y - uy * t.trailLen;
      const grad = ctx.createLinearGradient(tailX, tailY, curr.x, curr.y);
      grad.addColorStop(0, 'rgba(0, 0, 0, 0)');
      grad.addColorStop(0.55, t.tailColor);
      grad.addColorStop(1, t.headColor);

      ctx.save();
      ctx.globalAlpha = depthFade;
      ctx.strokeStyle = grad;
      ctx.lineWidth = t.size * 0.7;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(tailX, tailY);
      ctx.lineTo(curr.x, curr.y);
      ctx.stroke();

      ctx.fillStyle = t.headColor;
      ctx.beginPath();
      ctx.arc(curr.x + ux * 1.4, curr.y + uy * 1.4, 1.35, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = t.tailColor;
      ctx.beginPath();
      ctx.arc(curr.x - ux * 1.8, curr.y - uy * 1.8, 1.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    };

    const tick = (now: number) => {
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;

      ctx.clearRect(0, 0, width, height);
      const centerX = width * 0.5;
      const baseCenterY = height * 0.44;

      for (const t of state) {
        t.angle += t.speed * dt;
        drawTrail(t, centerX, baseCenterY + height * t.yOffsetFactor);
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
    };
  }, []);

  return <canvas ref={backCanvasRef} className="flying-traffic-back" aria-hidden="true" />;
}
