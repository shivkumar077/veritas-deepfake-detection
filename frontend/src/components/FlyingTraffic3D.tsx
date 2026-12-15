import { useEffect, useRef } from 'react';

interface OrbitVehicle {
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

const VEHICLES: OrbitVehicle[] = [
  // Tight weaving orbits passing directly through & around the VERITAS letters
  { angle: 0.2, speed: 0.52, rxFactor: 0.26, ryFactor: 0.048, tilt: -0.07, yOffsetFactor: -0.06, tailColor: 'rgba(235, 42, 46, 0.95)', headColor: 'rgba(135, 236, 255, 1)', trailLen: 64, size: 2.4 },
  { angle: 2.3, speed: -0.46, rxFactor: 0.29, ryFactor: 0.052, tilt: 0.08, yOffsetFactor: -0.045, tailColor: 'rgba(117, 229, 242, 0.95)', headColor: 'rgba(255, 255, 255, 1)', trailLen: 72, size: 2.3 },
  { angle: 4.1, speed: 0.58, rxFactor: 0.23, ryFactor: 0.042, tilt: 0.05, yOffsetFactor: -0.075, tailColor: 'rgba(235, 42, 46, 0.95)', headColor: 'rgba(255, 246, 230, 1)', trailLen: 58, size: 2.2 },
  { angle: 5.4, speed: -0.5, rxFactor: 0.31, ryFactor: 0.058, tilt: -0.09, yOffsetFactor: -0.03, tailColor: 'rgba(235, 42, 46, 0.9)', headColor: 'rgba(125, 230, 255, 0.98)', trailLen: 68, size: 2.2 },
  { angle: 1.1, speed: 0.42, rxFactor: 0.21, ryFactor: 0.036, tilt: -0.04, yOffsetFactor: -0.055, tailColor: 'rgba(117, 229, 242, 0.9)', headColor: 'rgba(255, 255, 255, 0.98)', trailLen: 54, size: 2.0 },
  { angle: 3.7, speed: -0.61, rxFactor: 0.25, ryFactor: 0.044, tilt: 0.11, yOffsetFactor: -0.065, tailColor: 'rgba(235, 42, 46, 0.92)', headColor: 'rgba(145, 238, 255, 1)', trailLen: 76, size: 2.4 },

  // Mid-range & wide city orbits circling the skyline canyon
  { angle: 0.7, speed: 0.34, rxFactor: 0.36, ryFactor: 0.085, tilt: -0.11, yOffsetFactor: -0.05, tailColor: 'rgba(235, 42, 46, 0.95)', headColor: 'rgba(130, 228, 255, 0.95)', trailLen: 48, size: 2.1 },
  { angle: 3.5, speed: -0.28, rxFactor: 0.38, ryFactor: 0.095, tilt: 0.09, yOffsetFactor: -0.03, tailColor: 'rgba(235, 42, 46, 0.9)', headColor: 'rgba(255, 244, 224, 0.95)', trailLen: 44, size: 2.0 },
  { angle: 1.9, speed: 0.3, rxFactor: 0.33, ryFactor: 0.068, tilt: 0.14, yOffsetFactor: -0.09, tailColor: 'rgba(117, 229, 242, 0.88)', headColor: 'rgba(255, 255, 255, 0.95)', trailLen: 42, size: 1.9 },
  { angle: 5.1, speed: -0.39, rxFactor: 0.28, ryFactor: 0.062, tilt: -0.08, yOffsetFactor: -0.01, tailColor: 'rgba(235, 42, 46, 0.92)', headColor: 'rgba(255, 240, 215, 0.92)', trailLen: 40, size: 1.9 },
  { angle: 2.7, speed: 0.22, rxFactor: 0.42, ryFactor: 0.11, tilt: -0.06, yOffsetFactor: -0.14, tailColor: 'rgba(235, 42, 46, 0.8)', headColor: 'rgba(140, 225, 255, 0.85)', trailLen: 34, size: 1.6 },
  { angle: 0.9, speed: -0.24, rxFactor: 0.4, ryFactor: 0.08, tilt: 0.07, yOffsetFactor: 0.06, tailColor: 'rgba(235, 42, 46, 0.82)', headColor: 'rgba(255, 242, 220, 0.88)', trailLen: 36, size: 1.7 },
  { angle: 4.6, speed: 0.48, rxFactor: 0.18, ryFactor: 0.032, tilt: -0.13, yOffsetFactor: -0.055, tailColor: 'rgba(235, 42, 46, 0.95)', headColor: 'rgba(255, 255, 255, 1)', trailLen: 52, size: 2.1 },
  { angle: 1.5, speed: -0.44, rxFactor: 0.2, ryFactor: 0.038, tilt: 0.12, yOffsetFactor: -0.04, tailColor: 'rgba(117, 229, 242, 0.92)', headColor: 'rgba(255, 255, 255, 1)', trailLen: 56, size: 2.1 },
];

export function FlyingTraffic3D() {
  const backCanvasRef = useRef<HTMLCanvasElement>(null);
  const frontCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return;

    const backCanvas = backCanvasRef.current;
    const frontCanvas = frontCanvasRef.current;
    if (!backCanvas || !frontCanvas) return;

    const backCtx = backCanvas.getContext('2d');
    const frontCtx = frontCanvas.getContext('2d');
    if (!backCtx || !frontCtx) return;

    let width = 0;
    let height = 0;
    let dpr = 1;

    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      for (const c of [backCanvas, frontCanvas]) {
        c.width = Math.floor(width * dpr);
        c.height = Math.floor(height * dpr);
        c.style.width = `${width}px`;
        c.style.height = `${height}px`;
      }
      backCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      frontCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener('resize', resize);

    const state = VEHICLES.map((v) => ({ ...v }));
    let rafId = 0;
    let lastTime = performance.now();

    const drawVehicle = (
      ctx: CanvasRenderingContext2D,
      v: OrbitVehicle,
      cx: number,
      cy: number,
      zDepth: number
    ) => {
      const rx = width * v.rxFactor;
      const ry = height * v.ryFactor;

      const posAt = (ang: number) => {
        const lx = Math.cos(ang) * rx;
        const ly = Math.sin(ang) * ry;
        const x = cx + lx * Math.cos(v.tilt) - ly * Math.sin(v.tilt);
        const y = cy + lx * Math.sin(v.tilt) + ly * Math.cos(v.tilt);
        return { x, y };
      };

      const curr = posAt(v.angle);
      const prev = posAt(v.angle - Math.sign(v.speed) * 0.14);

      const scale = zDepth >= 0 ? 0.95 + zDepth * 0.4 : 0.55 + (zDepth + 1) * 0.3;
      const alpha = zDepth >= 0 ? 0.94 : 0.48 + (zDepth + 1) * 0.25;

      const dx = curr.x - prev.x;
      const dy = curr.y - prev.y;
      const dist = Math.hypot(dx, dy) || 1;
      const ux = dx / dist;
      const uy = dy / dist;

      // Glowing contrail behind vehicle / meteor streak
      const tailX = curr.x - ux * v.trailLen * scale;
      const tailY = curr.y - uy * v.trailLen * scale;
      const grad = ctx.createLinearGradient(tailX, tailY, curr.x, curr.y);
      grad.addColorStop(0, 'rgba(0, 0, 0, 0)');
      grad.addColorStop(0.55, v.tailColor);
      grad.addColorStop(1, v.headColor);

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = grad;
      ctx.lineWidth = Math.max(1, v.size * 0.72 * scale);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(tailX, tailY);
      ctx.lineTo(curr.x, curr.y);
      ctx.stroke();

      // Tiny dark fuselage silhouette on near-side pass
      if (zDepth > 0.15) {
        ctx.fillStyle = '#07090c';
        ctx.beginPath();
        ctx.ellipse(
          curr.x,
          curr.y,
          3.4 * scale,
          1.2 * scale,
          Math.atan2(dy, dx),
          0,
          Math.PI * 2
        );
        ctx.fill();
      }

      // Bright shining head flare + crimson rear dot
      ctx.fillStyle = v.headColor;
      ctx.beginPath();
      ctx.arc(curr.x + ux * 1.8 * scale, curr.y + uy * 1.8 * scale, 1.5 * scale, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = v.tailColor;
      ctx.beginPath();
      ctx.arc(curr.x - ux * 2.2 * scale, curr.y - uy * 2.2 * scale, 1.15 * scale, 0, Math.PI * 2);
      ctx.fill();

      ctx.restore();
    };

    const tick = (now: number) => {
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;

      backCtx.clearRect(0, 0, width, height);
      frontCtx.clearRect(0, 0, width, height);

      const centerX = width * 0.5;
      const baseCenterY = height * 0.44;

      for (const v of state) {
        v.angle += v.speed * dt;
        const zDepth = Math.sin(v.angle);
        const cy = baseCenterY + height * v.yOffsetFactor;
        const targetCtx = zDepth >= 0 ? frontCtx : backCtx;
        drawVehicle(targetCtx, v, centerX, cy, zDepth);
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
    };
  }, []);

  return (
    <>
      <canvas ref={backCanvasRef} className="flying-traffic-back" aria-hidden="true" />
      <canvas ref={frontCanvasRef} className="flying-traffic-front" aria-hidden="true" />
    </>
  );
}
