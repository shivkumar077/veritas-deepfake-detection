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
  // Primary wide orbits circling around VERITAS (passing behind & in front)
  { angle: 0.4, speed: 0.34, rxFactor: 0.33, ryFactor: 0.085, tilt: -0.11, yOffsetFactor: -0.05, tailColor: 'rgba(235, 42, 46, 0.95)', headColor: 'rgba(130, 228, 255, 0.95)', trailLen: 36, size: 2.3 },
  { angle: 3.5, speed: -0.28, rxFactor: 0.36, ryFactor: 0.095, tilt: 0.09, yOffsetFactor: -0.03, tailColor: 'rgba(235, 42, 46, 0.9)', headColor: 'rgba(255, 244, 224, 0.95)', trailLen: 32, size: 2.1 },
  { angle: 1.9, speed: 0.24, rxFactor: 0.27, ryFactor: 0.065, tilt: 0.14, yOffsetFactor: -0.08, tailColor: 'rgba(235, 42, 46, 0.88)', headColor: 'rgba(120, 215, 255, 0.9)', trailLen: 26, size: 1.8 },
  { angle: 5.1, speed: -0.39, rxFactor: 0.24, ryFactor: 0.055, tilt: -0.08, yOffsetFactor: -0.01, tailColor: 'rgba(235, 42, 46, 0.92)', headColor: 'rgba(255, 240, 215, 0.92)', trailLen: 28, size: 1.9 },
  // Distant higher/lower canyon patrol craft
  { angle: 2.7, speed: 0.19, rxFactor: 0.41, ryFactor: 0.11, tilt: -0.06, yOffsetFactor: -0.14, tailColor: 'rgba(235, 42, 46, 0.78)', headColor: 'rgba(140, 225, 255, 0.82)', trailLen: 22, size: 1.5 },
  { angle: 0.9, speed: -0.21, rxFactor: 0.38, ryFactor: 0.075, tilt: 0.07, yOffsetFactor: 0.07, tailColor: 'rgba(235, 42, 46, 0.82)', headColor: 'rgba(255, 242, 220, 0.85)', trailLen: 24, size: 1.6 },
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

      const scale = zDepth >= 0 ? 0.95 + zDepth * 0.35 : 0.55 + (zDepth + 1) * 0.3;
      const alpha = zDepth >= 0 ? 0.9 : 0.45 + (zDepth + 1) * 0.25;

      const dx = curr.x - prev.x;
      const dy = curr.y - prev.y;
      const dist = Math.hypot(dx, dy) || 1;
      const ux = dx / dist;
      const uy = dy / dist;

      // Glowing contrail behind vehicle
      const tailX = curr.x - ux * v.trailLen * scale;
      const tailY = curr.y - uy * v.trailLen * scale;
      const grad = ctx.createLinearGradient(tailX, tailY, curr.x, curr.y);
      grad.addColorStop(0, 'rgba(235, 42, 46, 0)');
      grad.addColorStop(0.65, v.tailColor);
      grad.addColorStop(1, v.headColor);

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = grad;
      ctx.lineWidth = Math.max(1, v.size * 0.65 * scale);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(tailX, tailY);
      ctx.lineTo(curr.x, curr.y);
      ctx.stroke();

      // Tiny dark fuselage silhouette on near-side pass
      if (zDepth > 0.1) {
        ctx.fillStyle = '#090b0e';
        ctx.beginPath();
        ctx.ellipse(
          curr.x,
          curr.y,
          3.4 * scale,
          1.3 * scale,
          Math.atan2(dy, dx),
          0,
          Math.PI * 2
        );
        ctx.fill();
      }

      // Crisp headlight dot + crimson taillight dot
      ctx.fillStyle = v.headColor;
      ctx.beginPath();
      ctx.arc(curr.x + ux * 1.8 * scale, curr.y + uy * 1.8 * scale, 1.35 * scale, 0, Math.PI * 2);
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
        const zDepth = Math.sin(v.angle); // -1 = behind VERITAS, +1 = in front of VERITAS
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
