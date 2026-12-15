import type { CSSProperties } from 'react';

interface NeonNode {
  id: string;
  color: 'red' | 'cyan' | 'white';
  style: CSSProperties;
  duration: string;
  delay: string;
}

interface VerticalTrail {
  id: string;
  color: 'red' | 'blue' | 'white';
  direction: 'up' | 'down';
  left: string;
  top: string;
  height: string;
  length: string;
  opacity: number;
  duration: string;
  delay: string;
}

interface WindowCell {
  id: string;
  left: string;
  top: string;
  width: string;
  height: string;
  tone: 'warm' | 'cool' | 'red';
  duration: string;
  delay: string;
}

// Positioned directly over existing neon strips & rooftop beacons in neon-city-hero.webp
const NEON_NODES: NeonNode[] = [
  { id: 'n-red-r1', color: 'red', style: { right: '20.5%', top: '42%', width: '5vw', height: '16vh' }, duration: '7.3s', delay: '-1.2s' },
  { id: 'n-red-r2', color: 'red', style: { right: '6.5%', top: '64%', width: '4.5vw', height: '14vh' }, duration: '11.7s', delay: '-4.8s' },
  { id: 'n-red-l1', color: 'red', style: { left: '15.5%', top: '12%', width: '3vw', height: '5vh' }, duration: '13.1s', delay: '-2.6s' },
  { id: 'n-cyan-r1', color: 'cyan', style: { right: '34%', top: '48%', width: '5vw', height: '24vh' }, duration: '8.9s', delay: '-3.1s' },
  { id: 'n-cyan-l1', color: 'cyan', style: { left: '9.5%', top: '52%', width: '4vw', height: '18vh' }, duration: '10.3s', delay: '-6.4s' },
  { id: 'n-white-c1', color: 'white', style: { left: '37%', top: '63%', width: '5vw', height: '8vh' }, duration: '15.4s', delay: '-5.2s' },
];

// Vertical light trails confined strictly to flanking skyscraper facades (never over VERITAS)
const VERTICAL_TRAILS: VerticalTrail[] = [
  { id: 'vt-1', color: 'blue', direction: 'up', left: '10.6%', top: '34%', height: '42%', length: '44px', opacity: 0.52, duration: '7.4s', delay: '-1.8s' },
  { id: 'vt-2', color: 'red', direction: 'down', left: '16.2%', top: '20%', height: '38%', length: '34px', opacity: 0.48, duration: '9.6s', delay: '-5.1s' },
  { id: 'vt-3', color: 'white', direction: 'up', left: '22.4%', top: '26%', height: '40%', length: '28px', opacity: 0.42, duration: '6.8s', delay: '-2.9s' },
  { id: 'vt-4', color: 'blue', direction: 'down', left: '26.8%', top: '40%', height: '32%', length: '38px', opacity: 0.45, duration: '11.2s', delay: '-7.3s' },
  { id: 'vt-5', color: 'blue', direction: 'up', left: '64.6%', top: '44%', height: '38%', length: '52px', opacity: 0.56, duration: '6.3s', delay: '-0.9s' },
  { id: 'vt-6', color: 'red', direction: 'down', left: '78.2%', top: '36%', height: '34%', length: '42px', opacity: 0.58, duration: '8.1s', delay: '-4.2s' },
  { id: 'vt-7', color: 'white', direction: 'up', left: '72.4%', top: '54%', height: '32%', length: '26px', opacity: 0.38, duration: '10.7s', delay: '-6.0s' },
  { id: 'vt-8', color: 'red', direction: 'up', left: '92.4%', top: '54%', height: '30%', length: '46px', opacity: 0.54, duration: '7.9s', delay: '-3.5s' },
  { id: 'vt-9', color: 'blue', direction: 'down', left: '84.5%', top: '12%', height: '36%', length: '32px', opacity: 0.4, duration: '12.4s', delay: '-8.1s' },
  { id: 'vt-10', color: 'white', direction: 'down', left: '6.8%', top: '14%', height: '48%', length: '36px', opacity: 0.36, duration: '9.1s', delay: '-2.2s' },
];

// Individual building windows across separate towers with independent cycles
const LIVING_WINDOWS: WindowCell[] = [
  // Far-left tower
  { id: 'w-1', left: '4.2%', top: '34%', width: '5px', height: '3px', tone: 'warm', duration: '6.7s', delay: '-1.1s' },
  { id: 'w-2', left: '6.4%', top: '49%', width: '5px', height: '3px', tone: 'cool', duration: '9.3s', delay: '-4.6s' },
  { id: 'w-3', left: '3.8%', top: '61%', width: '6px', height: '3px', tone: 'warm', duration: '11.8s', delay: '-7.2s' },
  // Mid-left brutalist tower
  { id: 'w-4', left: '21.6%', top: '28%', width: '4px', height: '2px', tone: 'warm', duration: '5.9s', delay: '-2.3s' },
  { id: 'w-5', left: '23.1%', top: '39%', width: '4px', height: '2px', tone: 'cool', duration: '8.4s', delay: '-5.7s' },
  { id: 'w-6', left: '20.8%', top: '52%', width: '4px', height: '2px', tone: 'warm', duration: '12.6s', delay: '-1.9s' },
  { id: 'w-7', left: '24.2%', top: '60%', width: '4px', height: '2px', tone: 'red', duration: '10.1s', delay: '-6.8s' },
  // Background left-center towers
  { id: 'w-8', left: '29.5%', top: '48%', width: '3px', height: '2px', tone: 'cool', duration: '7.2s', delay: '-3.4s' },
  { id: 'w-9', left: '32.8%', top: '41%', width: '3px', height: '2px', tone: 'warm', duration: '13.5s', delay: '-8.9s' },
  { id: 'w-10', left: '38.4%', top: '53%', width: '3px', height: '2px', tone: 'warm', duration: '6.3s', delay: '-0.7s' },
  { id: 'w-11', left: '36.2%', top: '71%', width: '4px', height: '2px', tone: 'cool', duration: '9.8s', delay: '-4.1s' },
  // Background right-center towers
  { id: 'w-12', left: '58.6%', top: '56%', width: '3px', height: '2px', tone: 'warm', duration: '8.7s', delay: '-2.8s' },
  { id: 'w-13', left: '61.2%', top: '67%', width: '3px', height: '2px', tone: 'cool', duration: '11.4s', delay: '-6.2s' },
  // Mid-right neon tower
  { id: 'w-14', left: '67.4%', top: '36%', width: '4px', height: '2px', tone: 'warm', duration: '7.6s', delay: '-1.5s' },
  { id: 'w-15', left: '69.8%', top: '52%', width: '4px', height: '2px', tone: 'cool', duration: '10.9s', delay: '-5.3s' },
  { id: 'w-16', left: '66.9%', top: '66%', width: '4px', height: '2px', tone: 'warm', duration: '6.1s', delay: '-3.9s' },
  { id: 'w-17', left: '70.6%', top: '73%', width: '4px', height: '2px', tone: 'cool', duration: '14.2s', delay: '-9.4s' },
  // Right foreground towers
  { id: 'w-18', left: '81.5%', top: '22%', width: '5px', height: '3px', tone: 'cool', duration: '8.2s', delay: '-2.1s' },
  { id: 'w-19', left: '84.2%', top: '48%', width: '5px', height: '3px', tone: 'warm', duration: '11.1s', delay: '-7.6s' },
  { id: 'w-20', left: '88.6%', top: '61%', width: '5px', height: '3px', tone: 'red', duration: '9.5s', delay: '-4.4s' },
  { id: 'w-21', left: '95.8%', top: '28%', width: '5px', height: '3px', tone: 'warm', duration: '7.1s', delay: '-0.8s' },
  { id: 'w-22', left: '96.4%', top: '57%', width: '5px', height: '3px', tone: 'cool', duration: '12.9s', delay: '-6.5s' },
];

export function CityAtmosphere() {
  return (
    <div className="city-atmosphere" aria-hidden="true">
      {/* Gentle atmospheric haze + subtle distant aerial searchlights */}
      <div className="cinema-haze" />
      <div className="sky-searchlight sky-searchlight-left" />
      <div className="sky-searchlight sky-searchlight-right" />

      {/* Independent neon flickers & brightness surges */}
      {NEON_NODES.map((node) => (
        <div
          key={node.id}
          className={`neon-node neon-node-${node.color}`}
          style={{
            ...node.style,
            animationDuration: node.duration,
            animationDelay: node.delay,
          }}
        />
      ))}

      {/* Vertical moving light trails along skyscraper edges */}
      {VERTICAL_TRAILS.map((trail) => (
        <div
          key={trail.id}
          className="vtrail-lane"
          style={{
            left: trail.left,
            top: trail.top,
            height: trail.height,
          }}
        >
          <span
            className={`vtrail-beam vtrail-${trail.color} vtrail-${trail.direction}`}
            style={
              {
                height: trail.length,
                '--trail-opacity': trail.opacity,
                animationDuration: trail.duration,
                animationDelay: trail.delay,
              } as CSSProperties
            }
          />
        </div>
      ))}

      {/* Individual living building windows */}
      {LIVING_WINDOWS.map((win) => (
        <span
          key={win.id}
          className={`living-window living-window-${win.tone}`}
          style={{
            left: win.left,
            top: win.top,
            width: win.width,
            height: win.height,
            animationDuration: win.duration,
            animationDelay: win.delay,
          }}
        />
      ))}

      {/* Distant slow highway traffic along the lower canyon */}
      <div className="cinema-traffic">
        <span className="traffic-mote traffic-red-1" />
        <span className="traffic-mote traffic-red-2" />
        <span className="traffic-mote traffic-white-1" />
        <span className="traffic-mote traffic-white-2" />
      </div>
    </div>
  );
}
