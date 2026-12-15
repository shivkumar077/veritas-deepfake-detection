import { useEffect, useState } from 'react';
import { AboutLimitations } from './components/AboutLimitations';
import { AnalysisWorkspace } from './components/AnalysisWorkspace';
import { CinematicHero } from './components/CinematicHero';
import { HowItWorks } from './components/HowItWorks';
import { MethodologySection } from './components/MethodologySection';
import { Navbar } from './components/Navbar';
import { useTheme } from './hooks/useTheme';
import type { HealthResponse } from './types/analysis';

export function App() {
  const { theme, toggleTheme } = useTheme();
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: HealthResponse | null) => {
        if (active && data) {
          setHealth(data);
        }
      })
      .catch(() => {
        if (active) setHealth(null);
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <>
      <Navbar theme={theme} onToggleTheme={toggleTheme} health={health} />
      <main>
        <CinematicHero />
        <HowItWorks />
        <MethodologySection />
        <AnalysisWorkspace health={health} />
        <AboutLimitations />
      </main>
      <footer className="footer">
        <div className="container" style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.75rem' }}>
          <span className="mono">VERITAS // See Beyond the Frame</span>
          <span className="mono">Academic Prototype · MobileNetV2 + Mamdani Fuzzy Risk Engine</span>
        </div>
      </footer>
    </>
  );
}

export default App;
