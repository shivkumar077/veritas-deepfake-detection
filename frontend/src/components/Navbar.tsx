import { Menu, Moon, Sun, X } from 'lucide-react';
import { useState } from 'react';
import type { HealthResponse, ThemeMode } from '../types/analysis';

interface NavbarProps {
  theme: ThemeMode;
  onToggleTheme: () => void;
  health: HealthResponse | null;
}

const NAV_ITEMS = [
  { label: 'Overview', href: '#overview' },
  { label: 'How It Works', href: '#how-it-works' },
  { label: 'Methodology', href: '#methodology' },
  { label: 'Workspace', href: '#workspace' },
  { label: 'Limitations', href: '#limitations' },
];

export function Navbar({ theme, onToggleTheme, health }: NavbarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const apiOnline = Boolean(health && health.status === 'ok');

  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <a href="#overview" className="brand-mark">
          <span className="brand-dot" aria-hidden="true" />
          <span>VERITAS</span>
        </a>

        <nav className="nav-links" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <a key={item.href} href={item.href}>
              {item.label}
            </a>
          ))}
        </nav>

        <div className="nav-actions">
          <span
            className="status-pill"
            title={
              apiOnline
                ? health?.model_loaded
                  ? `API connected (${health.model_name ?? 'MobileNetV2'})`
                  : 'API connected (model checkpoint missing)'
                : 'Backend API offline'
            }
          >
            <span
              className={`status-dot ${apiOnline && health?.model_loaded ? 'online' : 'offline'}`}
            />
            {apiOnline ? (health?.model_loaded ? 'API + Model Ready' : 'Model Missing') : 'API Offline'}
          </span>

          <button
            type="button"
            className="icon-btn"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
          >
            {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          </button>

          <button
            type="button"
            className="icon-btn mobile-menu-btn"
            onClick={() => setMenuOpen((o) => !o)}
            aria-label="Toggle navigation menu"
            aria-expanded={menuOpen}
          >
            {menuOpen ? <X size={16} /> : <Menu size={16} />}
          </button>
        </div>
      </div>

      {menuOpen && (
        <nav className="mobile-drawer" aria-label="Mobile navigation">
          {NAV_ITEMS.map((item) => (
            <a key={item.href} href={item.href} onClick={() => setMenuOpen(false)}>
              {item.label}
            </a>
          ))}
        </nav>
      )}
    </header>
  );
}
