import { motion } from 'framer-motion';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { useState } from 'react';
import type { AnalysisResponse } from '../types/analysis';

interface ResultsPanelProps {
  result: AnalysisResponse;
}

export function ResultsPanel({ result }: ResultsPanelProps) {
  const [showRules, setShowRules] = useState(false);
  const { normalization: norm, fuzzy } = result;

  return (
    <motion.div
      id="results-view"
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35 }}
      style={{ marginTop: '2rem' }}
    >
      <p className="eyebrow">RESULTS // FORENSIC REPORT</p>

      {/* Distinct A, B, C result cards */}
      <div className="results-metrics">
        <div className="card-elevated">
          <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            A. MODEL FAKE PROBABILITY
          </span>
          <div style={{ fontSize: '2rem', fontWeight: 700, marginTop: '0.35rem' }}>
            {(result.mean_fake_probability * 100).toFixed(1)}%
          </div>
          <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
            Mean across {result.frames_analysed} frames
          </div>
        </div>

        <div className="card-elevated">
          <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            B. MODEL CLASSIFICATION
          </span>
          <div style={{ marginTop: '0.55rem' }}>
            <span className={`badge ${result.model_classification}`} style={{ fontSize: '1rem', padding: '0.35rem 0.85rem' }}>
              {result.model_classification}
            </span>
          </div>
          <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '0.5rem' }}>
            Threshold {result.classification_threshold.toFixed(2)} (REAL=0, FAKE=1)
          </div>
        </div>

        <div className="card-elevated">
          <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            C. FUZZY RISK ASSESSMENT
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginTop: '0.35rem' }}>
            <span style={{ fontSize: '2rem', fontWeight: 700 }}>
              {fuzzy.risk_score.toFixed(1)}
            </span>
            <span className={`badge ${fuzzy.risk_category}`}>{fuzzy.risk_category}</span>
          </div>
          <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
            Consistency {(fuzzy.consistency_score * 100).toFixed(0)}% · Experimental indicator
          </div>
        </div>
      </div>

      {/* Summary + Normalization details */}
      <div className="card" style={{ marginBottom: '1.25rem' }}>
        <p style={{ margin: '0 0 0.75rem 0' }}>{result.summary_explanation}</p>
        <p className="mono" style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-muted)' }}>
          {fuzzy.explanation}
        </p>
      </div>

      <div className="limits-row">
        <div className="limit-chip">
          <span className="label">Original Video</span>
          <span className="val mono">
            {norm.original_format} · {norm.original_width}×{norm.original_height} ({norm.original_orientation})
          </span>
        </div>
        <div className="limit-chip">
          <span className="label">Normalized MP4</span>
          <span className="val mono">
            {norm.normalized_width}×{norm.normalized_height} ({norm.normalized_orientation})
          </span>
        </div>
        <div className="limit-chip">
          <span className="label">Mean / Median / Std</span>
          <span className="val mono">
            {result.mean_fake_probability.toFixed(3)} / {result.median_fake_probability.toFixed(3)} / {result.std_fake_probability.toFixed(3)}
          </span>
        </div>
        <div className="limit-chip">
          <span className="label">Duration & Rotation</span>
          <span className="val mono">
            {norm.duration_seconds.toFixed(1)}s · {norm.rotation_degrees}°
          </span>
        </div>
      </div>

      {/* Frame-by-frame probabilities */}
      <div className="card" style={{ marginBottom: '1.25rem' }}>
        <h3 style={{ margin: '0 0 1rem 0', fontSize: '1rem' }}>
          Frame-by-Frame FAKE Probabilities ({result.frames_analysed} Sampled Frames)
        </h3>
        {result.frame_results.map((fp) => {
          const pct = fp.fake_probability * 100;
          const isHigh = fp.fake_probability >= result.classification_threshold;
          return (
            <div key={fp.frame_index} className="bar-row">
              <span>
                #{fp.frame_index + 1} · {fp.timestamp_seconds.toFixed(2)}s
              </span>
              <div className="bar-track">
                <div
                  className={`bar-fill ${isHigh ? 'high' : ''}`}
                  style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                />
              </div>
              <span style={{ textAlign: 'right' }}>{pct.toFixed(1)}%</span>
            </div>
          );
        })}
      </div>

      {/* Active Fuzzy Rules */}
      <div className="card" style={{ marginBottom: '1.25rem' }}>
        <button
          type="button"
          onClick={() => setShowRules((s) => !s)}
          style={{
            width: '100%',
            background: 'none',
            border: 'none',
            color: 'var(--text)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            padding: 0,
            fontSize: '0.96rem',
            fontWeight: 600,
          }}
        >
          <span>Active Fuzzy Rules ({fuzzy.active_rules.length})</span>
          {showRules ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
        </button>

        {showRules && (
          <div className="table-wrap" style={{ marginTop: '1rem' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Rule</th>
                  <th>Prob</th>
                  <th>Consistency</th>
                  <th>Output</th>
                  <th>Strength</th>
                </tr>
              </thead>
              <tbody>
                {fuzzy.active_rules.map((r) => (
                  <tr key={r.rule_id}>
                    <td className="mono">{r.rule_id}</td>
                    <td>{r.antecedent_prob}</td>
                    <td>{r.antecedent_consistency}</td>
                    <td>
                      <span className={`badge ${r.consequent_risk.toUpperCase()}`}>
                        {r.consequent_risk.toUpperCase()}
                      </span>
                    </td>
                    <td className="mono">{r.strength.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="alert-warning">
        <strong className="mono" style={{ fontSize: '0.78rem', display: 'block', marginBottom: '0.25rem' }}>
          EXPERIMENTAL PROTOTYPE NOTICE
        </strong>
        <span style={{ fontSize: '0.88rem' }}>{result.disclaimer}</span>
      </div>
    </motion.div>
  );
}
