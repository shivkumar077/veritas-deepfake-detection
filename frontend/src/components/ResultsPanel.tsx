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
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: 'easeOut' }}
      style={{ marginTop: '2.25rem' }}
    >
      <p className="lab-eyebrow">RESULTS // FORENSIC REPORT</p>

      <div className="lab-results-grid">
        <motion.div
          className="lab-card-elevated"
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35, delay: 0.05 }}
        >
          <span className="mono" style={{ fontSize: '0.7rem', color: '#98938a' }}>
            A. MODEL FAKE PROBABILITY
          </span>
          <div style={{ fontSize: '2.1rem', fontWeight: 700, marginTop: '0.35rem', color: '#6fdceb' }}>
            {(result.mean_fake_probability * 100).toFixed(1)}%
          </div>
          <div className="mono" style={{ fontSize: '0.72rem', color: '#98938a' }}>
            Mean across {result.frames_analysed} frames
          </div>
        </motion.div>

        <motion.div
          className="lab-card-elevated"
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35, delay: 0.12 }}
        >
          <span className="mono" style={{ fontSize: '0.7rem', color: '#98938a' }}>
            B. MODEL CLASSIFICATION
          </span>
          <div style={{ marginTop: '0.6rem' }}>
            <span className={`lab-badge ${result.model_classification}`}>
              {result.model_classification}
            </span>
          </div>
          <div className="mono" style={{ fontSize: '0.72rem', color: '#98938a', marginTop: '0.55rem' }}>
            Threshold {result.classification_threshold.toFixed(2)} (REAL=0, FAKE=1)
          </div>
        </motion.div>

        <motion.div
          className="lab-card-elevated"
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35, delay: 0.19 }}
        >
          <span className="mono" style={{ fontSize: '0.7rem', color: '#98938a' }}>
            C. FUZZY RISK ASSESSMENT
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginTop: '0.35rem' }}>
            <span style={{ fontSize: '2.1rem', fontWeight: 700, color: '#e6dfd3' }}>
              {fuzzy.risk_score.toFixed(1)}
            </span>
            <span className={`lab-badge ${fuzzy.risk_category}`}>{fuzzy.risk_category}</span>
          </div>
          <div className="mono" style={{ fontSize: '0.72rem', color: '#98938a' }}>
            Consistency {(fuzzy.consistency_score * 100).toFixed(0)}% · Experimental indicator
          </div>
        </motion.div>
      </div>

      <div className="lab-card" style={{ marginBottom: '1.25rem' }}>
        <p style={{ margin: '0 0 0.65rem 0', color: '#e6dfd3' }}>{result.summary_explanation}</p>
        <p className="mono" style={{ margin: 0, fontSize: '0.76rem', color: '#98938a' }}>
          {fuzzy.explanation}
        </p>
      </div>

      <div className="lab-limits-row">
        <div className="lab-limit-chip">
          <span className="label">Original Video</span>
          <span className="val mono">
            {norm.original_format} · {norm.original_width}×{norm.original_height} ({norm.original_orientation})
          </span>
        </div>
        <div className="lab-limit-chip">
          <span className="label">Normalized MP4</span>
          <span className="val mono">
            {norm.normalized_width}×{norm.normalized_height} ({norm.normalized_orientation})
          </span>
        </div>
        <div className="lab-limit-chip">
          <span className="label">Mean / Median / Std</span>
          <span className="val mono">
            {result.mean_fake_probability.toFixed(3)} / {result.median_fake_probability.toFixed(3)} /{' '}
            {result.std_fake_probability.toFixed(3)}
          </span>
        </div>
        <div className="lab-limit-chip">
          <span className="label">Duration &amp; Rotation</span>
          <span className="val mono">
            {norm.duration_seconds.toFixed(1)}s · {norm.rotation_degrees}°
          </span>
        </div>
      </div>

      <div className="lab-card" style={{ marginBottom: '1.25rem' }}>
        <h3 style={{ margin: '0 0 1rem 0', fontSize: '0.98rem', color: '#e6dfd3' }}>
          Frame-by-Frame FAKE Probabilities ({result.frames_analysed} Sampled Frames)
        </h3>
        {result.frame_results.map((fp, idx) => {
          const pct = fp.fake_probability * 100;
          const isHigh = fp.fake_probability >= result.classification_threshold;
          return (
            <div key={fp.frame_index} className="lab-bar-row">
              <span>
                #{fp.frame_index + 1} · {fp.timestamp_seconds.toFixed(2)}s
              </span>
              <div className="lab-bar-track">
                <motion.div
                  className={`lab-bar-fill ${isHigh ? 'high' : ''}`}
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                  transition={{ duration: 0.55, delay: 0.08 * idx, ease: 'easeOut' }}
                />
              </div>
              <span style={{ textAlign: 'right' }}>{pct.toFixed(1)}%</span>
            </div>
          );
        })}
      </div>

      <div className="lab-card" style={{ marginBottom: '1.25rem' }}>
        <button
          type="button"
          onClick={() => setShowRules((s) => !s)}
          style={{
            width: '100%',
            background: 'none',
            border: 'none',
            color: '#e6dfd3',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            padding: 0,
            fontSize: '0.94rem',
            fontWeight: 600,
            cursor: 'pointer',
          }}
        >
          <span>Active Fuzzy Rules ({fuzzy.active_rules.length})</span>
          {showRules ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
        </button>

        {showRules && (
          <div className="lab-table-wrap" style={{ marginTop: '1rem' }}>
            <table className="lab-table">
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
                      <span className={`lab-badge ${r.consequent_risk.toUpperCase()}`}>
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

      <div className="lab-alert-warning">
        <strong className="mono" style={{ fontSize: '0.74rem', display: 'block', marginBottom: '0.25rem' }}>
          EXPERIMENTAL PROTOTYPE NOTICE
        </strong>
        <span style={{ fontSize: '0.86rem' }}>{result.disclaimer}</span>
      </div>
    </motion.div>
  );
}
