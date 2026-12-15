export function AboutLimitations() {
  return (
    <section id="limitations" className="section">
      <div className="container">
        <p className="eyebrow">05 // ABOUT & LIMITATIONS</p>
        <h2 className="section-title">Honest academic scope</h2>
        <p className="section-lead">
          VERITAS is a college-level Machine Learning prototype trained on the DFDC sample
          dataset (<span className="mono">397</span> usable videos, <span className="mono">1,985</span> frames)
          using a frozen ImageNet MobileNetV2 backbone.
        </p>

        <div className="workspace-grid">
          <div className="card">
            <h3 style={{ margin: '0 0 0.75rem 0', fontSize: '1.05rem' }}>
              Observed Held-Out Test Benchmark
            </h3>
            <ul style={{ margin: 0, paddingLeft: '1.15rem', color: 'var(--text-muted)', display: 'grid', gap: '0.45rem' }}>
              <li>Video-level Test ROC-AUC: <span className="mono">0.5835</span> (54 videos)</li>
              <li>Frame-level Test ROC-AUC: <span className="mono">0.5810</span> (270 frames)</li>
              <li>Video-level Accuracy: <span className="mono">68.52%</span> (test set is 79.6% FAKE)</li>
              <li>Balanced Accuracy: <span className="mono">56.55%</span> (REAL recall 36.4%)</li>
            </ul>
          </div>

          <div className="alert-warning">
            <h3 style={{ margin: '0 0 0.65rem 0', fontSize: '1.05rem' }}>
              Responsible Use & Known Limitations
            </h3>
            <ul style={{ margin: 0, paddingLeft: '1.15rem', display: 'grid', gap: '0.4rem', fontSize: '0.9rem' }}>
              <li>Not production-ready; outputs are automated assessments, not definitive forensic proof.</li>
              <li>Authentic (REAL) videos may be flagged as FAKE, and manipulated videos may be missed.</li>
              <li>The 0–100 fuzzy score is an experimental interpretability indicator, not a calibrated probability.</li>
              <li>Full-frame 224×224 resizing loses fine facial detail (face-cropped training is planned next).</li>
            </ul>
          </div>
        </div>
      </div>
    </section>
  );
}
