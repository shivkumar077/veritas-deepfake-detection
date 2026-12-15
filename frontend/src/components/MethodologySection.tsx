const FUZZY_RULES = [
  { id: 'R1', prob: 'Low', cons: 'High', risk: 'LOW', note: 'Consistent low FAKE signal across frames' },
  { id: 'R2', prob: 'Low', cons: 'Medium', risk: 'LOW', note: 'Low mean FAKE score with moderate variance' },
  { id: 'R3', prob: 'Low', cons: 'Low', risk: 'MODERATE', note: 'Low mean, but strong frame disagreement reduces confidence' },
  { id: 'R4', prob: 'Medium', cons: 'High', risk: 'MODERATE', note: 'Consistent borderline FAKE signal' },
  { id: 'R5', prob: 'Medium', cons: 'Medium', risk: 'MODERATE', note: 'Borderline signal with moderate frame variance' },
  { id: 'R6', prob: 'Medium', cons: 'Low', risk: 'MODERATE', note: 'Uncertain borderline signal with high disagreement' },
  { id: 'R7', prob: 'High', cons: 'High', risk: 'HIGH', note: 'Consistent high FAKE signal across frames' },
  { id: 'R8', prob: 'High', cons: 'Medium', risk: 'HIGH', note: 'Strong FAKE signal with moderate consistency' },
  { id: 'R9', prob: 'High', cons: 'Low', risk: 'MODERATE', note: 'High mean tempered by strong frame disagreement' },
];

export function MethodologySection() {
  return (
    <section id="methodology" className="section">
      <div className="container">
        <p className="eyebrow">03 // TECHNOLOGY & METHODOLOGY</p>
        <h2 className="section-title">Neural scoring meets transparent fuzzy rules</h2>
        <p className="section-lead">
          MobileNetV2 provides a binary frame probability (<span className="mono">P(FAKE)</span>).
          The Mamdani fuzzy engine transforms mean probability and standard deviation
          (<span className="mono">consistency = 1 - std / 0.5</span>) via centroid defuzzification
          into an interpretable 0–100 risk indicator.
        </p>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Rule</th>
                <th>Mean P(FAKE)</th>
                <th>Consistency</th>
                <th>Risk Output</th>
                <th>Forensic Rationale</th>
              </tr>
            </thead>
            <tbody>
              {FUZZY_RULES.map((r) => (
                <tr key={r.id}>
                  <td className="mono">{r.id}</td>
                  <td>{r.prob}</td>
                  <td>{r.cons}</td>
                  <td>
                    <span className={`badge ${r.risk}`}>{r.risk}</span>
                  </td>
                  <td style={{ color: 'var(--text-muted)' }}>{r.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
