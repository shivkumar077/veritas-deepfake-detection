import { motion } from 'framer-motion';

const STEPS = [
  {
    num: '01 / NORMALIZE',
    title: 'Container & Orientation Check',
    body: 'Validates size (≤ 200 MB) and duration (≤ 300 s), corrects rotation metadata, and converts MP4/MOV/AVI/MKV/WEBM into a bounded H.264 MP4.',
  },
  {
    num: '02 / SAMPLE',
    title: '5 Evenly Spaced Frames',
    body: 'Streams 5 representative 224×224 RGB frames lazily without loading the full video into memory, preserving exact timestamps.',
  },
  {
    num: '03 / CLASSIFY',
    title: 'MobileNetV2 Inference',
    body: 'Passes RGB frames through the frozen ImageNet MobileNetV2 backbone and sigmoid head to produce per-frame P(FAKE) scores.',
  },
  {
    num: '04 / FUZZY RISK',
    title: 'Mamdani Risk Assessment',
    body: 'Combines mean P(FAKE) and inter-frame prediction consistency across 9 transparent fuzzy rules to output a 0–100 risk score.',
  },
];

export function HowItWorks() {
  return (
    <section id="how-it-works" className="section">
      <div className="container">
        <p className="eyebrow">02 // PIPELINE ARCHITECTURE</p>
        <h2 className="section-title">How VERITAS inspects a clip</h2>
        <p className="section-lead">
          Every stage is deterministic, bounded in memory, and cleans up all temporary
          artifacts immediately after analysis.
        </p>

        <div className="steps-grid">
          {STEPS.map((step, idx) => (
            <motion.article
              key={step.num}
              className="card"
              initial={{ opacity: 0, y: 16 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.2 }}
              transition={{ duration: 0.35, delay: idx * 0.06 }}
            >
              <span className="step-num">{step.num}</span>
              <h3 style={{ margin: '0 0 0.55rem 0', fontSize: '1.05rem' }}>{step.title}</h3>
              <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '0.9rem' }}>
                {step.body}
              </p>
            </motion.article>
          ))}
        </div>
      </div>
    </section>
  );
}
