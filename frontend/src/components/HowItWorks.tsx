import { motion } from 'framer-motion';
import { ArrowUpRight } from 'lucide-react';
import { GlitchText } from './GlitchText';

const GITHUB_REPO_URL = 'https://github.com/shivkumar077/veritas-deepfake-detection';

const STEPS = [
  {
    num: '01 · VALIDATE & NORMALIZE',
    title: 'Prepare the Video',
    body: 'Checks file size and duration, fixes orientation metadata, and converts MP4, MOV, AVI, MKV, or WEBM clips into a standard format.',
  },
  {
    num: '02 · FRAME SAMPLING',
    title: 'Extract 5 Key Frames',
    body: 'Pulls 5 evenly spaced 224×224 RGB frames across the timeline without loading the entire video into memory.',
  },
  {
    num: '03 · VISUAL ANALYSIS',
    title: 'MobileNetV2 Inspection',
    body: 'Evaluates each sampled frame with our neural network to estimate the likelihood of facial manipulation.',
  },
  {
    num: '04 · FUZZY SCORING',
    title: 'Combine Into Risk Score',
    body: 'Blends average frame probability and prediction consistency through fuzzy rules to produce a 0–100 risk rating.',
  },
];

export function HowItWorks() {
  return (
    <section id="how-it-works" className="lab-section">
      <div className="lab-container how-stage">
        <div className="lab-title-wrap">
          <GlitchText
            as="h2"
            text="How It Works"
            variant="section"
            className="lab-title"
          />
        </div>
        <p className="how-lead">
          VERITAS inspects a video in four lightweight steps — normalizing the clip, sampling key
          frames, scoring each frame, and combining the signals into a single risk assessment.
        </p>

        <div className="how-grid">
          {STEPS.map((step, idx) => (
            <motion.article
              key={step.num}
              className="how-card"
              initial={{ opacity: 0, y: 18 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, amount: 0.2 }}
              transition={{ duration: 0.38, delay: idx * 0.06 }}
            >
              <span className="how-step mono">{step.num}</span>
              <h3 className="how-card-title">{step.title}</h3>
              <p className="how-card-body">{step.body}</p>
            </motion.article>
          ))}

          <motion.a
            href={GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="how-card how-card-centered how-card-link"
            initial={{ opacity: 0, y: 18 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.2 }}
            transition={{ duration: 0.38, delay: 0.24 }}
          >
            <div className="how-card-top">
              <span className="how-step mono">05 · SOURCE CODE</span>
              <ArrowUpRight size={16} className="how-link-icon" aria-hidden="true" />
            </div>
            <h3 className="how-card-title">Explore the GitHub Repository</h3>
            <p className="how-card-body">
              Inspect the full MobileNetV2 pipeline, fuzzy risk engine, and source code on GitHub.
            </p>
            <span className="how-repo-url mono">github.com/shivkumar077/veritas-deepfake-detection</span>
          </motion.a>
        </div>
      </div>
    </section>
  );
}
