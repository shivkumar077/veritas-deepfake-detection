export type ThemeMode = 'dark' | 'light';

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_name: string | null;
  model_error: string | null;
  limits: {
    max_file_size_mb: number;
    max_duration_seconds: number;
    max_decoded_width: number;
    max_decoded_height: number;
    allowed_extensions: string[];
    sample_frames: number;
  };
}

export interface FrameResult {
  frame_index: number;
  source_frame_number: number;
  timestamp_seconds: number;
  fake_probability: number;
}

export interface FuzzyRuleActivation {
  rule_id: string;
  description: string;
  antecedent_prob: string;
  antecedent_consistency: string;
  consequent_risk: string;
  strength: number;
}

export interface AnalysisResponse {
  filename: string;
  normalization: {
    original_format: string;
    original_size_bytes: number;
    normalized_size_bytes: number;
    original_width: number;
    original_height: number;
    original_orientation: string;
    normalized_width: number;
    normalized_height: number;
    normalized_orientation: string;
    rotation_degrees: number;
    duration_seconds: number;
    fps: number;
    codec_in: string;
    normalized_codec: string;
  };
  frames_analysed: number;
  frame_results: FrameResult[];
  mean_fake_probability: number;
  median_fake_probability: number;
  std_fake_probability: number;
  model_classification: 'REAL' | 'FAKE';
  model_label_id: number;
  classification_threshold: number;
  fuzzy: {
    risk_score: number;
    risk_category: 'LOW' | 'MODERATE' | 'HIGH';
    consistency_score: number;
    prob_memberships: Record<string, number>;
    consistency_memberships: Record<string, number>;
    active_rules: FuzzyRuleActivation[];
    explanation: string;
  };
  summary_explanation: string;
  disclaimer: string;
}
