import { CheckCircle2, FileVideo, Loader2, UploadCloud } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { AnalysisResponse, HealthResponse } from '../types/analysis';
import { ResultsPanel } from './ResultsPanel';

interface AnalysisWorkspaceProps {
  health: HealthResponse | null;
}

const ACCEPTED_EXTS = ['.mp4', '.mov', '.avi', '.mkv', '.webm'];

export function AnalysisWorkspace({ health }: AnalysisWorkspaceProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [uploadPct, setUploadPct] = useState<number>(0);
  const [stageIndex, setStageIndex] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResponse | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const maxSizeMb = health?.limits.max_file_size_mb ?? 200;
  const maxDurSec = health?.limits.max_duration_seconds ?? 300;
  const sampleCount = health?.limits.sample_frames ?? 5;

  const handleFileSelected = (file: File | null) => {
    if (!file) return;
    setErrorMsg(null);
    setResult(null);
    setUploadPct(0);

    const ext = file.name.includes('.') ? `.${file.name.split('.').pop()?.toLowerCase()}` : '';
    if (!ACCEPTED_EXTS.includes(ext)) {
      setSelectedFile(null);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
      setStageIndex(0);
      setErrorMsg(`Unsupported file format '${ext || 'unknown'}'. Accepted: MP4, MOV, AVI, MKV, WEBM.`);
      return;
    }

    if (file.size === 0) {
      setSelectedFile(null);
      setErrorMsg('The selected file is empty (0 bytes).');
      return;
    }

    if (file.size > maxSizeMb * 1024 * 1024) {
      setSelectedFile(null);
      setErrorMsg(`File exceeds the ${maxSizeMb} MB upload limit.`);
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setStageIndex(1);
  };

  const runAnalysis = () => {
    if (!selectedFile || isAnalyzing) return;
    setIsAnalyzing(true);
    setErrorMsg(null);
    setResult(null);
    setUploadPct(0);
    setStageIndex(1);

    const formData = new FormData();
    formData.append('file', selectedFile);

    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/analyze', true);

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        const pct = Math.round((ev.loaded / ev.total) * 100);
        setUploadPct(pct);
        if (pct >= 100) {
          setStageIndex(2); // Upload received by backend; backend now normalizes + infers
        }
      }
    };

    xhr.onload = () => {
      setIsAnalyzing(false);
      try {
        const payload = JSON.parse(xhr.responseText || '{}');
        if (xhr.status >= 200 && xhr.status < 300) {
          setStageIndex(6);
          setResult(payload as AnalysisResponse);
        } else {
          setStageIndex(0);
          setErrorMsg(payload.detail || `Analysis rejected (HTTP ${xhr.status}).`);
        }
      } catch {
        setStageIndex(0);
        setErrorMsg(`Unexpected server response (HTTP ${xhr.status}).`);
      }
    };

    xhr.onerror = () => {
      setIsAnalyzing(false);
      setStageIndex(0);
      setErrorMsg('Could not reach the VERITAS backend API. Ensure FastAPI is running on port 8000.');
    };

    xhr.send(formData);
  };

  const pipelineStages = [
    { id: 1, label: '1. Video selected & prechecked' },
    { id: 2, label: `2. Upload transferred (${uploadPct}%)` },
    { id: 3, label: '3. Video validated & normalized (H.264 MP4)' },
    { id: 4, label: `4. ${sampleCount} frames extracted (224×224 RGB)` },
    { id: 5, label: '5. MobileNetV2 inference completed' },
    { id: 6, label: '6. Mamdani fuzzy assessment completed' },
  ];

  return (
    <section id="workspace" className="section">
      <div className="container">
        <p className="eyebrow">04 // ANALYSIS WORKSPACE</p>
        <h2 className="section-title">Inspect a video clip</h2>
        <p className="section-lead">
          Videos are automatically normalized before sampling {sampleCount} evenly spaced
          frames. Both original and normalized temporary files are deleted immediately
          after processing.
        </p>

        <div className="limits-row">
          <div className="limit-chip">
            <span className="label">Formats</span>
            <span className="val mono">MP4, MOV, AVI, MKV, WEBM</span>
          </div>
          <div className="limit-chip">
            <span className="label">Max File Size</span>
            <span className="val mono">{maxSizeMb} MB</span>
          </div>
          <div className="limit-chip">
            <span className="label">Max Duration</span>
            <span className="val mono">{Math.round(maxDurSec / 60)} minutes ({maxDurSec}s)</span>
          </div>
          <div className="limit-chip">
            <span className="label">Model Input</span>
            <span className="val mono">{sampleCount} × 224×224 RGB</span>
          </div>
        </div>

        <div className="workspace-grid">
          {/* Left: Dropzone + Video Preview */}
          <div>
            <div
              className={`dropzone ${dragging ? 'dragging' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                handleFileSelected(e.dataTransfer.files?.[0] ?? null);
              }}
              onClick={() => inputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click();
              }}
            >
              <UploadCloud size={32} color="var(--accent)" style={{ marginBottom: '0.75rem' }} />
              <div style={{ fontWeight: 600, marginBottom: '0.35rem' }}>
                Drop a video clip here or click to browse
              </div>
              <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                MP4 · MOV · AVI · MKV · WEBM (max {maxSizeMb} MB, {maxDurSec}s)
              </div>
              <input
                ref={inputRef}
                type="file"
                accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
                style={{ display: 'none' }}
                onChange={(e) => handleFileSelected(e.target.files?.[0] ?? null)}
              />
            </div>

            {selectedFile && (
              <div className="card" style={{ marginTop: '1rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', marginBottom: '0.75rem' }}>
                  <FileVideo size={18} color="var(--accent)" />
                  <strong style={{ wordBreak: 'break-all' }}>{selectedFile.name}</strong>
                </div>
                <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginBottom: '0.75rem' }}>
                  Size: {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · Type: {selectedFile.type || 'video container'}
                </div>
                {previewUrl && (
                  <video
                    src={previewUrl}
                    controls
                    style={{ width: '100%', maxHeight: '260px', borderRadius: '6px', background: '#000' }}
                  />
                )}
              </div>
            )}
          </div>

          {/* Right: Action + Real Pipeline Status */}
          <div className="card">
            <h3 style={{ margin: '0 0 0.75rem 0', fontSize: '1.05rem' }}>Pipeline Execution</h3>
            <button
              type="button"
              className="primary-cta"
              disabled={!selectedFile || isAnalyzing}
              onClick={runAnalysis}
              style={{
                width: '100%',
                justifyContent: 'center',
                opacity: !selectedFile || isAnalyzing ? 0.55 : 1,
                cursor: !selectedFile || isAnalyzing ? 'not-allowed' : 'pointer',
              }}
            >
              {isAnalyzing ? (
                <>
                  <Loader2 size={16} className="spin" /> Running Forensics Pipeline...
                </>
              ) : (
                'Run Deepfake & Fuzzy Analysis'
              )}
            </button>

            <ul className="stage-list" aria-live="polite">
              {pipelineStages.map((s) => {
                const isDone = stageIndex >= s.id && (!isAnalyzing || s.id < 2 || (s.id === 2 && uploadPct >= 100));
                const isActive = isAnalyzing && s.id >= 2 && stageIndex === 2;
                return (
                  <li
                    key={s.id}
                    className={`stage-item ${isDone ? 'done' : isActive ? 'active' : ''}`}
                  >
                    <CheckCircle2
                      size={14}
                      color={isDone ? 'var(--accent)' : 'var(--text-muted)'}
                    />
                    <span>{s.label}</span>
                  </li>
                );
              })}
            </ul>

            {errorMsg && (
              <div className="alert-error" style={{ marginTop: '1rem' }} role="alert">
                <strong className="mono" style={{ fontSize: '0.76rem', display: 'block' }}>
                  ANALYSIS STOPPED
                </strong>
                <span style={{ fontSize: '0.88rem' }}>{errorMsg}</span>
              </div>
            )}
          </div>
        </div>

        {result && <ResultsPanel result={result} />}
      </div>
    </section>
  );
}
