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
    <section id="workspace" className="lab-section">
      <div className="lab-container workspace-stage">
        <div className="lab-header">
          <div>
            <p className="lab-eyebrow">FORENSIC INTAKE // UPLOAD &amp; ANALYSIS</p>
            <h2 className="lab-title">Submit a video clip for inspection</h2>
          </div>
          <span className="lab-status-pill">
            <span
              className={`lab-status-dot ${health?.status === 'ok' && health?.model_loaded ? 'online' : 'offline'}`}
            />
            {health?.status === 'ok'
              ? health.model_loaded
                ? 'API + MobileNetV2 Ready'
                : 'Model Missing'
              : 'API Offline'}
          </span>
        </div>

        <p className="lab-lead">
          Videos are automatically normalized to H.264 MP4 before sampling {sampleCount} evenly
          spaced 224×224 RGB frames. Original and normalized temporary files are deleted
          immediately after analysis.
        </p>

        <div className="lab-limits-row">
          <div className="lab-limit-chip">
            <span className="label">Formats</span>
            <span className="val mono">MP4 · MOV · AVI · MKV · WEBM</span>
          </div>
          <div className="lab-limit-chip">
            <span className="label">Max Size</span>
            <span className="val mono">{maxSizeMb} MB</span>
          </div>
          <div className="lab-limit-chip">
            <span className="label">Max Duration</span>
            <span className="val mono">{Math.round(maxDurSec / 60)} min ({maxDurSec}s)</span>
          </div>
          <div className="lab-limit-chip">
            <span className="label">Model Input</span>
            <span className="val mono">{sampleCount} × 224×224 RGB</span>
          </div>
        </div>

        <div className="lab-grid">
          {/* Left: Corner-Bracketed Forensics Dropzone + Video Preview */}
          <div>
            <div
              className={`lab-dropzone ${dragging ? 'dragging' : ''} ${isAnalyzing ? 'scanning' : ''}`}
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
              <span className="bracket tl" aria-hidden="true" />
              <span className="bracket tr" aria-hidden="true" />
              <span className="bracket bl" aria-hidden="true" />
              <span className="bracket br" aria-hidden="true" />
              {isAnalyzing && <span className="dropzone-scan-beam" aria-hidden="true" />}

              <UploadCloud size={30} color="#6fdceb" style={{ marginBottom: '0.75rem' }} />
              <div style={{ fontWeight: 600, marginBottom: '0.35rem', color: '#e6dfd3' }}>
                Drop a video clip here or click to browse
              </div>
              <div className="mono" style={{ fontSize: '0.75rem', color: '#98938a' }}>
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
              <div className="lab-card" style={{ marginTop: '1rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', marginBottom: '0.5rem' }}>
                  <FileVideo size={17} color="#6fdceb" />
                  <strong style={{ wordBreak: 'break-all', color: '#e6dfd3' }}>{selectedFile.name}</strong>
                </div>
                <div className="mono" style={{ fontSize: '0.75rem', color: '#98938a', marginBottom: '0.75rem' }}>
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · {selectedFile.type || 'video container'}
                </div>
                {previewUrl && (
                  <video
                    src={previewUrl}
                    controls
                    style={{ width: '100%', maxHeight: '260px', borderRadius: '4px', background: '#000' }}
                  />
                )}
              </div>
            )}
          </div>

          {/* Right: Execution Button + Real Pipeline Stages */}
          <div className="lab-card">
            <h3 style={{ margin: '0 0 0.85rem 0', fontSize: '1rem', color: '#e6dfd3' }}>
              Pipeline Execution
            </h3>
            <button
              type="button"
              className="lab-cta"
              disabled={!selectedFile || isAnalyzing}
              onClick={runAnalysis}
            >
              {isAnalyzing ? (
                <>
                  <Loader2 size={16} className="lab-spin" /> Running Forensics Pipeline...
                </>
              ) : (
                'Run Deepfake & Fuzzy Analysis'
              )}
            </button>

            <ul className="lab-stage-list" aria-live="polite">
              {pipelineStages.map((s) => {
                const isDone =
                  stageIndex >= s.id &&
                  (!isAnalyzing || s.id < 2 || (s.id === 2 && uploadPct >= 100));
                const isActive = isAnalyzing && s.id >= 2 && stageIndex === 2;
                return (
                  <li
                    key={s.id}
                    className={`lab-stage-item ${isDone ? 'done' : isActive ? 'active' : ''}`}
                  >
                    <CheckCircle2
                      size={14}
                      color={isDone ? '#6fdceb' : isActive ? '#e62429' : '#65615a'}
                    />
                    <span>{s.label}</span>
                  </li>
                );
              })}
            </ul>

            {errorMsg && (
              <div className="lab-alert-error" style={{ marginTop: '1rem' }} role="alert">
                <strong className="mono" style={{ fontSize: '0.74rem', display: 'block' }}>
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
