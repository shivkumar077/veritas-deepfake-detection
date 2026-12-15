import { CheckCircle2, Eye, FileVideo, Loader2, RotateCcw, UploadCloud } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { AnalysisResponse } from '../types/analysis';
import { GlitchText } from './GlitchText';
import { ResultsPanel } from './ResultsPanel';

const ACCEPTED_EXTS = ['.mp4', '.mov', '.avi', '.mkv', '.webm'];
const MAX_SIZE_MB = 200;
const MAX_DURATION_SEC = 300;
const SAMPLE_FRAMES = 5;

type WorkspacePhase = 'idle' | 'analyzing' | 'done' | 'results';

export function AnalysisWorkspace() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [phase, setPhase] = useState<WorkspacePhase>('idle');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const [uploadPct, setUploadPct] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResponse | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleClear = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setSelectedFile(null);
    setResult(null);
    setErrorMsg(null);
    setUploadPct(0);
    setPhase('idle');
    if (inputRef.current) {
      inputRef.current.value = '';
    }
  };

  const handleFileSelected = (file: File | null) => {
    if (!file) return;
    setErrorMsg(null);
    setResult(null);
    setUploadPct(0);
    setPhase('idle');

    const ext = file.name.includes('.') ? `.${file.name.split('.').pop()?.toLowerCase()}` : '';
    if (!ACCEPTED_EXTS.includes(ext)) {
      setSelectedFile(null);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
      setErrorMsg(`Unsupported format '${ext || 'unknown'}'. Accepted: MP4, MOV, AVI, MKV, WEBM.`);
      return;
    }

    if (file.size === 0) {
      setSelectedFile(null);
      setErrorMsg('The selected file is empty (0 bytes).');
      return;
    }

    if (file.size > MAX_SIZE_MB * 1024 * 1024) {
      setSelectedFile(null);
      setErrorMsg(`File exceeds the ${MAX_SIZE_MB} MB upload limit.`);
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const runAnalysis = () => {
    if (!selectedFile || phase === 'analyzing') return;
    setPhase('analyzing');
    setErrorMsg(null);
    setResult(null);
    setUploadPct(0);

    const formData = new FormData();
    formData.append('file', selectedFile);

    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/analyze', true);

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        setUploadPct(Math.round((ev.loaded / ev.total) * 100));
      }
    };

    xhr.onload = () => {
      try {
        const payload = JSON.parse(xhr.responseText || '{}');
        if (xhr.status >= 200 && xhr.status < 300) {
          setResult(payload as AnalysisResponse);
          setPhase('done');
        } else {
          setPhase('idle');
          setErrorMsg(payload.detail || `Analysis rejected (HTTP ${xhr.status}).`);
        }
      } catch {
        setPhase('idle');
        setErrorMsg(`Unexpected server response (HTTP ${xhr.status}).`);
      }
    };

    xhr.onerror = () => {
      setPhase('idle');
      setErrorMsg('Could not reach the VERITAS backend API.');
    };

    xhr.send(formData);
  };

  return (
    <section id="workspace" className="lab-section">
      <div className="lab-container workspace-stage">
        <div className="lab-title-wrap">
          <GlitchText
            as="h2"
            text="Submit a video clip for inspection"
            variant="section"
            className="lab-title"
          />
        </div>

        {/* Frosted Apple-style glass metadata pills */}
        <div className="glass-pills-row">
          <div className="glass-pill">
            <span className="label">Format</span>
            <span className="val mono">MP4 · MOV · AVI · MKV · WEBM</span>
          </div>
          <div className="glass-pill">
            <span className="label">Max Size</span>
            <span className="val mono">{MAX_SIZE_MB} MB</span>
          </div>
          <div className="glass-pill">
            <span className="label">Max Duration</span>
            <span className="val mono">{Math.round(MAX_DURATION_SEC / 60)} min</span>
          </div>
          <div className="glass-pill">
            <span className="label">Model Input</span>
            <span className="val mono">{SAMPLE_FRAMES} × 224×224 RGB</span>
          </div>
        </div>

        {/* Phase 1: Idle Dropzone (hidden once a video is selected) */}
        {phase === 'idle' && !selectedFile && (
          <div
            className={`glass-dropzone ${dragging ? 'dragging' : ''}`}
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
            <UploadCloud size={38} color="#8ce6f2" strokeWidth={1.6} style={{ marginBottom: '0.9rem' }} />
            <div className="dropzone-heading">Drop your video here</div>
            <div className="dropzone-sub mono">
              or click to browse · automatically normalized before analysis
            </div>
          </div>
        )}

        {/* Selected Video Preview Card + Analyze / Clear */}
        {phase === 'idle' && selectedFile && (
          <div className="glass-selected-card">
            <div className="selected-file-meta">
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', minWidth: 0 }}>
                <FileVideo size={18} color="#8ce6f2" style={{ flexShrink: 0 }} />
                <span className="selected-filename">{selectedFile.name}</span>
              </div>
              <span className="mono" style={{ fontSize: '0.76rem', color: '#a5a29c' }}>
                {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
              </span>
            </div>

            {previewUrl && (
              <video
                src={previewUrl}
                controls
                style={{ width: '100%', maxHeight: '300px', borderRadius: '10px', background: '#000', marginBottom: '1rem' }}
              />
            )}

            <div className="glass-actions-row">
              <button type="button" className="glass-cta" onClick={runAnalysis}>
                Analyze Video
              </button>
              <button type="button" className="glass-cta-secondary" onClick={handleClear}>
                <RotateCcw size={15} /> Clear
              </button>
            </div>
          </div>
        )}

        {/* Phase 2: Analyzing State (replaces dropzone with animated scanning card) */}
        {phase === 'analyzing' && (
          <div className="glass-dropzone scanning" aria-live="polite">
            <span className="dropzone-scan-beam" aria-hidden="true" />
            <Loader2 size={40} color="#8ce6f2" className="lab-spin" style={{ marginBottom: '1rem' }} />
            <div className="dropzone-heading">Analyzing video...</div>
            <div className="dropzone-sub mono">
              {uploadPct < 100
                ? `Transferring upload (${uploadPct}%)`
                : 'Normalizing container · sampling 5 frames · running MobileNetV2 & fuzzy risk'}
            </div>
          </div>
        )}

        {/* Phase 3: Big "Analysis Done" Screen before revealing results */}
        {phase === 'done' && result && (
          <div className="glass-done-card" role="status">
            <CheckCircle2 size={42} color="#6ee7b7" strokeWidth={1.6} style={{ marginBottom: '0.85rem' }} />
            <div className="dropzone-heading">Analysis Done</div>
            <p className="done-note">
              <strong style={{ display: 'block', letterSpacing: '0.04em' }}>
                THE MODEL IS DOG SHIT AS OF NOW 🫡
              </strong>
              we are working to fix the results.
            </p>
            <div className="glass-actions-row" style={{ maxWidth: '420px', margin: '0 auto' }}>
              <button
                type="button"
                className="glass-cta"
                onClick={() => setPhase('results')}
              >
                <Eye size={16} /> Click to See Analysis
              </button>
              <button type="button" className="glass-cta-secondary" onClick={handleClear}>
                <RotateCcw size={15} /> Clear
              </button>
            </div>
          </div>
        )}

        {/* Phase 4: Results View + Clear button to return to Dropzone */}
        {phase === 'results' && result && (
          <div>
            <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: '0.5rem' }}>
              <button type="button" className="glass-cta-secondary" onClick={handleClear}>
                <RotateCcw size={15} /> Clear &amp; Upload Another Video
              </button>
            </div>
            <ResultsPanel result={result} />
          </div>
        )}

        <input
          ref={inputRef}
          type="file"
          accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
          style={{ display: 'none' }}
          onChange={(e) => handleFileSelected(e.target.files?.[0] ?? null)}
        />

        {errorMsg && (
          <div className="lab-alert-error" style={{ marginTop: '1.25rem' }} role="alert">
            <strong className="mono" style={{ fontSize: '0.74rem', display: 'block' }}>
              ANALYSIS STOPPED
            </strong>
            <span style={{ fontSize: '0.88rem' }}>{errorMsg}</span>
          </div>
        )}
      </div>
    </section>
  );
}
