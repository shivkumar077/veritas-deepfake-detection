import { FileVideo, Loader2, UploadCloud } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { AnalysisResponse } from '../types/analysis';
import { ResultsPanel } from './ResultsPanel';

const ACCEPTED_EXTS = ['.mp4', '.mov', '.avi', '.mkv', '.webm'];
const MAX_SIZE_MB = 200;
const MAX_DURATION_SEC = 300;
const SAMPLE_FRAMES = 5;

export function AnalysisWorkspace() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [uploadPct, setUploadPct] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResponse | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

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
    if (!selectedFile || isAnalyzing) return;
    setIsAnalyzing(true);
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
      setIsAnalyzing(false);
      try {
        const payload = JSON.parse(xhr.responseText || '{}');
        if (xhr.status >= 200 && xhr.status < 300) {
          setResult(payload as AnalysisResponse);
        } else {
          setErrorMsg(payload.detail || `Analysis rejected (HTTP ${xhr.status}).`);
        }
      } catch {
        setErrorMsg(`Unexpected server response (HTTP ${xhr.status}).`);
      }
    };

    xhr.onerror = () => {
      setIsAnalyzing(false);
      setErrorMsg('Could not reach the VERITAS backend API.');
    };

    xhr.send(formData);
  };

  return (
    <section id="workspace" className="lab-section">
      <div className="lab-container workspace-stage">
        <h2 className="lab-title">Submit a video clip for inspection</h2>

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

        {/* Big Frosted-Glass Dropzone */}
        <div
          className={`glass-dropzone ${dragging ? 'dragging' : ''} ${isAnalyzing ? 'scanning' : ''}`}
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
          {isAnalyzing && <span className="dropzone-scan-beam" aria-hidden="true" />}
          <UploadCloud size={38} color="#8ce6f2" strokeWidth={1.6} style={{ marginBottom: '0.9rem' }} />
          <div className="dropzone-heading">Drop your video here</div>
          <div className="dropzone-sub mono">
            or click to browse · automatically normalized before analysis
          </div>
          <input
            ref={inputRef}
            type="file"
            accept=".mp4,.mov,.avi,.mkv,.webm,video/*"
            style={{ display: 'none' }}
            onChange={(e) => handleFileSelected(e.target.files?.[0] ?? null)}
          />
        </div>

        {/* Selected Video Glass Card + Single Action Button */}
        {selectedFile && (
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

            <button
              type="button"
              className="glass-cta"
              disabled={isAnalyzing}
              onClick={runAnalysis}
            >
              {isAnalyzing ? (
                <>
                  <Loader2 size={16} className="lab-spin" />
                  {uploadPct < 100
                    ? `Uploading (${uploadPct}%)...`
                    : 'Normalizing & Analyzing Video...'}
                </>
              ) : (
                'Analyze Video'
              )}
            </button>
          </div>
        )}

        {errorMsg && (
          <div className="lab-alert-error" style={{ marginTop: '1.25rem' }} role="alert">
            <strong className="mono" style={{ fontSize: '0.74rem', display: 'block' }}>
              ANALYSIS STOPPED
            </strong>
            <span style={{ fontSize: '0.88rem' }}>{errorMsg}</span>
          </div>
        )}

        {result && <ResultsPanel result={result} />}
      </div>
    </section>
  );
}
