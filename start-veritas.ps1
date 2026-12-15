<#
.SYNOPSIS
    Unified local launcher for VERITAS (FastAPI backend + React/Vite frontend).

.DESCRIPTION
    Starts the FastAPI backend on http://127.0.0.1:8000 and the Vite React
    frontend on http://localhost:5173, waits for both to become healthy,
    opens http://localhost:5173 in your default browser, and stops both child
    processes cleanly when you press Ctrl+C.

.PARAMETER NoBrowser
    Do not automatically open the browser after startup (useful for automated checks).

.PARAMETER AllowMissingModel
    Allow startup even if models\mobilenetv2_best.keras is not present locally.
#>
param(
    [switch]$NoBrowser,
    [switch]$AllowMissingModel
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$VenvUvicorn = Join-Path $ProjectRoot ".venv\Scripts\uvicorn.exe"
$FrontendDir = Join-Path $ProjectRoot "frontend"
$NodeModulesDir = Join-Path $FrontendDir "node_modules"
$ModelPath = Join-Path $ProjectRoot "models\mobilenetv2_best.keras"

$BackendHost = "127.0.0.1"
$BackendPort = 8000
$FrontendPort = 5173
$BackendHealthUrl = "http://${BackendHost}:${BackendPort}/api/health"
$FrontendUrl = "http://localhost:${FrontendPort}"

function Test-PortListening {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return ($null -ne $conn)
}

function Stop-ProcessTree {
    param([System.Diagnostics.Process]$Proc)
    if ($null -eq $Proc) { return }
    try {
        if (-not $Proc.HasExited) {
            & taskkill.exe /PID $Proc.Id /T /F *> $null
        }
    } catch {
        # Best-effort cleanup
    }
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  VERITAS — Unified Local Launcher" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Verify Python virtual environment
if (-not (Test-Path $VenvPython) -or -not (Test-Path $VenvUvicorn)) {
    Write-Host "[ERROR] Python virtual environment or uvicorn not found in .venv." -ForegroundColor Red
    Write-Host "Run these commands first:" -ForegroundColor Yellow
    Write-Host "  python -m venv .venv"
    Write-Host "  .\.venv\Scripts\activate"
    Write-Host "  pip install -r requirements.txt"
    exit 1
}

# 2. Verify frontend dependencies
if (-not (Test-Path $NodeModulesDir)) {
    Write-Host "[ERROR] Frontend dependencies are not installed (frontend\node_modules missing)." -ForegroundColor Red
    Write-Host "Run these commands first:" -ForegroundColor Yellow
    Write-Host "  cd frontend"
    Write-Host "  npm install"
    exit 1
}

# 3. Verify trained model checkpoint
if (-not (Test-Path $ModelPath)) {
    if ($AllowMissingModel) {
        Write-Host "[WARN] Model checkpoint not found at models\mobilenetv2_best.keras (continuing with -AllowMissingModel)." -ForegroundColor Yellow
    } else {
        Write-Host "[ERROR] Trained model checkpoint not found at models\mobilenetv2_best.keras." -ForegroundColor Red
        Write-Host "Place your trained checkpoint at models\mobilenetv2_best.keras or run:" -ForegroundColor Yellow
        Write-Host "  .\.venv\Scripts\python.exe -m src.training.train"
        exit 1
    }
}

$ApiProcess = $null
$UiProcess = $null
$ReuseApi = $false
$ReuseUi = $false

# 4. Check port availability safely (never kill unrelated processes)
if (Test-PortListening -Port $BackendPort) {
    try {
        $existingApi = Invoke-RestMethod -Uri $BackendHealthUrl -TimeoutSec 2
        if ($existingApi.status -eq "ok") {
            Write-Host "[INFO] Reusing existing VERITAS backend on ${BackendHost}:${BackendPort}." -ForegroundColor Yellow
            $ReuseApi = $true
        } else {
            Write-Host "[ERROR] Port $BackendPort is already in use by another service." -ForegroundColor Red
            exit 1
        }
    } catch {
        Write-Host "[ERROR] Port $BackendPort is already occupied by an unrelated process. Free port $BackendPort and retry." -ForegroundColor Red
        exit 1
    }
}

if (Test-PortListening -Port $FrontendPort) {
    try {
        $existingUi = Invoke-WebRequest -Uri $FrontendUrl -UseBasicParsing -TimeoutSec 2
        if ($existingUi.StatusCode -eq 200 -and $existingUi.Content -match "VERITAS") {
            Write-Host "[INFO] Reusing existing VERITAS frontend on $FrontendUrl." -ForegroundColor Yellow
            $ReuseUi = $true
        } else {
            Write-Host "[ERROR] Port $FrontendPort is already in use by another application." -ForegroundColor Red
            exit 1
        }
    } catch {
        Write-Host "[ERROR] Port $FrontendPort is already occupied by an unrelated process. Free port $FrontendPort and retry." -ForegroundColor Red
        exit 1
    }
}

try {
    # 5. Start FastAPI backend
    if (-not $ReuseApi) {
        Write-Host "[1/3] Starting FastAPI backend on http://${BackendHost}:${BackendPort} ..."
        $ApiProcess = Start-Process -FilePath $VenvUvicorn `
            -ArgumentList "src.api.main:app", "--host", $BackendHost, "--port", "$BackendPort" `
            -WorkingDirectory $ProjectRoot `
            -NoNewWindow -PassThru
    }

    # Wait for backend health
    $apiReady = $false
    for ($i = 0; $i -lt 45; $i++) {
        if ($ApiProcess -and $ApiProcess.HasExited) {
            throw "FastAPI backend exited unexpectedly with code $($ApiProcess.ExitCode)."
        }
        try {
            $resp = Invoke-RestMethod -Uri $BackendHealthUrl -TimeoutSec 2
            if ($resp.status -eq "ok") {
                $apiReady = $true
                break
            }
        } catch {}
        Start-Sleep -Seconds 1
    }
    if (-not $apiReady) {
        throw "FastAPI backend did not become healthy at $BackendHealthUrl within 45 seconds."
    }
    Write-Host "[OK] Backend healthy ($BackendHealthUrl)" -ForegroundColor Green

    # 6. Start Vite frontend
    if (-not $ReuseUi) {
        Write-Host "[2/3] Starting React + Vite frontend on $FrontendUrl ..."
        $UiProcess = Start-Process -FilePath "npm.cmd" `
            -ArgumentList "run", "dev", "--", "--port", "$FrontendPort", "--strictPort" `
            -WorkingDirectory $FrontendDir `
            -NoNewWindow -PassThru
    }

    # Wait for frontend + proxy health
    $uiReady = $false
    for ($i = 0; $i -lt 30; $i++) {
        if ($UiProcess -and $UiProcess.HasExited) {
            throw "Vite frontend exited unexpectedly with code $($UiProcess.ExitCode)."
        }
        try {
            $rFront = Invoke-WebRequest -Uri $FrontendUrl -UseBasicParsing -TimeoutSec 2
            $rProxy = Invoke-WebRequest -Uri "${FrontendUrl}/api/health" -UseBasicParsing -TimeoutSec 2
            if ($rFront.StatusCode -eq 200 -and $rProxy.StatusCode -eq 200) {
                $uiReady = $true
                break
            }
        } catch {}
        Start-Sleep -Seconds 1
    }
    if (-not $uiReady) {
        throw "Vite frontend or /api proxy did not become healthy at $FrontendUrl within 30 seconds."
    }
    Write-Host "[OK] Frontend + /api proxy healthy ($FrontendUrl)" -ForegroundColor Green

    # 7. Open browser
    if (-not $NoBrowser) {
        Write-Host "[3/3] Opening $FrontendUrl in your default browser..." -ForegroundColor Cyan
        Start-Process $FrontendUrl | Out-Null
    }

    Write-Host ""
    Write-Host "VERITAS is live at: $FrontendUrl" -ForegroundColor Green
    Write-Host "Backend API health: $BackendHealthUrl" -ForegroundColor DarkGray
    Write-Host "Press Ctrl+C to stop both services cleanly." -ForegroundColor Yellow

    # Keep launcher alive while child processes run
    while ($true) {
        if ($ApiProcess -and $ApiProcess.HasExited) {
            Write-Host "[ERROR] FastAPI backend stopped unexpectedly." -ForegroundColor Red
            break
        }
        if ($UiProcess -and $UiProcess.HasExited) {
            Write-Host "[ERROR] Vite frontend stopped unexpectedly." -ForegroundColor Red
            break
        }
        Start-Sleep -Milliseconds 500
    }
} finally {
    Write-Host "`n[STOP] Shutting down VERITAS services..." -ForegroundColor Yellow
    Stop-ProcessTree -Proc $UiProcess
    Stop-ProcessTree -Proc $ApiProcess
    Write-Host "[STOP] Clean shutdown complete." -ForegroundColor Green
}
