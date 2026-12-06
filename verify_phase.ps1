# Quick Phase Verification Script (Windows PowerShell)
# Usage: .\verify_phase.ps1

Write-Host "=== 1. Checking for Forbidden Libraries ===" -ForegroundColor Cyan
$forbiddenPattern = "networkx|rank_bm25|langchain|llama_index|sklearn|scikit-learn|deap"
$hits = Get-ChildItem -Recurse -Include *.py,requirements.txt -Exclude verify_phase.* |
    Where-Object { $_.FullName -notmatch "\\(\.venv|venv|__pycache__|\.git)\\" } |
    Select-String -Pattern $forbiddenPattern -CaseSensitive:$false

if ($hits) {
    Write-Host "[FAIL] Forbidden libraries found!" -ForegroundColor Red
    $hits | ForEach-Object { Write-Host $_.ToString() -ForegroundColor Red }
    exit 1
} else {
    Write-Host "[PASS] Zero forbidden libraries found." -ForegroundColor Green
}

Write-Host "`n=== 2. Checking UI for External CDN / HTTP Asset Links ===" -ForegroundColor Cyan
if (Test-Path "ui") {
    $cdnHits = Get-ChildItem -Path "ui" -Recurse -Include *.html,*.css,*.js |
        Select-String -Pattern "(src|href|url)\s*[=(]\s*['""]?https?://"
    if ($cdnHits) {
        Write-Host "[FAIL] External CDN/HTTP links found in ui/!" -ForegroundColor Red
        $cdnHits | ForEach-Object { Write-Host $_.ToString() -ForegroundColor Red }
        exit 1
    } else {
        Write-Host "[PASS] Zero CDN links in ui/." -ForegroundColor Green
    }
} else {
    Write-Host "[SKIP] ui/ not created yet (expected before Phase 4)." -ForegroundColor Yellow
}

Write-Host "`n=== 3. Running pytest ===" -ForegroundColor Cyan
if (Test-Path ".venv\Scripts\python.exe") {
    $PY = ".venv\Scripts\python.exe"
} elseif (Test-Path ".venv/bin/python") {
    $PY = ".venv/bin/python"
} else {
    $PY = "python"
}
& $PY -m pytest -v
if ($LASTEXITCODE -ne 0) {
    Write-Host "[FAIL] pytest failed!" -ForegroundColor Red
    exit $LASTEXITCODE
} else {
    Write-Host "[PASS] All tests passed!" -ForegroundColor Green
}
