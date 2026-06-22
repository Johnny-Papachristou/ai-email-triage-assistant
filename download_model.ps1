# download_model.ps1
# Downloads an Ollama model at a fixed speed using curl.exe (built into Windows 10/11).
# Usage: .\download_model.ps1
# After it finishes, run: ollama pull qwen3:14b  (will complete in seconds)

$MODEL_PATH = "library/qwen3"
$TAG        = "14b"
$RATE_LIMIT = "6M"
$REGISTRY   = "https://registry.ollama.ai"
$BLOBS_DIR  = "$env:USERPROFILE\.ollama\models\blobs"

New-Item -ItemType Directory -Force -Path $BLOBS_DIR | Out-Null

# Step 1 — fetch the manifest (no auth required, Ollama registry is public)
Write-Host "Fetching manifest for ${MODEL_PATH}:${TAG}..." -ForegroundColor Cyan

$manifest = Invoke-RestMethod -Uri "$REGISTRY/v2/$MODEL_PATH/manifests/$TAG"

$allLayers = @($manifest.config) + $manifest.layers
Write-Host "Found $($allLayers.Count) blob(s)." -ForegroundColor Green

# Step 2 — download each blob with curl.exe --limit-rate
# Using an argument array avoids backtick continuation issues in PowerShell.
$index = 0
foreach ($layer in $allLayers) {
    $index++
    $digest   = $layer.digest
    $filename = $digest -replace ":", "-"
    $filepath = Join-Path $BLOBS_DIR $filename
    $sizeMB   = [math]::Round($layer.size / 1048576, 0)

    # Skip if already fully downloaded (checks file exists AND correct size)
    if ((Test-Path $filepath) -and ((Get-Item $filepath).Length -eq $layer.size)) {
        Write-Host "[$index/$($allLayers.Count)] Already complete: $filename" -ForegroundColor Green
        continue
    }

    Write-Host ""
    Write-Host "[$index/$($allLayers.Count)] $filename  ($sizeMB MB)  @ $RATE_LIMIT/s" -ForegroundColor Yellow

    $curlArgs = @(
        "--limit-rate", $RATE_LIMIT,
        "--continue-at", "-",
        "-L",
        "-o", $filepath,
        "$REGISTRY/v2/$MODEL_PATH/blobs/$digest"
    )

    & curl.exe @curlArgs

    if ($LASTEXITCODE -ne 0) {
        Write-Host "curl.exe failed (exit $LASTEXITCODE). Re-run the script to resume." -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
Write-Host "All blobs saved to: $BLOBS_DIR" -ForegroundColor Green
Write-Host "Run this to register the model: ollama pull qwen3:14b" -ForegroundColor Cyan
