param(
    [string]$Engine = ".\build\chess_engine.exe"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $Engine)) {
    throw "Engine binary not found at: $Engine"
}

$tests = @(
    @{
        Name     = "startpos"
        Fen      = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        Depth    = 5
        Expected = 4865609
    },
    @{
        Name     = "Kiwipete"
        Fen      = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -"
        Depth    = 4
        Expected = 4085603
    },
    @{
        Name     = "position 3"
        Fen      = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - -"
        Depth    = 5
        Expected = 674624
    }
)

$verifyTests = @(
    @{
        Name     = "startpos (verify)"
        Fen      = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        Depth    = 3
        Expected = 8902
    },
    @{
        Name     = "Kiwipete (verify)"
        Fen      = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -"
        Depth    = 3
        Expected = 97862
    },
    @{
        Name     = "position 3 (verify)"
        Fen      = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - -"
        Depth    = 3
        Expected = 2812
    }
)

$allPassed = $true

Write-Host "=== Perft Acceptance Tests ==="
foreach ($t in $tests) {
    $output = & $Engine perft $t.Depth $t.Fen
    $joined = ($output -join "`n")
    if ($joined -match "Nodes:\s*(\d+)") {
        $nodes = [int64]$matches[1]
    } else {
        throw "Could not parse node count for $($t.Name):`n$joined"
    }
    $timeLine = ($output | Where-Object { $_ -like "Time:*" })
    $npsLine  = ($output | Where-Object { $_ -like "NPS:*" })
    if ($nodes -eq $t.Expected) {
        Write-Host "[PASS] $($t.Name) perft $($t.Depth) = $nodes ($timeLine, $npsLine)" -ForegroundColor Green
    } else {
        Write-Host "[FAIL] $($t.Name) perft $($t.Depth): got $nodes, expected $($t.Expected)" -ForegroundColor Red
        $allPassed = $false
    }
}

Write-Host ""
Write-Host "=== Incremental Zobrist & Unmake Verification ==="
foreach ($t in $verifyTests) {
    $output = & $Engine perft --verify $t.Depth $t.Fen
    $joined = ($output -join "`n")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $($t.Name):`n$joined" -ForegroundColor Red
        $allPassed = $false
        continue
    }
    if ($joined -match "Nodes:\s*(\d+)") {
        $nodes = [int64]$matches[1]
    } else {
        throw "Could not parse node count for $($t.Name):`n$joined"
    }
    if ($nodes -eq $t.Expected) {
        Write-Host "[PASS] $($t.Name) perft $($t.Depth) = $nodes (Zobrist + FEN round-trip OK)" -ForegroundColor Green
    } else {
        Write-Host "[FAIL] $($t.Name) perft $($t.Depth): got $nodes, expected $($t.Expected)" -ForegroundColor Red
        $allPassed = $false
    }
}

if (-not $allPassed) {
    exit 1
}
Write-Host ""
Write-Host "All tests passed." -ForegroundColor Green
