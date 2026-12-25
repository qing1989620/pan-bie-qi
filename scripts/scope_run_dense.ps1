$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH='tmp/sr-official;tmp/fabric-source/experiments/src;tmp/fabric-source/src;src'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:HF_HUB_OFFLINE='1'
$py='python'
foreach ($step in @('scope_dsr_check','scope_verify_tiers','scope_fabric_trial','scope_expand','scope_replay','scope_upstream','scope_verify_dual','scope_ensemble','scope_paired_replay','scope_progress')){
    if ($step -eq "scope_upstream") {
        & $py -u scripts/scope_upstream.py fusion
        if ($LASTEXITCODE -ne 0) {throw "fusion failed"}
    }
    & $py -u "scripts/$step.py" dense
    if($LASTEXITCODE -ne 0){throw "$step failed"}
}
