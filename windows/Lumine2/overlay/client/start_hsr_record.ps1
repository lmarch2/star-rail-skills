param([string]$Tag)
if (!$Tag) { $Tag = Read-Host "Choose main_story, divergent_universe, overworld_chest, currency_war, chess, other, or calibrate" }
$recorder = Join-Path $PSScriptRoot hsr_recorder.py
$python = Join-Path $PSScriptRoot .venv/Scripts/python.exe
if ($Tag -eq "calibrate") { & $python $recorder --calibrate } else { & $python $recorder --tag $Tag }
exit $LASTEXITCODE
