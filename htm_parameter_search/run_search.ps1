$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = "C:\Users\ayebe\AppData\Local\Python\pythoncore-3.14-64\python.exe"
$vsEnvironment = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"
$configurations = @(
    @{ Name="baseline"; Clauses=20; Threshold=128; S=40; Alternatives=64 },
    @{ Name="more_clauses"; Clauses=40; Threshold=128; S=40; Alternatives=64 },
    @{ Name="lower_threshold"; Clauses=20; Threshold=64; S=40; Alternatives=64 },
    @{ Name="higher_threshold"; Clauses=20; Threshold=256; S=40; Alternatives=64 },
    @{ Name="lower_specificity"; Clauses=20; Threshold=128; S=20; Alternatives=64 },
    @{ Name="fewer_alternatives"; Clauses=20; Threshold=128; S=40; Alternatives=32 }
)
$summaryPath = Join-Path $PSScriptRoot "results.csv"
foreach ($configuration in $configurations) {
    $runDirectory = Join-Path $PSScriptRoot $configuration.Name
    New-Item -ItemType Directory -Force -Path $runDirectory | Out-Null
    $logPath = Join-Path $runDirectory "training.log"
    $commandText = 'call "{0}" -arch=amd64 && "{1}" -u "{2}\hierarchical_tm.py" --epochs 100 --seed 42 --append-negated --clauses {3} --threshold {4} --s {5} --alternatives {6} --results-csv "{7}"' -f $vsEnvironment, $pythonPath, $projectRoot, $configuration.Clauses, $configuration.Threshold, $configuration.S, $configuration.Alternatives, $summaryPath
    Push-Location $runDirectory
    try {
        $redirectedCommand = '(' + $commandText + ') > "' + $logPath + '" 2>&1'
        & $env:ComSpec /c $redirectedCommand
        $exitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($exitCode -ne 0) {
        Write-Output ("FAILED {0}, exit {1}. Log {2}" -f $configuration.Name, $exitCode, $logPath)
        continue
    }
    $row = Import-Csv $summaryPath | Select-Object -Last 1
    Write-Output ("COMPLETED {0}: best_epoch={1}, validation_macro_f1={2}, test_accuracy={3}, test_macro_f1={4}" -f $configuration.Name, $row.best_epoch, $row.validation_macro_f1, $row.test_accuracy, $row.test_macro_f1)
}
Write-Output "SEARCH FINISHED"
