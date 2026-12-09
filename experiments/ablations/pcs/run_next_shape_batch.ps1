param(
    [ValidateRange(1, 10000)][int]$Epochs = 80,
    [ValidateRange(1, 65536)][int]$BatchSize = 128,
    [ValidateSet("auto", "cpu", "cuda")][string]$Device = "auto",
    [int[]]$Seeds = @(42),
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "../../..")).ProviderPath
$data = Join-Path $repo "energy_elastic_pcs/random_offset_15000/scans.npz"
$trainer = Join-Path $repo "Method1/internal/train_next_shape.py"
if (-not (Test-Path -LiteralPath $data -PathType Leaf)) { throw "Missing dataset: $data" }
$null = Get-Command uv -ErrorAction Stop
$stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$root = Join-Path $repo "output/pcs_next_shape_batch_$stamp"
$null = New-Item -ItemType Directory -Path $root
$summary = Join-Path $root "summary.csv"

$cases = @(
    @{ Name = "transformer_6l_history"; Args = @("--model", "transformer", "--transformer-size", "1003") },
    @{ Name = "mlp_history"; Args = @("--model", "mlp") },
    @{ Name = "transformer_2l_history"; Args = @("--model", "transformer", "--transformer-size", "small") },
    @{ Name = "transformer_6l_commands"; Args = @("--model", "transformer", "--transformer-size", "1003", "--no-history") },
    @{ Name = "mlp_commands"; Args = @("--model", "mlp", "--no-history") }
)
$failures = 0
foreach ($seed in ($Seeds | Select-Object -Unique)) {
    foreach ($case in $cases) {
        $name = "$($case.Name)_seed$seed"
        $out = Join-Path $root $name
        $log = Join-Path $root "$name.log"
        $cliArgs = @("run", "--no-project", "--python", "3.12", "--with", "torch", "--with", "scipy",
                     "python", "-u", "-B", $trainer, "--data", $data, "--output", $out,
                     "--seed", "$seed", "--epochs", "$Epochs", "--batch-size", "$BatchSize",
                     "--device", $Device) + $case.Args
        if ($Smoke) { $cliArgs += "--smoke" }
        Write-Host "[START] $name"
        $oldPreference = $ErrorActionPreference
        try {
            # Windows PowerShell can wrap native stderr as non-terminating ErrorRecords.
            $ErrorActionPreference = "Continue"
            & uv @cliArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log
            $code = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $oldPreference
        }
        $reportPath = Join-Path $out "report.json"
        $status = "failed"
        $m = $null
        $report = $null
        $validation = $null
        if ($code -eq 0 -and (Test-Path -LiteralPath $reportPath -PathType Leaf)) {
            $report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
            $m = $report.models.PSObject.Properties | Select-Object -First 1 -ExpandProperty Value
            $validation = ($m.validation_mm | Measure-Object -Minimum).Minimum
            $status = "ok"
        } else {
            $failures++
            Write-Warning "$name failed (exit $code); see $log"
        }
        [pscustomobject]@{
            experiment = $case.Name
            seed = $seed
            status = $status
            device = $report.device
            test_pairs = $report.sample_counts.test
            best_epoch = $m.best_epoch
            validation_mm = $validation
            all_ten_mm = $m.test.all_ten.mean_mm
            middle_nine_mm = $m.test.middle_nine.mean_mm
            tip_mm = $m.test.tip.mean_mm
            all_ten_p90_mm = $m.test.all_ten.p90_mm
            parameters = $m.parameters
            elapsed_s = $m.elapsed_s
        } | Export-Csv -LiteralPath $summary -Append -NoTypeInformation -Encoding UTF8
    }
}
Write-Host "Summary: $summary"
if ($failures -gt 0) { throw "$failures experiment(s) failed; see summary and logs." }
