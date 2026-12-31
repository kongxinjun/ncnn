# hunt on Windows: MSVC + Vulkan build of ncnn with the hunt probes, then layer sweeps per x86 ISA
# profile and on the NVIDIA GPU, the modelwriter round trip, optionally under the Vulkan
# validation layer. Called by win-bench suites/ncnn/hunt.ps1 (WB_SRC, WB_OUT, WB_JOBS, WB_CACHE,
# WB_ARG_*), or by hand from a VS developer prompt with those variables set.
#
# args (WB_ARG_<NAME>):
#   mode=sweep|mwround|all        default sweep
#   specs=llm,conv,misc,dispatch  spec files in hunt/specs (default all four)
#   only=<substr>[;<substr>]      only cases whose id contains one of them
#   isa=full,avx2,sse2            x86 profiles (NCNN_CPU_MASK, see hunt/patches/cpu_mask.patch);
#                                 full,avx512,avx2vnni,avx2,avx,sse2 are known
#   cpu=<configs>                 layersweep --cpu (default below), none to skip
#   gpu=<configs>                 layersweep --gpu, run once (with the first isa), none to skip
#   validation=0|core|sync|gpuav  run the gpu sweep under VK_LAYER_KHRONOS_validation
#   dump=<cfgs>                   write output signatures of these configs for tools/xdiff.py
#   seed=N  timeout=<s per probe process>  patch64=<base64 git diff applied to the source first>
#   restarts=N                    crash restarts per probe (default 3000)
#   poison=nan,rand               layersweep --poison (patches/poison_malloc.patch is always applied)
#   extra=<args>                  extra layersweep args, ';' separated (e.g. --tol-scale;2)
#   pairwise=1                    cpu configs per isa and gpu configs from tools/pairwise.py (all
#                                 pairs of isa x storage x packing x threads x algorithm x lightmode x
#                                 input feeding; gpu: storage x coopmat x subgroup x slm x lightmode x feeding)
#   mode=ctest tests=a,b          build and run these ncnn tests with only patch64 applied
#   env=K=V;K=V                   environment for the probes, e.g. NCNN_FAKE_NO_BF16_CM=1 (patches/gpu_caps.patch)
#   probe=vklife|llmdiff|netdiff  mode=probe runs hunt/probes/<probe> with probeargs=<args ';' separated>
#   mwargs=<args>                 extra mwround args, ';' separated (e.g. --tight;nan;--repeat;3)
#   prof=1                        build with NCNN_BENCHMARK=ON (gpu timestamps): layersweep --time
#                                 (extra=--time;50,7) and probe=vkprof need it
#   mode=vkpeak                   nihui/vkpeak at vkpeak_ref (default f37dab4c) built against this ncnn
#                                 source, run vkpeak_runs times (default 3) on the NVIDIA GPU with
#                                 nvidia-smi clocks / power / pstate logged every 500 ms;
#                                 vkpeak_scen=<scenario list> limits the scenarios
$ErrorActionPreference = 'Stop'
function Run { & $args[0] $args[1..($args.Count - 1)]; if ($LASTEXITCODE) { Write-Host "$($args[0]) failed ($LASTEXITCODE)"; exit $LASTEXITCODE } }
function Arg($name, $default) { $v = [Environment]::GetEnvironmentVariable("WB_ARG_$name"); if ($v) { $v } else { $default } }

$src = $env:WB_SRC
$out = $env:WB_OUT
$hunt = Join-Path $src 'hunt'
$build = Join-Path $src 'build-wb/hunt-msvc'
$raw = Join-Path $out 'raw'
New-Item -ItemType Directory -Force $raw | Out-Null

$mode = Arg 'MODE' 'sweep'
$specs = @((Arg 'SPECS' 'llm,conv,misc,dispatch') -split ',' | Where-Object { $_ } | ForEach-Object { Join-Path $hunt "specs/$_.spec" })
$isa = @((Arg 'ISA' 'full,avx2,sse2') -split ',' | Where-Object { $_ })
$cpu = Arg 'CPU' 'c32,c32p0,c32-t3,c32-t12,cbf16,cbf16p0,c16s'
$gpu = Arg 'GPU' 'g32,g16s,g16sa,g16sa-cm0,g32-cm0,g16sa-hint,g32-sg0,g16sa-shm0'
$only = @((Arg 'ONLY' '') -split ';' | Where-Object { $_ })
$validation = Arg 'VALIDATION' '0'
$dump = Arg 'DUMP' ''
$seed = Arg 'SEED' '1'
$timeout = [int](Arg 'TIMEOUT' '7200')
$poison = Arg 'POISON' ''
# crash restarts per probe process; known crashers (round 10 finding 3, #7327) can use up a few hundred
$maxRestarts = [int](Arg 'RESTARTS' '3000')
$extra = @((Arg 'EXTRA' '') -split ';' | Where-Object { $_ })
$pairCpu = @{}
if ((Arg 'PAIRWISE' '0') -ne '0') {
    foreach ($line in (& python (Join-Path $hunt 'tools/pairwise.py') cpu --isa ($isa -join ','))) { $kv = $line -split "`t"; $pairCpu[$kv[0]] = $kv[1] }
    if ($gpu -ne 'none') { $gpu = ((& python (Join-Path $hunt 'tools/pairwise.py') gpu) -split "`t")[1] }
    Write-Host "pairwise gpu configs: $gpu"
}
$mwextra = @((Arg 'MWARGS' '') -split ';' | Where-Object { $_ })
foreach ($kv in @((Arg 'ENV' '') -split ';' | Where-Object { $_ })) { $k, $v = $kv -split '=', 2; [Environment]::SetEnvironmentVariable($k, $v); Write-Host "env $k=$v" }

$profiles = [ordered]@{
    full     = ''
    avx512   = 'avx512vnni,avx512bf16,avx512fp16'
    avx2vnni = 'avx512'
    avx2     = 'avx512,avxvnni,avxneconvert'
    avx      = 'avx2'
    sse2     = 'avx'
}
foreach ($p in $isa) { if (-not $profiles.Contains($p)) { throw "unknown isa profile '$p' (have: $($profiles.Keys -join ', '))" } }

# ---------------------------------------------------------------- ctest
# mode=ctest tests=test_priorbox,test_interp: build those ncnn tests (MSVC + Vulkan) with only
# patch64 applied (no hunt patches) and run them; a run without patch64 is the master baseline
if ($mode -eq 'ctest') {
    $tests = @((Arg 'TESTS' 'test_priorbox') -split ',' | Where-Object { $_ })
    $cbuild = Join-Path $src 'build-wb/hunt-ctest'
    $touched = @()
    if ($env:WB_ARG_PATCH64) {
        $fp = Join-Path $out 'applied.patch'
        [IO.File]::WriteAllBytes($fp, [Convert]::FromBase64String($env:WB_ARG_PATCH64))
        git -C $src apply --ignore-whitespace --numstat $fp | ForEach-Object { $touched += ($_ -split "`t")[2] }
        git -C $src apply --ignore-whitespace $fp | Out-Host
        if ($LASTEXITCODE) { Write-Host 'patch64 does not apply'; exit 1 }
        Write-Host "applied patch64 to: $($touched -join ' ')"
    }
    $lines = @()
    try {
        Run cmake -S $src -B $cbuild -A x64 -DNCNN_VULKAN=ON -DNCNN_BUILD_TESTS=ON -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF
        Run cmake --build $cbuild --config Release --parallel $env:WB_JOBS --target @tests
        foreach ($t in $tests) {
            $exe = Join-Path $cbuild "tests/Release/$t.exe"
            $log = Join-Path $raw "$t.txt"
            $p = Start-Process -FilePath $exe -WorkingDirectory (Join-Path $cbuild 'tests') -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError (Join-Path $raw "$t.err.txt")
            $null = $p.Handle
            $rc = if ($p.WaitForExit($timeout * 1000)) { $p.ExitCode } else { $p.Kill(); 124 }
            $tag = if ($rc -eq 0) { 'ok' } else { 'FAIL' }
            $lines += "$tag`tctest`t$t`trc=$rc"
            Write-Host "$t rc=$rc"
            Get-Content (Join-Path $raw "$t.err.txt") -ErrorAction SilentlyContinue | Select-Object -First 40 | ForEach-Object { Write-Host "  $_" }
        }
    } finally {
        foreach ($f in $touched) { git -C $src checkout -- $f | Out-Host }
    }
    $f = Join-Path $raw 'msvc-ctest.txt'
    ($lines + @("DONE`tctest")) | Set-Content $f
    Run python (Join-Path $hunt 'tools/report.py') (Join-Path $out 'summary.md') (Join-Path $out 'hunt.xml') (Join-Path $hunt 'known.txt') "msvc-ctest=$f"
    exit 0
}

# ---------------------------------------------------------------- vkpeak
# only vkpeak.cpp and its CMakeLists are downloaded; the ncnn it builds is this source tree
# (a junction), so no submodule clone over the box's slow link
if ($mode -eq 'vkpeak') {
    $vref = Arg 'VKPEAK_REF' 'f37dab4c421781bf047face221dbaf6ae112a5e7'
    $vdir = Join-Path $env:WB_CACHE "vkpeak-$($vref.Substring(0, 8))"
    New-Item -ItemType Directory -Force $vdir | Out-Null
    foreach ($f in 'vkpeak.cpp', 'CMakeLists.txt') {
        $dst = Join-Path $vdir $f
        if (-not (Test-Path $dst)) {
            & curl.exe -fL --retry 3 --retry-all-errors --max-time 600 -o "$dst.part" "https://raw.githubusercontent.com/nihui/vkpeak/$vref/$f"
            if ($LASTEXITCODE) { Remove-Item "$dst.part" -ErrorAction SilentlyContinue; Write-Host "could not download vkpeak $f"; exit 1 }
            Move-Item "$dst.part" $dst
        }
    }
    $link = Join-Path $vdir 'ncnn'
    if (Test-Path $link) { (Get-Item $link).Delete() }
    New-Item -ItemType Junction -Path $link -Target $src | Out-Null
    $vbuild = Join-Path $src 'build-wb/vkpeak'
    try {
        Run cmake -S $vdir -B $vbuild -A x64
        Run cmake --build $vbuild --config Release --parallel $env:WB_JOBS
    } finally {
        (Get-Item $link).Delete()
    }
    $exe = Join-Path $vbuild 'Release/vkpeak.exe'
    # device index of the NVIDIA GPU in ncnn's order
    $list = (& $exe 99 2>&1 | Out-String)
    $dev = ([regex]::Match($list, '(?m)^(\d+) = .*NVIDIA')).Groups[1].Value
    if (-not $dev) { Write-Host "no NVIDIA device in:`n$list"; exit 1 }
    $runs = [int](Arg 'VKPEAK_RUNS' '3')
    $scen = Arg 'VKPEAK_SCEN' ''
    $lines = @()
    for ($r = 1; $r -le $runs; $r++) {
        $smi = Join-Path $raw "nvidia-smi-$r.csv"
        $mon = Start-Process -FilePath 'nvidia-smi' -ArgumentList '--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,pstate,temperature.gpu,clocks_event_reasons.active', '--format=csv', '-lms', '500', '-f', $smi -NoNewWindow -PassThru
        $vout = Join-Path $raw "vkpeak-$r.txt"
        $vargs = @($dev) + $(if ($scen) { @($scen) } else { @() })
        $p = Start-Process -FilePath $exe -ArgumentList $vargs -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $raw "vkpeak-$r.out.txt") -RedirectStandardError $vout
        $null = $p.Handle
        $rc = if ($p.WaitForExit($timeout * 1000)) { $p.ExitCode } else { $p.Kill(); 124 }
        Stop-Process -Id $mon.Id -ErrorAction SilentlyContinue
        Write-Host "vkpeak run $r rc=$rc"
        # device / driver go to stderr, the results to stdout
        $vlines = @(Get-Content $vout -ErrorAction SilentlyContinue) + @(Get-Content (Join-Path $raw "vkpeak-$r.out.txt") -ErrorAction SilentlyContinue)
        $vlines | ForEach-Object { Write-Host "  $_" }
        foreach ($l in $vlines) { if ($l -match '^(\S+)\s+=\s+([\d.]+)\s+(\S+)') { $lines += "PEAK`t$r`t$($Matches[1])`t$($Matches[2])`t$($Matches[3])" } }
        # nvidia-smi csv: timestamp, sm MHz, mem MHz, power W, pstate, temperature, event reasons
        $rows = @(Get-Content $smi -ErrorAction SilentlyContinue | Select-Object -Skip 1 | ForEach-Object { , ($_ -split ',' | ForEach-Object { $_.Trim() }) } | Where-Object { $_.Count -ge 7 })
        if ($rows.Count) {
            $sm = $rows | ForEach-Object { [double]($_[1] -replace '[^\d.]', '') } | Measure-Object -Minimum -Maximum -Average
            $pw = $rows | ForEach-Object { [double]($_[3] -replace '[^\d.]', '') } | Measure-Object -Maximum -Average
            $ps = ($rows | ForEach-Object { $_[4] } | Sort-Object -Unique) -join ','
            $tp = ($rows | ForEach-Object { [double]($_[5] -replace '[^\d.]', '') } | Measure-Object -Maximum).Maximum
            $tr = ($rows | ForEach-Object { $_[6] } | Sort-Object -Unique) -join ','
            $lines += "SMI`t$r`tsm_mhz=$([int]$sm.Minimum)..$([int]$sm.Maximum) avg=$([int]$sm.Average)`tpower_w=max $($pw.Maximum) avg $([math]::Round($pw.Average,1))`tpstate=$ps`ttemp_max=$tp`tevents=$tr`tsamples=$($rows.Count)"
        }
    }
    $f = Join-Path $raw 'msvc-vkpeak.txt'
    ($lines + @("DONE`tvkpeak")) | Set-Content $f
    $lines | ForEach-Object { Write-Host $_ }
    Run python (Join-Path $hunt 'tools/report.py') (Join-Path $out 'summary.md') (Join-Path $out 'hunt.xml') (Join-Path $hunt 'known.txt') "msvc-vkpeak=$f"
    exit 0
}

# ---------------------------------------------------------------- A/B
if ($mode -eq 'ab') {
    if (-not $env:WB_ARG_PATCH64) { Write-Host 'mode=ab needs patch64'; exit 1 }
    $name = Arg 'PROBE' 'layersweep'
    $rounds = [int](Arg 'ROUNDS' '5')
    $fp = Join-Path $out 'applied.patch'
    [IO.File]::WriteAllBytes($fp, [Convert]::FromBase64String($env:WB_ARG_PATCH64))
    $fixFiles = @()
    git -C $src apply --ignore-whitespace --numstat $fp | ForEach-Object { $fixFiles += ($_ -split "`t")[2] }
    $huntFiles = @('src/cpu.cpp', 'src/allocator.h', 'src/allocator.cpp', 'src/gpu.cpp')
    $exes = @{}
    try {
        foreach ($side in 'base', 'fix') {
            git -C $src checkout -- @($huntFiles + $fixFiles) 2>$null | Out-Host
            if ($side -eq 'fix') {
                git -C $src apply --ignore-whitespace $fp | Out-Host
                if ($LASTEXITCODE) { Write-Host 'patch64 does not apply'; exit 1 }
            }
            if ($name -like 'benchncnn*') {
                $b = Join-Path $src "build-wb/ab-bench-$side"
                Run cmake -S $src -B $b -A x64 -DNCNN_VULKAN=ON -DNCNN_BUILD_BENCHMARK=ON -DNCNN_BUILD_TESTS=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF
                Run cmake --build $b --config Release --parallel $env:WB_JOBS --target $name
                $exes[$side] = Join-Path $b "benchmark/Release/$name.exe"
            } else {
                foreach ($hp in 'cpu_mask', 'poison_malloc', 'gpu_caps') {
                    git -C $src apply --ignore-whitespace (Join-Path $hunt "patches/$hp.patch") | Out-Host
                    if ($LASTEXITCODE) { Write-Host "hunt/patches/$hp.patch does not apply on the $side side"; exit 1 }
                }
                $b = Join-Path $src "build-wb/ab-hunt-$side"
                Run cmake -S $hunt -B $b -A x64 -DNCNN_VULKAN=ON -DHUNT_FUZZ=off -DNCNN_BENCHMARK=ON
                Run cmake --build $b --config Release --parallel $env:WB_JOBS --target $name
                $exes[$side] = Join-Path $b "Release/$name.exe"
            }
        }
    } finally {
        git -C $src checkout -- @($huntFiles + $fixFiles) 2>$null | Out-Host
    }
    $pa = @()
    foreach ($t in @((Arg 'PROBEARGS' '') -split ';' | Where-Object { $_ })) {
        if ($t -eq '@bench') { $pa += @(Get-ChildItem (Join-Path $src 'benchmark/models') -Filter *.param | Where-Object { $_.Name -notmatch 'int8|vgg16' } | ForEach-Object { $_.FullName }) }
        elseif ($t -eq '@llmdec') { $pa += @(Get-ChildItem (Join-Path $src 'benchmark/models/llm') -Filter *_decoder.ncnn.param | ForEach-Object { $_.FullName }) }
        else { $pa += $t }
    }
    $wd = if ($name -like 'benchncnn*') { Join-Path $src 'benchmark' } else { $src }
    $labels = @()
    for ($r = 1; $r -le $rounds; $r++) {
        foreach ($side in 'base', 'fix') {
            $f = Join-Path $raw "ab.$side.$r.txt"
            $p = Start-Process -FilePath $exes[$side] -WorkingDirectory $wd -ArgumentList ($pa | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -NoNewWindow -PassThru -RedirectStandardOutput $f -RedirectStandardError (Join-Path $raw "ab.$side.$r.err.txt")
            $null = $p.Handle
            $rc = if ($p.WaitForExit($timeout * 1000)) { $p.ExitCode } else { $p.Kill(); 124 }
            # benchncnn* print their table to stderr
            if ($name -like 'benchncnn*') { Get-Content (Join-Path $raw "ab.$side.$r.err.txt") | Add-Content $f }
            Add-Content $f "EXIT`t$name`trc=$rc"
            Write-Host "round $r $side rc=$rc"
        }
    }
    Run python (Join-Path $hunt 'tools/abreport.py') (Join-Path $raw 'ab') | Tee-Object (Join-Path $out 'ab.tsv')
    $labels = @(Get-ChildItem $raw -Filter 'ab.fix.*.txt' | ForEach-Object { "ab-$($_.BaseName)=$($_.FullName)" })
    Run python (Join-Path $hunt 'tools/report.py') (Join-Path $out 'summary.md') (Join-Path $out 'hunt.xml') (Join-Path $hunt 'known.txt') @labels
    exit 0
}

# ---------------------------------------------------------------- build
$patched = @('src/cpu.cpp', 'src/allocator.h', 'src/allocator.cpp', 'src/gpu.cpp')
git -C $src checkout -- src/cpu.cpp src/allocator.h src/allocator.cpp src/gpu.cpp | Out-Host
git -C $src apply --ignore-whitespace (Join-Path $hunt 'patches/cpu_mask.patch') | Out-Host
if ($LASTEXITCODE) { Write-Host 'hunt/patches/cpu_mask.patch does not apply to this ref'; exit 1 }
git -C $src apply --ignore-whitespace (Join-Path $hunt 'patches/poison_malloc.patch') | Out-Host
if ($LASTEXITCODE) { Write-Host 'hunt/patches/poison_malloc.patch does not apply to this ref'; git -C $src checkout -- src/cpu.cpp; exit 1 }
git -C $src apply --ignore-whitespace (Join-Path $hunt 'patches/gpu_caps.patch') | Out-Host
if ($LASTEXITCODE) { Write-Host 'hunt/patches/gpu_caps.patch does not apply to this ref'; git -C $src checkout -- src/cpu.cpp src/allocator.h src/allocator.cpp; exit 1 }
$fixPatch = $null
if ($env:WB_ARG_PATCH64) {
    $fixPatch = Join-Path $out 'applied.patch'
    [IO.File]::WriteAllBytes($fixPatch, [Convert]::FromBase64String($env:WB_ARG_PATCH64))
    git -C $src apply --ignore-whitespace --numstat $fixPatch | ForEach-Object { $patched += ($_ -split "`t")[2] }
    git -C $src apply --ignore-whitespace $fixPatch | Out-Host
    if ($LASTEXITCODE) { Write-Host 'patch64 does not apply'; git -C $src checkout -- src/cpu.cpp src/allocator.h src/allocator.cpp src/gpu.cpp; exit 1 }
    Write-Host "applied patch64 to: $($patched -join ' ')"
}
$prof = (Arg 'PROF' '0') -ne '0'
$targets = @('layersweep', 'mwround', 'vklife', 'llmdiff', 'netdiff')
if ($prof) { $build = Join-Path $src 'build-wb/hunt-msvc-prof'; $targets += 'vkprof' }
try {
    Run cmake -S $hunt -B $build -A x64 -DNCNN_VULKAN=ON -DHUNT_FUZZ=off "-DNCNN_BENCHMARK=$(if ($prof) { 'ON' } else { 'OFF' })"
    Run cmake --build $build --config Release --parallel $env:WB_JOBS --target @targets
} finally {
    foreach ($f in $patched) { git -C $src checkout -- $f | Out-Host }
}
$layersweep = Join-Path $build 'Release/layersweep.exe'
$mwround = Join-Path $build 'Release/mwround.exe'

# ---------------------------------------------------------------- vulkan validation layer
function Enable-Validation($kind) {
    $dir = Join-Path $env:WB_CACHE 'vk-validation'
    $json = Get-ChildItem -Path $dir -Recurse -Filter 'VkLayer_khronos_validation.json' -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $json) {
        New-Item -ItemType Directory -Force $dir | Out-Null
        $zip = Join-Path $dir 'layers.zip'
        $url = 'https://github.com/KhronosGroup/Vulkan-ValidationLayers/releases/download/nightly/Validation_Layers_Windows_64.zip'
        & curl.exe -fL --retry 3 --retry-all-errors -o $zip $url
        if ($LASTEXITCODE) { throw "could not download $url" }
        Expand-Archive -Force $zip $dir
        $json = Get-ChildItem -Path $dir -Recurse -Filter 'VkLayer_khronos_validation.json' | Select-Object -First 1
    }
    $settings = Join-Path $out 'vk_layer_settings.txt'
    $lines = @(
        'khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG',
        'khronos_validation.log_filename = stdout',
        'khronos_validation.report_flags = error,warn',
        'khronos_validation.enable_message_limit = true',
        'khronos_validation.duplicate_message_limit = 3'
    )
    if ($kind -eq 'sync') { $lines += 'khronos_validation.validate_sync = true' }
    if ($kind -eq 'gpuav') { $lines += @('khronos_validation.gpuav_enable = true', 'khronos_validation.gpuav_safe_mode = false') }
    $lines | Set-Content $settings -Encoding ascii
    $env:VK_ADD_LAYER_PATH = $json.DirectoryName
    $env:VK_INSTANCE_LAYERS = 'VK_LAYER_KHRONOS_validation'
    $env:VK_LAYER_SETTINGS_PATH = $settings
    # the loader logs each layer it inserts; the report greps it to prove the layer was active
    $env:VK_LOADER_DEBUG = 'layer'
    Write-Host "validation layer: $($json.FullName) ($kind)"
}

# ---------------------------------------------------------------- run with crash restarts
# A probe that dies is restarted after the last CASE it printed; the death is recorded as a
# CRASH line in its output file so tools/report.py can attribute it.
function Invoke-Sweep($label, $exe, [string[]]$probeArgs, $mask) {
    $file = Join-Path $raw "$label.txt"
    Set-Content $file '' -NoNewline
    $env:NCNN_CPU_MASK = $mask
    $start = 0
    for ($attempt = 0; $attempt -lt $maxRestarts; $attempt++) {
        $part = Join-Path $raw "$label.part.txt"
        $argList = @($probeArgs + @('--start', "$start")) | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }
        $p = Start-Process -FilePath $exe -ArgumentList $argList -NoNewWindow -PassThru `
            -RedirectStandardOutput $part -RedirectStandardError (Join-Path $raw "$label.err.txt")
        $null = $p.Handle
        $rc = if ($p.WaitForExit($timeout * 1000)) { $p.ExitCode } else { $p.Kill(); 124 }
        $text = Get-Content $part -Raw -ErrorAction SilentlyContinue
        if ($null -eq $text) { $text = '' }
        # the validation layer writes to the same stdout; tag its lines
        $text = ($text -split "`r?`n" | ForEach-Object { if ($_ -match '^(Validation|VUID|SYNC-|UNASSIGNED|\s*Objects:|\s*\[\d+\])') { "VAL`t$_" } else { $_ } }) -join "`n"
        Add-Content $file $text
        if ($text -match '(?m)^DONE\t') { break }
        $cases = [regex]::Matches($text, '(?m)^CASE\t(\d+)\t')
        if ($cases.Count -eq 0) { Add-Content $file "CRASH`t$label`texit=$rc`tbefore any case"; break }
        $last = [int]$cases[$cases.Count - 1].Groups[1].Value
        Add-Content $file "CRASH`t$label`texit=$rc`tcase=$last"
        Write-Host "$label crashed (exit $rc) in case $last, restarting after it"
        $start = $last + 1
    }
    Remove-Item Env:NCNN_CPU_MASK -ErrorAction SilentlyContinue
    return $file
}

$common = @('--seed', $seed) + $extra + $(if ($poison) { @('--poison', $poison) } else { @() }) + ($only | ForEach-Object { @('--only', $_) }) + $specs
$labels = @()
if ($mode -in 'sweep', 'all') {
    $first = $true
    foreach ($p in $isa) {
        $g = if ($first -and $validation -eq '0') { $gpu } else { 'none' }
        $c = if ($pairCpu.Contains($p)) { $pairCpu[$p] } else { $cpu }
        $a = @('--cpu', $c, '--gpu', $g)
        if ($dump) { $a += @('--dump', (Join-Path $raw "dump-msvc-$p.txt"), '--dump-cfg', $dump) }
        $f = Invoke-Sweep "msvc-$p" $layersweep ($a + $common) $profiles[$p]
        $labels += "msvc-$p=$f"
        $first = $false
    }
    if ($validation -ne '0' -and $gpu -ne 'none') {
        Enable-Validation $validation
        $f = Invoke-Sweep "msvc-gpu-val-$validation" $layersweep (@('--cpu', 'none', '--gpu', $gpu) + $common) ''
        $labels += "msvc-gpu-val-$validation=$f"
        $active = @(Select-String -Path (Join-Path $raw "msvc-gpu-val-$validation.err.txt") -Pattern 'VK_LAYER_KHRONOS_validation' -SimpleMatch | Select-Object -First 3)
        $proof = if ($active) { "validation layer active: $($active[0].Line.Trim())" } else { 'validation layer NOT seen in the loader log: the run did not validate anything' }
        Write-Host $proof
        Add-Content $f "VALCHECK`t$proof"
        Remove-Item Env:VK_INSTANCE_LAYERS, Env:VK_ADD_LAYER_PATH, Env:VK_LAYER_SETTINGS_PATH, Env:VK_LOADER_DEBUG -ErrorAction SilentlyContinue
    }
}
if ($mode -eq 'probe') {
    # whole-model probes: vklife (lifecycle / memory / storage modes) or llmdiff (LLM + kv cache);
    # @bench expands to the fp32 benchmark models (random weights), @llm to benchmark/models/llm,
    # @llmdec to the decoder params there (vkprof --llm auto,P)
    $name = Arg 'PROBE' 'vklife'
    $exe = Join-Path $build "Release/$name.exe"
    $pa = @()
    foreach ($t in @((Arg 'PROBEARGS' '') -split ';' | Where-Object { $_ })) {
        if ($t -eq '@bench') { $pa += @(Get-ChildItem (Join-Path $src 'benchmark/models') -Filter *.param | Where-Object { $_.Name -notmatch 'int8|vgg16' } | ForEach-Object { $_.FullName }) }
        elseif ($t -eq '@llm') { $pa += "dir=$(Join-Path $src 'benchmark/models/llm')" }
        elseif ($t -eq '@llmdec') { $pa += @(Get-ChildItem (Join-Path $src 'benchmark/models/llm') -Filter *_decoder.ncnn.param | ForEach-Object { $_.FullName }) }
        elseif ($t -like '@asset:*') {
            # nihui/ncnn-assets model, downloaded once into WB_CACHE: @asset:mobilenetv3_ssdlite_voc
            # the box's link to github can crawl at a few hundred bytes per second: give up on a
            # model after 20 minutes or below 2 KB/s for 2 minutes and run the probe without it;
            # <model>.ok marks a complete download (an interrupted one is fetched again)
            $asset = $t.Substring(7)
            $dir = Join-Path $env:WB_CACHE 'ncnn-assets'
            New-Item -ItemType Directory -Force $dir | Out-Null
            $okfile = Join-Path $dir "$asset.ok"
            $ok = Test-Path $okfile
            if (-not $ok) {
                $ok = $true
                foreach ($ext in 'param', 'bin') {
                    $f = Join-Path $dir "$asset.$ext"
                    Remove-Item $f -ErrorAction SilentlyContinue
                    & curl.exe -fL --retry 3 --retry-all-errors --max-time 1200 --speed-limit 2048 --speed-time 120 -o "$f.part" "https://github.com/nihui/ncnn-assets/raw/master/models/$asset.$ext"
                    if ($LASTEXITCODE) { Remove-Item "$f.part" -ErrorAction SilentlyContinue; $ok = $false; break }
                    Move-Item "$f.part" $f
                }
                if ($ok) { Set-Content $okfile 'ok' }
            }
            if ($ok) { $pa += "$(Join-Path $dir "$asset.param"):$(Join-Path $dir "$asset.bin")" }
            else { Write-Host "could not download $asset from ncnn-assets, running without it" }
        }
        else { $pa += $t }
    }
    if ($validation -ne '0') { Enable-Validation $validation }
    $file = Join-Path $raw "msvc-$name.txt"
    $errf = Join-Path $raw "msvc-$name.err.txt"
    Write-Host "$exe $($pa -join ' ')"
    $p = Start-Process -FilePath $exe -WorkingDirectory $src -ArgumentList ($pa | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -NoNewWindow -PassThru -RedirectStandardOutput $file -RedirectStandardError $errf
    $null = $p.Handle
    $rc = if ($p.WaitForExit($timeout * 1000)) { $p.ExitCode } else { $p.Kill(); 124 }
    Add-Content $file "EXIT`t$name`trc=$rc"
    if ($validation -ne '0') {
        $active = @(Select-String -Path $errf -Pattern 'VK_LAYER_KHRONOS_validation' -SimpleMatch | Select-Object -First 1)
        Add-Content $file "VALCHECK`t$(if ($active) { 'validation layer active' } else { 'validation layer NOT seen in the loader log' })"
    }
    $labels += "msvc-$name=$file"
}
if ($mode -in 'mwround', 'all') {
    $mwArgs = @('--keep', $raw) + $mwextra + ($only | ForEach-Object { @('--only', $_) }) + $specs
    $f = Invoke-Sweep 'msvc-mwround' $mwround $mwArgs ''
    # mwround has no DONE line; its SUMMARY line ends the run
    $labels += "msvc-mwround=$f"
}

Run python (Join-Path $hunt 'tools/report.py') (Join-Path $out 'summary.md') (Join-Path $out 'hunt.xml') (Join-Path $hunt 'known.txt') @labels
exit 0
