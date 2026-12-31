# Round 12: shapes for the roofline / performance cliff scan (layersweep --time N,R). Real model
# shapes (LLM linear layers, attention, norms; CNN convolutions at 224 input) plus fine scans of
# one dimension, so a time that jumps or is not monotonic in size points at a fallback path or a
# bad dispatch. Every timed case is also checked against the naive layer as usual.
# Run with --cpu none: the naive reference stays on the cpu.

[gemm-m]
# pnnx linear layer (B constant, transposed), decode M=1 up to prefill M=512; (N, K) pairs:
# 0 q 2048x1024, 1 o 1024x2048, 2 gate/up 3072x1024, 3 down 1024x3072 (qwen3 0.6b),
# 4 gate/up 4864x896, 5 down 896x4864 (qwen2.5 0.5b)
type = Gemm
param = 2=0 3=1 4=0 5=1 6=1 7=0 8=($nk==0?2048:$nk==1?1024:$nk==2?3072:$nk==3?1024:$nk==4?4864:896) 9=($nk==0?1024:$nk==1?2048:$nk==2?1024:$nk==3?3072:$nk==4?896:4864) 10=-1
input = ($nk==0?1024:$nk==1?2048:$nk==2?1024:$nk==3?3072:$nk==4?896:4864),$m : -1,1
grid = m=1,2,4,8,16,32,64,128,256,512 nk=0,1,2,3,4,5
sample = 0
tol = fp32:2e-4

[gemm-dec]
# decode (M=1) over the linear shapes of the benchmark LLMs: q/k/v/o, gate/up, down, lm head slice
type = Gemm
param = 2=0 3=1 4=0 5=1 6=1 7=0 8=$n 9=$k 10=-1
input = $k,1 : -1,1
grid = n=512,896,1024,2048,3072,4864,5632,8192 k=896,1024,2048,3072,4864,8192
when = $n * $k <= 50000000
sample = 0
tol = fp32:2e-4

[gemm-dec-scan]
# N scan at K=1024, decode: cliffs in the workgroup count
type = Gemm
param = 2=0 3=1 4=0 5=1 6=1 7=0 8=$n 9=1024 10=-1
input = 1024,1 : -1,1
grid = n=32,64,96,128,192,256,320,384,448,512,640,768,896,1024,1280,1536,2048,2560,3072,4096,6144,8192
sample = 0
tol = fp32:2e-4

[gemm-k-scan]
# K scan at N=1024, decode and M=64
type = Gemm
param = 2=0 3=1 4=0 5=1 6=1 7=0 8=1024 9=$k 10=-1
input = $k,$m : -1,1
grid = m=1,64 k=64,128,256,384,512,640,768,896,1024,1536,2048,3072,4096,6144,8192
sample = 0
tol = fp32:2e-4

[sdpa-dec]
# decode attention: one query over a kv cache of lk tokens (GQA), as written by benchncnn_llm models
type = SDPA
param = 5=0
input = $e,1,$hq
input = $e,$lk,$hk
input = $e,$lk,$hk
grid = e=64,128 hq=14,16,32 hk=2,8 lk=16,64,128,256,512,1024,2048,4096
when = $hq % $hk == 0
sample = 0
tol = fp16a:0.05

[sdpa-pre]
type = SDPA
param = 5=0
input = $e,$l,$hq
input = $e,$l,$hk
input = $e,$l,$hk
grid = e=64,128 hq=14,16 hk=2,8 l=16,32,64,128,256,512,1024
when = $hq % $hk == 0
sample = 0
tol = fp16a:0.05

[rmsnorm-llm]
type = RMSNorm
param = 0=$w 1=1e-6 2=1
input = $w,$h : -3,3
grid = w=64,128,896,1024,2048,3072,4096 h=1,8,16,32,128,256,512
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[rmsnorm-heads]
# per-head q/k norm (qwen3): 128-wide rows, heads x tokens
type = RMSNorm
param = 0=128 1=1e-6 2=1
input = 128,$hd,$t : -3,3
grid = hd=8,16 t=1,8,64,256,1024
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[layernorm-vit]
type = LayerNorm
param = 0=$w 1=1e-6 2=1
input = $w,$h : -3,3
grid = w=192,384,768,1024 h=1,50,197,577,1024
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[softmax-rows]
type = Softmax
param = 0=1 1=1
input = $w,$h : -10,10
grid = w=16,64,128,197,256,512,1024,2048,4096,32000,151936 h=1,4,16,64,197,256,1024
when = $w * $h <= 4200000
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[softmax-attn]
# attention scores: (lk, lq, heads), softmax over lk
type = Softmax
param = 0=2 1=1
input = $lk,$lq,$hd : -10,10
grid = lk=64,128,197,256,512,1024 lq=1,64,197,256,512,1024 hd=8,12,16
when = $lk * $lq * $hd <= 8400000
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[conv1x1]
type = Convolution
param = 0=$cout 1=1 5=1 6=$cout*$cin
input = $s,$s,$cin : -1,1
grid = s=7,14,28,56,112 cin=16,32,64,96,128,256,512,1024 cout=16,32,64,128,256,512,1024
when = $s * $s * $cin <= 802816 && $s * $s * $cout <= 802816 && $cin * $cout <= 1048576
sample = 0

[conv3x3]
type = Convolution
param = 0=$cout 1=3 4=1 5=1 6=$cout*$cin*9 3=$st
input = $s,$s,$cin : -1,1
grid = s=7,14,28,56,112,224 cin=3,16,32,64,128,256,512 cout=16,32,64,128,256,512 st=1,2
when = $s * $s * $cin <= 1605632 && $s * $s * $cout <= 1605632 && $cin * $cout <= 262144
sample = 0

[conv3x3-scan]
# spatial scan at 64 -> 64: winograd / direct switches and dispatch cliffs
type = Convolution
param = 0=64 1=3 4=1 5=1 6=36864
input = $s,$s,64 : -1,1
grid = s=4,6,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128
sample = 0

[convdw3x3]
type = ConvolutionDepthWise
param = 0=$c 1=$k 3=$st 4=$p 5=1 6=$c*$k*$k 7=$c
input = $s,$s,$c : -1,1
grid = s=7,14,28,56,112 c=16,32,64,96,128,144,192,256,384,512,576,960 k=3,5 st=1,2 p=1
when = $s * $s * $c <= 1605632
sample = 0

[convgroup]
type = ConvolutionDepthWise
param = 0=$c 1=3 4=1 5=1 6=$c*$c/$g*9 7=$g
input = $s,$s,$c : -1,1
grid = s=7,14,28,56 c=64,128,256,512 g=2,4,8,16,32
when = $c % $g == 0 && $s * $s * $c <= 802816
sample = 0

[innerproduct-cls]
type = InnerProduct
param = 0=$n 1=1 2=$n*$k
input = $k : -1,1
grid = n=10,128,1000,4096 k=512,1024,1280,2048,4096,9216,25088
when = $n * $k <= 103000000
sample = 0

[interp-up]
type = Interp
param = 0=$t 1=2.0 2=2.0
input = $s,$s,$c : -1,1
grid = t=1,2,3 s=7,14,28,56,112 c=16,64,128,256
when = $s * $s * $c <= 802816
sample = 0

[concat-ch]
type = Concat
param = 0=0
input = $s,$s,$c1 : -1,1
input = $s,$s,$c2 : -1,1
grid = s=7,14,28,56,112 c1=16,32,64,128,256 c2=16,32,64,128,256
when = $s * $s * ($c1 + $c2) <= 1605632
sample = 0

[permute-attn]
# (d, heads, tokens) <-> (d, tokens, heads) as in the LLM / ViT attention
type = Permute
param = 0=2
input = $e,$h,$t : -1,1
grid = e=64,128 h=8,12,16 t=1,64,197,256,1024
sample = 0

[pooling]
type = Pooling
param = 0=$pt 1=$k 2=$st 3=$p 4=$g
input = $s,$s,$c : -1,1
grid = pt=0,1 k=2,3 st=2 p=0,1 g=0,1 s=7,14,28,56,112 c=64,128,256,512,1280
when = $s * $s * $c <= 1605632 && ($g == 1 ? $k == 2 && $p == 0 : 1)
sample = 0

[binaryop-add]
type = BinaryOp
param = 0=0
input = $s,$s,$c : -1,1
input = $s,$s,$c : -1,1
grid = s=7,14,28,56,112 c=16,64,128,256,512
when = $s * $s * $c <= 1605632
sample = 0

[sdpa-q-scan]
# query length scan at fixed kv lengths: where flash attention (fp16 / bf16 storage) starts to beat
# the qk / softmax / qkv path; decode = 1, speculative / chunked decode = 2..16
type = SDPA
param = 5=0
input = 128,$lq,16
input = 128,$lk,8
input = 128,$lk,8
grid = lq=1,2,4,8,16,32,64,128,256 lk=256,1024,4096
sample = 0
tol = fp16a:0.05

[conv-int8-perf]
# int8 convolution (dequantized output) at model sizes: the packed 4x8 dot product path
# (dotPacked4x8EXT) against the unpacking fallback, see NCNN_FAKE_INT8DOT_ACCEL
type = Convolution
param = 0=$cout 1=$k 4=($k==3?1:0) 5=1 6=$cout*$cin*$k*$k 8=1
input = $s,$s,$cin
w2 = qs 0
w3 = qin
grid = k=1,3 s=14,28,56 cin=64,128,256 cout=64,128,256
when = $s * $s * $cin <= 401408
sample = 0
tol = fp32:0.02 fp16s:0.03 fp16a:0.05 bf16:0.05
