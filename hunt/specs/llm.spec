# LLM / attention layers: SDPA, MultiHeadAttention, Gemm (fp32, legacy int8, W8A8 block quant),
# RMSNorm, LayerNorm, SwiGLU, RotaryEmbed, Softmax on long rows, Embed.
# kv-cache paths (SDPA 7=1 with past k/v blobs) are covered by hunt/probes and win-bench llmdiff.

[sdpa]
type = SDPA
param = 5=0 6=f$scale
input = $e,$lq,$hq
input = $e,$lk,$hk
input = $ev,$lk,$hk
grid = e=1,4,8,15,16,17,32,64,128 ev=4,16,17,64 lq=1,2,3,4,5,8,13,16,33,128 lk=1,2,4,7,16,17,64,257 hq=1,2,3,4,8,14,16 hk=1,2,4 scale=0,0.25
when = $hq % $hk == 0
sample = 1500
tol = fp32:2e-4

[sdpa-mask]
type = SDPA
param = 5=1
input = $e,$lq,$hq
input = $e,$lk,$hk
input = $e,$lk,$hk
input = $lk,$lq,$mc : -3,0
grid = e=16,17,64,128 lq=1,4,7,16,33 lk=1,5,16,64,129 hq=2,8,14 hk=1,2 mc=1,$hq
when = $hq % $hk == 0
sample = 400
tol = fp32:2e-4

[sdpa-int8]
type = SDPA
param = 5=0 18=$qt
input = $e,$lq,$hq
input = $e,$lk,$hk
input = $e,$lk,$hk
grid = qt=1,2 e=16,32,64,128 lq=1,3,16,33 lk=1,7,16,64,129 hq=2,8 hk=1,2,8
when = $hq % $hk == 0
sample = 200
tol = fp32:0.06 fp16s:0.06 fp16a:0.08 bf16:0.08

[mha]
type = MultiHeadAttention
param = 0=$embed 1=$heads 2=$embed*$qdim 3=$kdim 4=$vdim 5=0
input = $qdim,$lq
input = $kdim,$lk
input = $vdim,$lk
grid = embed=8,16,24,64,96 heads=1,2,3,4,8 qdim=8,16,17,64 kdim=8,17,64 vdim=8,16,33 lq=1,3,4,7,16,33 lk=1,5,16,64
when = $embed % $heads == 0
sample = 800
tol = fp32:2e-4

[mha-self-mask]
type = MultiHeadAttention
param = 0=$embed 1=$heads 2=$embed*$embed 5=1
input = $embed,$l
input = $embed,$l
input = $embed,$l
input = $l,$l : -2,0
grid = embed=16,64,128 heads=1,2,4,8 l=1,3,8,17,64
when = $embed % $heads == 0
sample = 0
tol = fp32:2e-4

[mha-int8]
# int8 weights (s8) with per-row scales, same format as tests/test_multiheadattention_1.cpp
type = MultiHeadAttention
param = 0=$embed 1=$heads 2=$embed*$embed 18=$qt
input = $embed,$l
input = $embed,$l
input = $embed,$l
w0 = s8
w2 = s8
w4 = s8
w6 = s8
w8 = u 160 200
w9 = u 160 200
w10 = u 160 200
w11 = u 160 200
grid = qt=1,2 embed=16,64,128 heads=1,2,4,8 l=1,5,16,33
when = $embed % $heads == 0
sample = 0
tol = fp32:0.06 fp16s:0.06 fp16a:0.08 bf16:0.08

[gemm-const-b]
# linear layer as written by pnnx: A dynamic (K x M), B constant transposed (K x N)
type = Gemm
param = 2=$ta 3=1 4=0 5=1 6=$cc 7=$m 8=$n 9=$k 10=$bc 14=$ot
input = ($ta == 0 ? $k : $m), ($ta == 0 ? $m : $k)
grid = ta=0,1 cc=0,1 bc=1,4 ot=0,1 m=1,2,3,4,5,7,8,13,16,31,64,129 n=1,4,8,15,16,17,32,48,64,100,257 k=1,3,8,15,16,17,64,100,256,1031
sample = 1500
tol = fp32:2e-4

[gemm-dyn]
# both operands dynamic, all transpose combos, 2d C broadcast types 2/3/4 (inferred from the C shape)
type = Gemm
param = 0=f$alpha 1=f$beta 2=$ta 3=$tb 10=$bc
input = ($ta == 0 ? $k : $m), ($ta == 0 ? $m : $k)
input = ($tb == 0 ? $n : $k), ($tb == 0 ? $k : $n)
input = ($bc == 2 ? 1 : $n), ($bc == 4 ? 1 : $m)
grid = alpha=1,0.5 beta=1,2 ta=0,1 tb=0,1 bc=2,3,4 m=1,3,4,8,13,16,33 n=1,4,7,8,16,17,64 k=1,4,8,15,16,17,64,129
sample = 1200
tol = fp32:2e-4

[gemm-int8]
# legacy int8 gemm (quantize_term 1/2): constant B stored as int8 with one scale, A dynamic
# and quantized per row at runtime (same weight format as tests/test_gemm_3.cpp)
type = Gemm
param = 2=0 3=$tb 4=0 5=1 6=0 7=$m 8=$n 9=$k 18=$qt
input = $k,$m : -10,10
w0 = s8
w1 = u 10 20
grid = qt=1,2 tb=0,1 m=1,2,3,4,5,8,13,16,31,64 n=1,4,8,15,16,17,32,64,100 k=1,8,15,16,17,32,64,100,256,1031
sample = 800
tol = fp32:0.03 fp16s:0.04 fp16a:0.06 bf16:0.06

[gemm-w8a8-block]
# 8xx: dynamic W8A8 per block (quantize_term = 800 + block size code); B raw int8 bytes
type = Gemm
param = 2=0 3=1 4=0 5=1 6=0 7=$m 8=$n 9=$k 18=$qt
input = $k,$m
w1 = u 1500 3000
grid = qt=800,802 m=1,2,3,4,7,8,16,33 n=1,4,8,16,17,32,64,129 k=32,64,96,128,256,1024
sample = 500
tol = fp32:0.03 fp16s:0.04 fp16a:0.06 bf16:0.06

[gemm-w4-block]
type = Gemm
param = 2=0 3=1 4=0 5=1 6=0 7=$m 8=$n 9=$k 18=$qt
input = $k,$m
w1 = u 3 8
grid = qt=400,402,600,602 m=1,3,8,16 n=4,8,17,64 k=32,64,128,256
sample = 200
tol = fp32:1e-3 fp16s:0.02 fp16a:0.04 bf16:0.04

[rmsnorm]
type = RMSNorm
param = 0=$w 1=f$eps 2=$affine
input = $w,$h,$c : $lo,$hi
grid = w=1,3,4,8,15,16,17,64,100,128,896,2048,4097 h=1,2,3,5,16,37 c=1,2,4 eps=1e-6,1e-5 affine=0,1 lo=-3,-300 hi=3,300
when = $lo + $hi == 0
sample = 500
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[layernorm]
type = LayerNorm
param = 0=$w 1=f$eps 2=$affine
input = $w,$h,$c : $lo,$hi
grid = w=2,3,4,8,15,16,17,64,100,768,1025 h=1,2,3,5,16,197 c=1,3 eps=1e-6,1e-5 affine=0,1 lo=-3,-300 hi=3,300
when = $lo + $hi == 0
sample = 500
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[rmsnorm-outlier]
# real llm activations: a few huge channels; checks fp16/bf16 square accumulation
type = RMSNorm
param = 0=$w 1=1e-6 2=1
input = $w,$h : -1500,1500
grid = w=64,128,896,1024,2048 h=1,7,37
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[swiglu]
type = SwiGLU
param = 0=f$sc 1=f$off 2=f$lim
input = $w,$h,$c : -8,8
input = $w,$h,$c : -8,8
grid = sc=1,1.702 off=0,1 lim=0,7 w=1,3,4,8,15,16,17,64,1000,1025,4864 h=1,2,5,37 c=1,3,16
sample = 300

[rotaryembed-3d]
type = RotaryEmbed
param = 0=$il
input = $e,$l,$h
input = $e/2,$l : -1,1
input = $e/2,$l : -1,1
grid = il=0,1 e=2,4,8,16,32,64,128 l=1,2,3,4,5,8,12,16,300 h=1,2,3,4,8,14
sample = 400

[rotaryembed-2d]
type = RotaryEmbed
param = 0=$il
input = $e,$l
input = $e/2,$l : -1,1
input = $e/2,$l : -1,1
grid = il=0,1 e=2,4,8,16,32,64,128 l=1,2,3,4,5,7,8,12,16,300
sample = 0

[softmax-long]
type = Softmax
param = 0=$axis 1=1
input = $w,$h : -$r,$r
grid = axis=0,1 w=1,3,8,15,16,17,1000,4096,32000,151936 h=1,2,3,4,8,16 r=1,30
when = $w * $h <= 600000
sample = 200
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[softmax-3d]
type = Softmax
param = 0=$axis 1=1
input = $w,$h,$c : -10,10
grid = axis=0,1,2 w=1,4,7,16,17,64,1500 h=1,3,8,17 c=1,2,4,8,12
sample = 300
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[embed]
type = Embed
param = 0=$n 1=$vocab 2=$bias 3=$n*$vocab
input = $l : int 0,$vocab
grid = n=1,4,8,16,17,64,896 vocab=1,3,16,100,1000 bias=0,1 l=1,2,5,16,37
sample = 200

[embed-int8]
type = Embed
param = 0=$n 1=$vocab 2=0 3=$n*$vocab 18=1
input = $l : int 0,$vocab
w1 = qs 0
grid = n=4,16,17,64,896 vocab=3,16,1000 l=1,5,37
sample = 0
tol = fp32:0.02 fp16s:0.03 fp16a:0.05 bf16:0.05
