# Round 11: Vulkan code that is new upstream (merged since 2026-11-26 or open nihui PRs as of
# 2026-12-10): fused LayerNorm / RMSNorm / GroupNorm / InstanceNorm (#7392 #7393 #7395 #7397),
# contiguous / strided Softmax (#7394), contiguous Reduction with split long slices (#7396),
# subgroup GEMM for Gemm / Convolution / Deconvolution (#7398 #7399 #7400), bf16 gemm with fp16
# cooperative matrices (#7304), Conv3D (#7308), padded pack4 Permute (#7376).
# Run with shm0 / sg0 / cm0 / wino0 / any / p0 modifiers so every new pipeline is selected.

[ln-rows]
# one row per (h, c); affine over w
type = LayerNorm
param = 0=$w 1=1e-5 2=$affine
input = $w,$h,$c : -$r,$r
grid = w=1,2,3,4,5,7,8,31,32,33,63,64,65,127,128,129,255,256,257,511,513,767,768,1023,1025,2049,4096,4097,8191,16385 h=1,3,4,17 c=1,4,5 affine=0,1 r=3,300
sample = 900
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[ln-plane]
# affine over w*h: one row per channel of a 3d blob
type = LayerNorm
param = 0=$w*$h 1=1e-6 2=$affine
input = $w,$h,$c : -3,3
grid = w=1,3,4,7,16,17,33,65 h=1,3,4,7,16,31,64 c=1,3,4,8,9 affine=0,1
sample = 600
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[ln-outlier]
type = LayerNorm
param = 0=$w 1=1e-5 2=1
input = $w,$h : -1500,1500
grid = w=64,129,768,1025,4096,4097 h=1,5,37
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[rms-rows]
type = RMSNorm
param = 0=$w 1=1e-6 2=$affine
input = $w,$h,$c : -$r,$r
grid = w=1,2,3,4,5,7,8,31,32,33,63,64,65,127,128,129,255,257,511,513,895,896,1023,1025,2048,2049,4097,8193,16385 h=1,3,4,17 c=1,4,5 affine=0,1 r=3,300
sample = 900
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[rms-plane]
type = RMSNorm
param = 0=$w*$h 1=1e-6 2=$affine
input = $w,$h,$c : -3,3
grid = w=1,3,4,7,16,17,33,65 h=1,3,4,7,16,31,64 c=1,3,4,8,9 affine=0,1
sample = 600
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[rms-1d]
type = RMSNorm
param = 0=$w 1=1e-6 2=1
input = $w : -3,3
grid = w=1,3,4,5,8,64,129,1024,1025,4097,16384
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[gn-2d]
type = GroupNorm
param = 0=$g 1=$c 2=1e-5 3=$affine
input = $w,$c : -3,3
grid = g=1,2,4,8,32 c=8,16,32,64,96,128,256 w=1,3,4,7,17,64,1025 affine=0,1
when = $c % $g == 0
sample = 600
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[gn-3d]
type = GroupNorm
param = 0=$g 1=$c 2=1e-5 3=$affine
input = $w,$h,$c : -$r,$r
grid = g=1,2,3,4,8,16,32 c=4,8,12,16,24,32,48,64,96,320 w=1,3,4,7,16,17,64 h=1,3,8,33,64 affine=0,1 r=3,100
when = $c % $g == 0
sample = 900
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[gn-4d]
type = GroupNorm
param = 0=$g 1=$c 2=1e-5 3=1
input = $w,$h,$d,$c : -3,3
grid = g=1,2,4,8 c=8,16,24,32 w=1,3,7,16 h=1,3,8 d=1,2,5
when = $c % $g == 0
sample = 400
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[gn-1d]
type = GroupNorm
param = 0=$g 1=$c 2=1e-5 3=1
input = $c : -3,3
grid = g=1,2,4,8,16 c=8,16,32,64,96,128
when = $c % $g == 0
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[in-3d]
type = InstanceNorm
param = 0=$c 1=1e-5 2=$affine
input = $w,$h,$c : -$r,$r
grid = c=1,2,3,4,5,8,12,16,17,32,64,256 w=1,2,3,4,7,16,17,64,128,257 h=1,2,3,8,33,128 affine=0,1 r=3,100
when = $w * $h > 1
sample = 900
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[sm-contig]
type = Softmax
param = 0=$axis 1=1
input = $w,$h,$c : -$r,$r
grid = axis=0,1,2 w=1,2,3,4,5,7,8,31,32,33,63,64,65,127,128,129,255,257,511,513,1023,1025,1500,2049,4097,32000 h=1,3,4,5,17 c=1,3,4,8 r=1,30
when = $w * $h * $c <= 400000
sample = 1200
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[sm-strided]
type = Softmax
param = 0=$axis 1=1
input = $w,$h,$c : -10,10
grid = axis=0,1,2 w=1,3,4,7,16,17,64,129 h=1,2,3,4,5,7,8,31,32,33,65,129,257,1025,4097 c=1,2,3,4,5,8,12,17,64,129
when = $w * $h * $c <= 400000
sample = 1200
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[sm-4d]
type = Softmax
param = 0=$axis 1=1
input = $w,$h,$d,$c : -10,10
grid = axis=0,1,2,3 w=1,3,4,7,17,65 h=1,3,4,9 d=1,2,3,5,33 c=1,3,4,8,12
sample = 800
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[sm-2d]
type = Softmax
param = 0=$axis 1=1
input = $w,$h : -$r,$r
grid = axis=0,1 w=1,2,3,4,5,8,17,33,64,129,1025,4096,32769,151936 h=1,2,3,4,5,8,17,64,129,1025,4097 r=1,30
when = $w * $h <= 600000
sample = 900
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[sm-1d]
type = Softmax
param = 0=0 1=1
input = $w : -$r,$r
grid = w=1,2,3,4,5,8,9,31,33,64,65,1023,1025,4096,65537,151936,262145 r=1,30
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[red-contig]
# reductions over the innermost (contiguous) axes, long and short, all ops
type = Reduction
param = 0=$op 1=0 2=1.0 a3=$ax 4=$keep 5=1
input = $w,$h,$c : ($op == 9 || $op == 6 ? 0.5 : -3), ($op == 6 ? 1.5 : 3)
grid = op=0,1,2,3,4,5,6,7,8,9,10 ax=2,1 keep=0,1 w=1,2,3,4,5,8,31,33,64,65,255,257,1025,4097,16385,65537 h=1,2,3,4,5,17,64 c=1,2,3,4,5,8
when = $w * $h * $c <= 600000
sample = 1500
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[red-multi]
# reductions over several axes at once, contiguous (w,h) and not (w,c), (h,c)
type = Reduction
param = 0=$op 1=0 2=1.0 a3=$a1,$a2 4=$keep 5=1
input = $w,$h,$c : ($op == 9 || $op == 6 ? 0.5 : -3), ($op == 6 ? 1.5 : 3)
grid = op=0,1,3,4,5,7,8,10 a1=0,1 a2=1,2 keep=0,1 w=1,3,4,17,64,257,1025 h=1,3,4,17,65,513 c=1,3,4,8,17
when = $a1 < $a2 && $w * $h * $c <= 600000
sample = 1200
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[red-all]
type = Reduction
param = 0=$op 1=1 2=1.0 4=$keep 5=1
input = $w,$h,$c : ($op == 9 || $op == 6 ? 0.5 : -3), ($op == 6 ? 1.5 : 3)
grid = op=0,1,2,3,4,5,6,7,8,9,10 keep=0,1 w=1,3,4,17,64,1025,65537 h=1,3,4,17,513 c=1,3,4,8
when = $w * $h * $c <= 600000
sample = 600
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[red-4d]
type = Reduction
param = 0=$op 1=0 a3=$a1,$a2 4=$keep 5=1
input = $w,$h,$d,$c : -3,3
grid = op=0,3,4,8,10 a1=0,1,2 a2=1,2,3 keep=0,1 w=1,3,4,17,257 h=1,3,8,65 d=1,2,5 c=1,3,4,8
when = $a1 < $a2 && $w * $h * $d * $c <= 600000
sample = 800
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[red-1d2d]
type = Reduction
param = 0=$op 1=0 a3=$ax 4=$keep 5=1
input = $w,$h : -3,3
grid = op=0,1,3,4,5,8,10 ax=0,1 keep=0,1 w=1,2,3,4,5,8,33,257,1025,4097,65537,262145 h=1,2,3,4,5,8,17,64
when = $w * $h <= 600000
sample = 700
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[gemm-sg]
type = Gemm
param = 2=$ta 3=$tb 14=$oe
input = ($ta ? $m : $k), ($ta ? $k : $m) : -1,1
input = ($tb ? $k : $n), ($tb ? $n : $k) : -1,1
grid = ta=0,1 tb=0,1 m=1,2,3,4,5,7,8,9,16,17,31,33,64,65,128,129 n=1,2,3,4,5,8,9,15,16,17,31,64,65,129 k=1,2,3,4,5,7,8,15,16,17,32,33,64,129,257,1025 oe=0,1
sample = 1500

[gemm-sg-const]
# constant B (weights) and C, the inference-time Gemm form
type = Gemm
param = 2=$ta 3=$tb 4=0 5=1 6=$cc 7=$m 8=$n 9=$k 10=$bc 14=$oe
input = ($ta == 0 ? $k : $m), ($ta == 0 ? $m : $k) : -1,1
grid = ta=0,1 tb=0,1 cc=0,1 bc=1,4 m=1,3,4,5,8,17,33,64,129,197 n=1,3,4,5,8,16,17,64,65,256,1000 k=1,3,4,8,15,16,17,64,65,256,768 oe=0,1
sample = 1200

[conv-sg]
# gemm convolution paths: k1 and k3 with stride / dilation, packing mixed in and out
type = Convolution
param = 0=$cout 1=$k 2=$d 3=$s 4=$p 5=$bias 6=$cout*$cin*$k*$k 9=$act a10=0.1
input = $w,$h,$cin : -1.2,1.2
grid = k=1,2,3,5 s=1,2 d=1,2 p=0,1 bias=0,1 act=0,1 cin=1,3,4,5,8,16,17,32,64 cout=1,3,4,5,8,16,17,33,64 w=1,3,5,8,13,17,32 h=1,3,8,15
when = $w + 2*$p >= ($k-1)*$d+1 && $h + 2*$p >= ($k-1)*$d+1
sample = 2000

[conv-sg-big]
type = Convolution
param = 0=$cout 1=$k 3=$s 4=$p 5=1 6=$cout*$cin*$k*$k
input = $w,$h,$cin : -1.2,1.2
grid = k=1,3 s=1,2 p=0,1 cin=64,128,256,512 cout=64,128,255,256,512 w=7,14,28,56 h=7,14,28
when = $cin * $cout * $k * $k <= 2400000 && $w * $h * $cin <= 300000
sample = 300

[deconv-sg]
type = Deconvolution
param = 0=$cout 1=$k 2=$d 3=$s 4=$p 5=$bias 6=$cout*$cin*$k*$k 9=$act a10=0.1
input = $w,$h,$cin : -1.2,1.2
grid = k=1,2,3,4,5 s=1,2,3 d=1,2 p=0,1 bias=0,1 act=0,1 cin=1,3,4,8,9,16,17,64 cout=1,2,3,5,7,9,13,17,31,33 w=1,3,5,8,13,17 h=1,3,8,15
sample = 2000

[deconv-sg-p4]
type = Deconvolution
param = 0=$cout 1=$k 3=$s 4=$p 5=1 6=$cout*$cin*$k*$k
input = $w,$h,$cin : -1.2,1.2
grid = k=2,3,4 s=1,2 p=0,1 cin=4,8,16,64 cout=4,8,16,64 w=1,3,8,17 h=1,3,9
sample = 500

[conv3d-all]
# Conv3D vulkan (#7308): direct, 1x1x1, gemm, 3x3x3 winograd, coopmat
type = Convolution3D
param = 0=$cout 1=$k 2=$dil 3=$s 4=$p 5=$bias 6=$cout*$cin*$k*$k*$k 9=$act a10=0.1
input = $w,$h,$d,$cin : -1.2,1.2
grid = k=1,2,3 s=1,2 dil=1,2 p=0,1 bias=0,1 act=0,1 cin=1,3,4,8,16,17 cout=1,3,4,8,16,33 w=1,3,5,8,13 h=1,3,6 d=1,3,4,7
when = $w + 2*$p >= ($k-1)*$dil+1 && $h + 2*$p >= ($k-1)*$dil+1 && $d + 2*$p >= ($k-1)*$dil+1
sample = 1500

[priorbox]
# SSD / mmdetection prior boxes; outputs depend only on shapes and params, so any poison
# difference is an unwritten output element
type = PriorBox
param = a0=$mn a1=$mx a2=$ar 3=0.1 4=0.1 5=0.2 6=0.2 7=$flip 8=$clip 9=-233 10=-233 13=$off
input = $w,$h,$c : -1,1
input = $iw,$ih,3 : -1,1
grid = mn=30,60 mx=105,150 ar=2,3 flip=0,1 clip=0,1 off=0,0.5 w=1,2,3,5,10,19 h=1,2,3,5,10,19 c=1,4 iw=300,320 ih=300,320
sample = 600

[priorbox-nomax]
type = PriorBox
param = a0=$mn a2=$ar 3=0.1 4=0.1 5=0.2 6=0.2 7=$flip 8=$clip 9=-233 10=-233 13=$off
input = $w,$h,$c : -1,1
input = 300,300,3 : -1,1
grid = mn=30,60 ar=2,3 flip=0,1 clip=0,1 off=0,0.5 w=1,2,3,5,10,19 h=1,2,3,5,10,19 c=1,4
sample = 400

[priorbox-multi]
type = PriorBox
param = a0=$mn,$mn2 a1=$mx,$mx2 a2=2,3 3=0.1 4=0.1 5=0.2 6=0.2 7=$flip 8=0 9=-233 10=-233
input = $w,$h,4 : -1,1
input = 300,300,3 : -1,1
grid = mn=30,60 mn2=45,90 mx=105,150 mx2=150,195 flip=0,1 w=1,3,5,10,19 h=1,3,5,10,19
sample = 300
