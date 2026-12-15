# Round 12: the fused Vulkan norm / softmax / reduction code as merged (#7392 #7393 #7395 #7396
# #7397 #7394, 2026-12-11), aimed at the branch conditions in the layer sources:
# - LayerNorm / RMSNorm / GroupNorm / InstanceNorm split the reduction over tiles of
#   local_size_x * 8 (1024 with 128 lanes) when tiles >= wave and groups < wave, wave =
#   min_subgroup_size (32 on NVIDIA, 4 on Apple): NVIDIA needs extents >= 32768 with < 32 groups,
#   which round 11's vknew.spec (widest 16385) never reached;
# - fp16 / bf16 packed without 16-bit storage applies the norm per 32-bit word, two halves of a word
#   can belong to two rows (odd widths) or to cstep padding (3d blobs with padded channels);
# - Softmax picks tiled / strided split / strided online / linear dispatch from extent, stride,
#   prefer_shader_local_memory and maxComputeWorkGroupCount; run also with
#   NCNN_FAKE_PREFER_SLM=0 (the mobile gpu branch) and NCNN_FAKE_MAX_WG_COUNT=256 / 65535
#   (patches/gpu_caps.patch) so the linear and virtualized dispatches run on small blobs.
# Inputs with an offset (center $m) check the shifted / centered sums.

[ln-split]
type = LayerNorm
param = 0=$w 1=$eps 2=$affine
input = $w,$h,$c : $m-$r,$m+$r
grid = w=4095,4096,4097,8191,8193,32767,32768,32769,40001,65537,131073 h=1,2,3,5,31,32,33 c=1,2,3 affine=0,1 eps=1e-5,1e-2 m=0,50 r=1,30
when = $w * $h * $c <= 2200000
sample = 700
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[ln-split-plane]
# affine over w*h of a 3d blob, and over w*h of a 4d blob (one group per d)
type = LayerNorm
param = 0=$w*$h 1=1e-5 2=$affine
input = $w,$h,$c : -3,3
grid = w=63,64,65,255,257,1023,1025 h=33,64,65,129 c=1,2,3,5 affine=0,1
when = $w * $h * $c <= 2200000
sample = 300
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[ln-4d]
type = LayerNorm
param = 0=($aw?$w*$h:$w) 1=1e-5 2=1
input = $w,$h,$d,$c : -3,3
grid = w=1,3,4,7,33,129,4097 h=1,2,3,5 d=1,2,3,7 c=1,2,3,4,5 aw=0,1
when = $w * $h * $d * $c <= 1200000
sample = 400
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[rms-split]
type = RMSNorm
param = 0=$w 1=$eps 2=$affine
input = $w,$h,$c : $m-$r,$m+$r
grid = w=4095,4096,4097,8193,32767,32768,32769,40001,65537,131073 h=1,2,3,5,31,32,33 c=1,2,3 affine=0,1 eps=1e-6,1e-2 m=0,50 r=1,30
when = $w * $h * $c <= 2200000
sample = 700
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[rms-4d]
type = RMSNorm
param = 0=($aw?$w*$h:$w) 1=1e-6 2=1
input = $w,$h,$d,$c : -3,3
grid = w=1,3,4,7,33,129,4097 h=1,2,3,5 d=1,2,3,7 c=1,2,3,4,5 aw=0,1
when = $w * $h * $d * $c <= 1200000
sample = 400
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[gn-split]
# few groups, large planes: split reduction; channels off the pack4 grid
type = GroupNorm
param = 0=$g 1=$c 2=$eps 3=$affine
input = $w,$h,$c : $m-$r,$m+$r
grid = g=1,2,3,5,31,32,33 c=3,5,6,7,31,32,33,64,66,99 w=64,129,256,1023 h=33,64,129,257 affine=0,1 eps=1e-5,1e-2 m=0,20 r=1,10
when = $c % $g == 0 && $w * $h * $c <= 3000000
sample = 700
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[gn-2d1d]
type = GroupNorm
param = 0=$g 1=$c 2=1e-5 3=1
input = $w,$c : -3,3
grid = g=1,2,3,31,32,33 c=3,6,31,32,33,64,66,96,99 w=1,2,3,4,5,4097,32769
when = $c % $g == 0 && $w * $c <= 3000000
sample = 300
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[gn-4d-big]
type = GroupNorm
param = 0=$g 1=$c 2=1e-5 3=1
input = $w,$h,$d,$c : -3,3
grid = g=1,2,3,5 c=3,5,6,10,15 w=17,64,129 h=17,64 d=3,9,33
when = $c % $g == 0 && $w * $h * $d * $c <= 3000000
sample = 200
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[in-split]
type = InstanceNorm
param = 0=$c 1=$eps 2=$affine
input = $w,$h,$c : $m-$r,$m+$r
grid = c=1,2,3,5,7,31,32,33 w=64,129,255,256,1024,2049 h=32,33,129,256 affine=0,1 eps=1e-5,1e-2 m=0,20 r=1,10
when = $w * $h * $c <= 3000000
sample = 600
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[sm-tile]
# extents around the tile size (threads * 8 = 512 with 64 lanes) and its multiples, all axes
type = Softmax
param = 0=$axis 1=1
input = $w,$h,$c : -$r,$r
grid = axis=0,1,2 w=511,512,513,1023,1025,4095,4096,4097,8193,65537 h=1,2,3,5,7 c=1,2,3,5 r=1,30
when = $w * $h * $c <= 2000000
sample = 700
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[sm-stride]
# long strided axes (h and c) with odd and even inner sizes: packed words with odd strides
type = Softmax
param = 0=$axis 1=1
input = $w,$h,$c : -10,10
grid = axis=1,2 w=1,2,3,5,7,63,65 h=511,513,1025,4097,8193 c=1,2,3,5,511,513,1025
when = $w * $h * $c <= 2000000
sample = 600
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[sm-4d-long]
type = Softmax
param = 0=$axis 1=1
input = $w,$h,$d,$c : -10,10
grid = axis=0,1,2,3 w=1,3,7,513 h=1,3,513 d=1,3,513 c=1,3,5
when = $w * $h * $d * $c <= 1500000
sample = 500
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[sm-many-rows]
# many short rows: dispatch counts past 65535 (with NCNN_FAKE_MAX_WG_COUNT, past the fake limit)
type = Softmax
param = 0=$axis 1=1
input = $w,$h : -10,10
grid = axis=0,1 w=1,2,3,4,5,9,17 h=65535,65536,65537,131073,300001
when = $w * $h <= 2000000
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[red-split]
# contiguous reductions over long slices with few rows (split slices), all ops
type = Reduction
param = 0=$op 1=0 2=1.0 a3=$ax 4=$keep 5=1
input = $w,$h,$c : ($op == 9 || $op == 6 ? 0.9 : -3), ($op == 6 ? 1.1 : 3)
grid = op=0,1,2,3,4,5,6,7,8,9,10 ax=2,1 keep=0,1 w=4095,4097,32767,32769,65537,262145 h=1,2,3,5,33 c=1,2,3
when = $w * $h * $c <= 2200000
sample = 800
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[red-channel]
# reductions over the channel axis (reduction_channel.comp) with pack4 tails
type = Reduction
param = 0=$op 1=0 2=1.0 a3=$ax 4=$keep 5=1
input = $w,$h,$c : ($op == 9 || $op == 6 ? 0.9 : -3), ($op == 6 ? 1.1 : 3)
grid = op=0,1,2,3,4,5,7,8,10 ax=0 keep=0,1 w=1,3,4,17,129,1025 h=1,3,4,17,65 c=1,2,3,5,7,9,31,33,513,4097
when = $w * $h * $c <= 2200000
sample = 800
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[red-many-rows]
type = Reduction
param = 0=$op 1=0 2=1.0 a3=0 4=$keep 5=1
input = $w,$h : -3,3
grid = op=0,3,4,8 keep=0,1 w=1,2,3,5,17 h=65535,65537,131073,300001
when = $w * $h <= 2000000
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03
