# Oversized vulkan dispatches: blobs whose h or c (after packing) exceed 65535, the
# maxComputeWorkGroupCount[1/2] of NVIDIA/AMD/Intel/most mobile GPUs. #7347 virtualizes such
# dispatches; these cases check every layer family on both sides of the limit.
# Kept small in w so the naive reference stays fast. Cpu configs run too (same shapes).

[big-binaryop-h]
type = BinaryOp
param = 0=$op
input = $w,$h : -3,3
input = $w,($bh ? $h : 1) : 0.5,3
grid = op=0,2,3 bh=0,1 w=1,3,4 h=65535,65536,65540,262143,262144,262148,300001
sample = 0

[big-binaryop-c]
type = BinaryOp
param = 0=0
input = $w,1,$c : -3,3
input = 1,1,$c : -3,3
grid = w=1,2,5 c=65535,65536,65537,262144,262145,300004
sample = 0

[big-unary-c]
type = UnaryOp
param = 0=$op
input = $w,$h,$c : 0.1,3
grid = op=0,5,7 w=1,3 h=1,2 c=65535,65537,262144,262147
sample = 0

[big-reduction-rows]
# one output per row: groupCount = rows
type = Reduction
param = 0=$op 1=0 a3=$ax 4=1 5=1
input = $w,$h : -3,3
grid = op=0,3,4 ax=0 w=1,4,17,64 h=65535,65536,70000,262145
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[big-reduction-3d]
type = Reduction
param = 0=$op 1=0 a3=$ax 4=1 5=1
input = $w,$h,$c : -3,3
grid = op=0,3 ax=0,1 w=2,8 h=1,3 c=65536,70001
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[big-layernorm-rows]
type = LayerNorm
param = 0=$w 1=1e-5 2=1
input = $w,$h : -3,3
grid = w=8,64 h=65535,65536,70000,131076
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[big-rmsnorm-rows]
type = RMSNorm
param = 0=$w 1=1e-5 2=1
input = $w,$h : -3,3
grid = w=8,64 h=65535,65536,70000,131076
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[big-softmax-rows]
type = Softmax
param = 0=1 1=1
input = $w,$h : -5,5
grid = w=8,64,128 h=65535,65536,70000
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[big-groupnorm-c]
type = GroupNorm
param = 0=$g 1=$c 2=1e-5 3=1
input = $w,$h,$c : -3,3
grid = g=65536,32768 w=1,4 h=1,2 c=65536,131072
when = $c % $g == 0
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[big-instancenorm-c]
type = InstanceNorm
param = 0=$c 1=1e-5 2=1
input = $w,$h,$c : -3,3
grid = w=2,4 h=2,3 c=65536,65540,131076
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[big-conv1x1-h]
type = Convolution
param = 0=$cout 1=1 5=1 6=$cout*$cin
input = $w,$h,$cin : -1,1
grid = cout=4,8 cin=4,16 w=1,2 h=65535,65536,70001
sample = 0

[big-conv3x3-h]
type = Convolution
param = 0=$cout 1=3 4=1 5=1 6=$cout*$cin*9
input = $w,$h,$cin : -1,1
grid = cout=4,16 cin=4,16 w=1,3 h=65536,70001
sample = 0

[big-convdw-c]
type = ConvolutionDepthWise
param = 0=$c 1=3 4=1 5=1 6=$c*9 7=$c
input = $w,$h,$c : -1,1
grid = w=1,3 h=1,2 c=65536,262144,262148
sample = 0

[big-conv1d-c]
type = Convolution1D
param = 0=$cout 1=3 4=1 5=1 6=$cout*$cin*3
input = $w,$cin : -1,1
grid = cout=4,16 cin=4,16 w=65535,65537,262145
sample = 0

[big-gemm-m]
type = Gemm
param = 2=0 3=1 4=0 5=1 6=0 7=$m 8=$n 9=$k
input = $k,$m : -1,1
grid = m=65535,65536,70001,262144 n=4,16 k=4,16
sample = 0
tol = fp32:2e-4

[big-innerproduct-m]
type = InnerProduct
param = 0=$n 1=1 2=$n*$k
input = $k,$m : -1,1
grid = n=4,16 k=4,16 m=65535,65536,70001,262144
sample = 0

[big-pooling-h]
type = Pooling
param = 0=$t 1=2 2=2
input = $w,$h,$c : -3,3
grid = t=0,1 w=2,4 h=131072,140002 c=1,4
sample = 0

[big-interp-h]
type = Interp
param = 0=$t 3=$oh 4=$ow
input = $w,$h,$c : -3,3
grid = t=1,2 w=2 h=40000 c=1,4 ow=2,3 oh=70000,80001
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[big-permute-c]
type = Permute
param = 0=$o
input = $w,$h,$c : -3,3
grid = o=1,2,3,4,5 w=2,3 h=4 c=65536,70001
sample = 0

[big-concat-c]
type = Concat
param = 0=0
input = $w,$h,$c : -3,3
input = $w,$h,$c2 : -3,3
grid = w=1,2 h=1,3 c=40000,65536 c2=30000,65537
sample = 0

[big-sdpa-seq]
type = SDPA
param = 5=0
input = $e,$lq,$h : -1,1
input = $e,$lk,$h : -1,1
input = $e,$lk,$h : -1,1
grid = e=16,64 lq=65535,65537 lk=4,17 h=1,2
sample = 0
tol = fp32:2e-4

[big-rope-seq]
type = RotaryEmbed
param = 0=$il
input = $e,$l : -1,1
input = $e/2,$l : -1,1
input = $e/2,$l : -1,1
grid = il=0,1 e=16,64 l=65535,65536,262144,262148
sample = 0
