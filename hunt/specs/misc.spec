# Element-wise, reduction, pooling, resampling, normalization and shape layers.
# Inputs cover dims 1-4, tails off the 4/8/16 packing, 1-element sides and wide value ranges.

[binaryop-3d]
type = BinaryOp
param = 0=$op
input = $w,$h,$c : ($op == 6 ? 0.1 : -3), 3
input = ($bw ? $w : 1), ($bh ? $h : 1), ($bc ? $c : 1) : ($op == 3 || $op == 8 ? 0.5 : -3), 3
grid = op=0,1,2,3,4,5,6,7,8,10,11 bw=0,1 bh=0,1 bc=0,1 w=1,3,4,8,16,17 h=1,5,16 c=1,3,4,8,16,17
sample = 1200

[binaryop-rank]
# operands of different rank (docs/developer-guide/binaryop-broadcasting.md): the lower-rank
# blob must match the axes it is aligned to exactly; size-1 broadcasting inside it is not
# defined for implicit broadcast (pnnx inserts a reshape to make it explicit)
type = BinaryOp
param = 0=$op
input = $w,$h,$c : -3,3
input = $h, $c : 0.5,3
grid = op=0,1,2,3,4,5 w=1,4,7,16,17,32 h=1,3,8,16 c=1,4,8,16,17
sample = 400

[binaryop-rank1]
type = BinaryOp
param = 0=$op
input = $w,$h,$c : -3,3
input = ($bc ? $c : $w) : 0.5,3
grid = op=0,1,2,3,4,5 bc=0,1 w=1,4,7,16,17,32 h=1,3,8,16 c=1,4,8,16,17
sample = 300

[binaryop-4d]
type = BinaryOp
param = 0=$op
input = $w,$h,$d,$c : -3,3
input = ($bw ? $w : 1), ($bh ? $h : 1), ($bd ? $d : 1), ($bc ? $c : 1) : 0.5,3
grid = op=0,1,2,3,4,5 bw=0,1 bh=0,1 bd=0,1 bc=0,1 w=1,4,7,16 h=1,3,8 d=1,2,5 c=1,4,8,16,17
sample = 800

[binaryop-scalar]
type = BinaryOp
param = 0=$op 1=1 2=f$b
input = $w,$h,$c : ($op == 6 ? 0.1 : -3), 3
grid = op=0,1,2,3,4,5,6,7,8,9,10,11 b=0.5,-2.5,3 w=1,4,7,16,17 h=1,3,8 c=1,4,8,16,17
# pow with a negative base is a documented limitation of the simd pow (nihui, #4199)
when = !($op == 9 && $b < 0)
sample = 400

[unaryop]
# all 28 ops; each op only gets ranges inside its domain and, for exp-like ops, inside the fp16 range
type = UnaryOp
param = 0=$op
input = $w,$h,$c : $lo,$hi
grid = op=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27 lo=-1,0.001,-60,1 hi=0.99,1,10,60 w=1,4,7,16,17,64 h=1,3,8 c=1,4,8,16,17
when = $lo < $hi && (($op == 5 || $op == 6 || $op == 8 || $op == 17) ? $lo > 0 : 1) && (($op == 12 || $op == 13) ? $hi <= 1 && $lo >= -1 : 1) && ($op == 26 ? $hi < 1 && $lo > -1 : 1) && ($op == 25 ? $lo >= 1 : 1) && ($op == 27 ? $lo >= -1 : 1) && (($op == 7 || $op == 21 || $op == 22 || $op == 24) ? $hi <= 10 && $lo >= -1 : 1)
sample = 1500
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[activation]
type = ReLU
param = 0=f$slope
input = $w,$h,$c : -10,10
grid = slope=0,0.1 w=1,4,7,16,17,64 h=1,3,8 c=1,4,8,16,17,33
sample = 200

[sigmoid]
type = Sigmoid
param = 0=0
input = $w,$h,$c : -$r,$r
grid = r=5,100 w=1,4,7,16,17,64 h=1,3,8 c=1,4,8,16,17
sample = 150

[swish]
type = Swish
param = 0=0
input = $w,$h,$c : -$r,$r
grid = r=5,100 w=1,4,7,16,17,64 h=1,3,8 c=1,4,8,16,17
sample = 150

[mish]
type = Mish
param = 0=0
input = $w,$h,$c : -$r,$r
grid = r=5,100 w=1,4,7,16,17,64 h=1,3,8 c=1,4,8,16,17
sample = 150
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[gelu]
type = GELU
param = 0=$fast
input = $w,$h,$c : -$r,$r
grid = fast=0,1 r=5,30 w=1,4,7,16,17,64 h=1,3,8 c=1,4,8,16,17
sample = 200
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[celu]
type = CELU
param = 0=f$alpha
input = $w,$h,$c : -$r,$r
grid = alpha=1,0.5,2.5 r=5,60 w=1,4,7,8,15,16,17,64 h=1,3,8 c=1,4,8,16,17,33
sample = 300
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[elu]
type = ELU
param = 0=f$alpha
input = $w,$h,$c : -$r,$r
grid = alpha=1,0.5 r=5,60 w=1,4,7,16,17 h=1,3,8 c=1,4,8,16,17
sample = 150

[hardswish]
type = HardSwish
param = 0=f$a 1=f$b
input = $w,$h,$c : -6,6
grid = a=0.166667,0.2 b=0.5 w=1,4,7,16,17 h=1,3,8 c=1,4,8,16,17
sample = 150

[hardsigmoid]
type = HardSigmoid
param = 0=f$a 1=f$b
input = $w,$h,$c : -6,6
grid = a=0.166667,0.2 b=0.5 w=1,4,7,16,17 h=1,3,8 c=1,4,8,16,17
sample = 150

[clip]
type = Clip
param = 0=f$lo 1=f$hi
input = $w,$h,$c : -10,10
grid = lo=-1,0 hi=1,6 w=1,4,7,16,17 h=1,3,8 c=1,4,8,16,17
sample = 150

[softplus]
type = Softplus
param = 0=0
input = $w,$h,$c : -$r,$r
grid = r=5,30,100 w=1,4,7,16,17 h=1,3,8 c=1,4,8,16,17
sample = 150
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[prelu]
type = PReLU
param = 0=$n
input = $w,$h,$c : -5,5
grid = n=1,$c w=1,4,7,16,17 h=1,3,8 c=1,4,8,16,17,33
sample = 200

[batchnorm]
type = BatchNorm
param = 0=$c 1=f$eps
input = $w,$h,$c : -5,5
w2 = u 0.1 1.5
grid = eps=0,1e-5 w=1,4,7,16,17 h=1,3,8 c=1,3,4,8,16,17,33
sample = 200

[instancenorm]
type = InstanceNorm
param = 0=$c 1=f$eps 2=$affine
input = $w,$h,$c : $lo,$hi
grid = eps=1e-6,1e-5 affine=0,1 w=1,4,7,16,17,64 h=1,3,8,33 c=1,3,4,8,16,17,33 lo=-3,90 hi=3,110
when = $lo < $hi && $w*$h > 1
sample = 400
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[groupnorm]
type = GroupNorm
param = 0=$g 1=$c 2=f$eps 3=$affine
input = $w,$h,$c : $lo,$hi
grid = g=1,2,4,8,16,32 eps=1e-6,1e-5 affine=0,1 w=1,4,7,16,17 h=1,3,8 c=4,8,16,17,32,64 lo=-3,90 hi=3,110
when = $c % $g == 0 && $lo < $hi
sample = 400
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[lrn]
type = LRN
param = 0=$region 1=$size 2=f$alpha 3=0.75 4=f$bias
input = $w,$h,$c : -$r,$r
grid = region=0,1 size=3,5 alpha=1e-4,1 bias=1,2 r=1,30 w=1,4,7,16,17 h=1,3,8 c=1,4,8,16,17
sample = 300
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[pooling2d]
type = Pooling
param = 0=$t 1=$k 11=$k 2=$s 12=$s 3=$p 13=$p 14=$p 15=$p 5=$pm 6=$inc
input = $w,$h,$c : -5,5
grid = t=0,1 k=1,2,3,5 s=1,2,3 p=0,1 pm=0,1,2,3 inc=0,1 w=1,4,7,9,16,17,27 h=1,3,8,13 c=1,3,4,8,16,17,33
when = $p < $k && ($pm >= 2 || ($w + 2*$p >= $k && $h + 2*$p >= $k))
sample = 1500

[pooling2d-global]
type = Pooling
param = 0=$t 4=1 7=$adaptive 8=$ow 18=$oh
input = $w,$h,$c : -5,5
grid = t=0,1 adaptive=0,1 ow=1,2,3,7 oh=1,2,5 w=1,4,7,16,17,33 h=1,3,8,13 c=1,3,4,8,16,17,33
when = $adaptive == 1 || ($ow == 1 && $oh == 1)
sample = 400

[pooling2d-adaptive]
type = Pooling
param = 0=$t 7=1 8=$ow 18=$oh
input = $w,$h,$c : -5,5
grid = t=0,1 ow=1,2,3,5,7 oh=1,2,5 w=1,4,7,16,17,33 h=1,3,8,13 c=1,3,4,8,16,17
sample = 400

[pooling1d]
type = Pooling1D
param = 0=$t 1=$k 2=$s 3=$p 14=$p 5=$pm 6=$inc
input = $w,$c : -5,5
grid = t=0,1 k=1,2,3,5 s=1,2,3 p=0,1 pm=0,1,2,3 inc=0,1 w=1,4,7,9,16,17,64 c=1,3,4,8,16,17,33
when = $p < $k && ($pm >= 2 || $w + 2*$p >= $k)
sample = 800

[pooling3d]
type = Pooling3D
param = 0=$t 1=$k 2=$s 3=$p 5=$pm 6=$inc
input = $w,$h,$dd,$c : -5,5
grid = t=0,1 k=1,2,3 s=1,2 p=0,1 pm=0,1,2,3 inc=0,1 w=1,4,7,9 h=1,3,8 dd=1,2,5 c=1,3,4,8,16,17
when = $p < $k && ($pm >= 2 || ($w + 2*$p >= $k && $h + 2*$p >= $k && $dd + 2*$p >= $k))
sample = 800

[reduction-3d]
type = Reduction
param = 0=$op 1=$all 2=f$coeff a3=$ax 4=$keep 5=1
input = $w,$h,$c : ($op == 9 || $op == 6 ? 0.5 : -3), ($op == 6 ? 1.5 : 3)
grid = op=0,1,2,3,4,5,6,7,8,9,10 all=0,1 coeff=1,0.5 ax=0,1,2,-1 keep=0,1 w=1,4,7,16,17,33 h=1,3,8,16 c=1,3,4,8,16,17
sample = 1500
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[reduction-2d]
type = Reduction
param = 0=$op 1=$all a3=$ax 4=$keep 5=1
input = $w,$h : ($op == 9 || $op == 6 ? 0.5 : -3), ($op == 6 ? 1.5 : 3)
grid = op=0,1,2,3,4,5,6,7,8,9,10 all=0,1 ax=0,1 keep=0,1 w=1,4,7,16,17,33,1000 h=1,3,8,16,17
sample = 800
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[reduction-4d]
type = Reduction
param = 0=$op 1=0 a3=$ax 4=$keep 5=1
input = $w,$h,$d,$c : -3,3
grid = op=0,3,4,8,10 ax=0,1,2,3 keep=0,1 w=1,4,7,16 h=1,3,8 d=1,2,5 c=1,4,8,16,17
sample = 500
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[interp-3d]
type = Interp
param = 0=$t 3=$oh 4=$ow 6=$ac
input = $w,$h,$c : -5,5
grid = t=1,2,3 ac=0,1 ow=1,2,3,7,16,17,33,64 oh=1,3,8,13 w=1,2,4,7,16,17 h=1,3,8 c=1,3,4,8,16,17
sample = 1200
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[interp-scale]
type = Interp
param = 0=$t 1=f$sh 2=f$sw 6=$ac
input = $w,$h,$c : -5,5
grid = t=1,2,3 ac=0,1 sh=0.5,2,1.5,3 sw=0.5,2,1.7,4 w=1,2,4,7,16,17 h=1,3,8 c=1,4,8,16,17
sample = 600
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[interp-2d]
# 2d input is resized along w only
type = Interp
param = 0=$t 4=$ow 6=$ac
input = $w,$h : -5,5
grid = t=1,2,3 ac=0,1 ow=1,3,7,16,33 w=1,2,4,7,16,17 h=1,3,4,8,16,17
sample = 300
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[interp-1d]
type = Interp
param = 0=$t 4=$ow 6=$ac
input = $w : -5,5
grid = t=1,2,3 ac=0,1 ow=1,3,7,16,33 w=1,2,4,7,16,17
sample = 0
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[softmax-axis]
type = Softmax
param = 0=$axis 1=1
input = $w,$h,$d,$c : -10,10
grid = axis=0,1,2,3 w=1,4,7,16,17 h=1,3,8 d=1,2,5 c=1,4,8,16,17
sample = 300
tol = fp16s:0.01 fp16a:0.03 bf16:0.03

[cumsum]
type = CumulativeSum
param = 0=$axis
input = $w,$h,$c : -2,2
grid = axis=0,1,2,-1 w=1,4,7,16,17,100 h=1,3,8,17 c=1,4,8,16,17
sample = 300
tol = fp32:5e-4 fp16s:0.01 fp16a:0.03 bf16:0.03

[eltwise]
type = Eltwise
param = 0=$op a1=$c0,$c1
input = $w,$h,$c : -3,3
input = $w,$h,$c : -3,3
grid = op=0,1,2 c0=1,0.5 c1=1,-2 w=1,4,7,16,17 h=1,3,8 c=1,4,8,16,17
sample = 300

[concat-3d]
type = Concat
param = 0=$axis
input = ($axis == 2 ? $w : $w), $h, $c : -3,3
input = ($axis == 2 ? $w2 : $w), ($axis == 1 ? $w2 : $h), ($axis == 0 ? $w2 : $c) : -3,3
grid = axis=0,1,2 w=1,4,7,16,17 h=1,3,8 c=1,3,4,8,16,17 w2=1,3,4,8,9
sample = 500

[slice-3d]
type = Slice
param = a0=-233,-233 1=$axis
input = $w,$h,$c : -3,3
outs = 2
grid = axis=0,1,2 w=2,4,8,16,18,34 h=2,4,8,6 c=2,4,8,16,18,34
sample = 300

[permute-3d]
type = Permute
param = 0=$o
input = $w,$h,$c : -3,3
grid = o=0,1,2,3,4,5 w=1,3,4,7,16,17 h=1,3,4,8,17 c=1,3,4,8,16,17
sample = 500

[permute-4d]
type = Permute
param = 0=$o
input = $w,$h,$d,$c : -3,3
grid = o=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 w=1,3,4,8,17 h=1,4,5 d=1,2,4 c=1,4,8,16,17
sample = 800

[padding-3d]
type = Padding
param = 0=$t 1=$b 2=$l 3=$r 4=$mode 5=f$v 7=$f 8=$bh
input = $w,$h,$c : -3,3
grid = t=0,1,2 b=0,1,3 l=0,1,2 r=0,2 mode=0,1,2 v=0,1.5 f=0,1,4 bh=0,1,3 w=3,4,7,16,17 h=3,8 c=1,3,4,8,16,17
when = $mode == 0 || ($t < $h && $b < $h && $l < $w && $r < $w && $f == 0 && $bh == 0)
sample = 800

[shufflechannel]
type = ShuffleChannel
param = 0=$g 1=$rev
input = $w,$h,$c : -3,3
grid = g=1,2,3,4,8 rev=0,1 w=1,4,7,16 h=1,3,8 c=4,6,8,12,16,24,32,48
when = $c % $g == 0
sample = 300

[pixelshuffle]
type = PixelShuffle
param = 0=$r 1=$mode
input = $w,$h,$c*$r*$r : -3,3
grid = r=1,2,3,4 mode=0,1 w=1,4,7,16 h=1,3,8 c=1,2,3,4,8,16,17
sample = 300

[reshape-permute]
type = Reshape
param = 0=$nw 1=$nh 2=$nc 3=1
input = $w,$h,$c : -3,3
grid = w=4,8,6 h=2,4,6 c=4,8,6,16 nw=-1 nh=2,4 nc=1,2,4
when = ($w*$h*$c) % ($nh*$nc) == 0
sample = 0
