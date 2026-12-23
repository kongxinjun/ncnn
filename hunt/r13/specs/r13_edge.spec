# Round 13 fine-grained ARM64 + Vulkan edge-case matrix
# Covers LLM core ops (SDPA, RotaryEmbed, Gemm, MultiHeadAttention, MatMul) and
# multi-dim/packing corners (BinaryOp 3D/4D broadcast, Quantize/Dequantize/Requantize,
# Conv3D/Pooling3D asymmetric pad/dilation/stride, bidirectional LSTM/GRU/RNN).

[sdpa-r13-odd]
type = SDPA
param = 5=0 6=f$scale 7=0
input = $hd,$lq,$hq : -0.8,0.8
input = $hd,$lk,$hkv : -0.8,0.8
input = $hd,$lk,$hkv : -0.8,0.8
grid = hd=5,7,12,16,17,31,32,33,48,64,65 lq=1,2,3,7,15,17,33 lk=1,3,7,15,17,33,65 hq=4,8 hkv=1,2,4 scale=0,0.125
when = $hq % $hkv == 0
sample = 160
tol = fp32:2e-4

[sdpa-r13-mask2d]
type = SDPA
param = 5=1 6=0 7=0
input = $hd,$lq,$hq : -0.8,0.8
input = $hd,$lk,$hkv : -0.8,0.8
input = $hd,$lk,$hkv : -0.8,0.8
input = $lk,$lq : -2.0,0.0
grid = hd=7,16,32,33,64 lq=1,3,15,17 lk=1,3,15,17,33 hq=4,8 hkv=1,2,4
when = $hq % $hkv == 0
sample = 80
tol = fp32:2e-4

[sdpa-r13-mask3d]
type = SDPA
param = 5=1 6=0 7=0
input = $hd,$lq,$hq : -0.8,0.8
input = $hd,$lk,$hkv : -0.8,0.8
input = $hd,$lk,$hkv : -0.8,0.8
input = $lk,$lq,$hm : -2.0,0.0
grid = hd=8,16,32,33 lq=1,3,17 lk=3,17,33 hq=4,8 hkv=2,4 hm=1,4,8
when = $hq % $hkv == 0 && ($hm == 1 || $hm == $hq)
sample = 60
tol = fp32:2e-4

[rope-r13-3d]
type = RotaryEmbed
param = 0=$interleaved
input = $d,$seq,$h : -1.0,1.0
input = $d/2,$seq : -1.0,1.0
input = $d/2,$seq : -1.0,1.0
grid = d=2,4,6,8,10,14,16,18,30,32,34,62,64,66 seq=1,2,3,7,15,17,33 h=1,3,4,7,8,12 interleaved=0,1
sample = 120

[rope-r13-2d]
type = RotaryEmbed
param = 0=$interleaved
input = $d,$seq : -1.0,1.0
input = $d/2,$seq : -1.0,1.0
input = $d/2,$seq : -1.0,1.0
grid = d=2,6,8,14,16,30,34,64 seq=1,3,7,15,33 interleaved=0,1
sample = 64

[gemm-r13-dyn]
type = Gemm
param = 0=f$alpha 1=f$beta 2=$tA 3=$tB 14=$oT
input = $tA ? $M : $K,$tA ? $K : $M : -1.0,1.0
input = $tB ? $K : $N,$tB ? $N : $K : -1.0,1.0
grid = M=1,3,4,7,8,15,17,33 N=1,3,4,7,8,15,17,33 K=1,3,4,7,8,15,17,33 tA=0,1 tB=0,1 oT=0,1 alpha=1.0,0.5 beta=1.0
sample = 120

[gemm-r13-constB-C]
type = Gemm
param = 0=f$alpha 1=f$beta 2=$tA 3=$tB 5=1 6=1 7=$M 8=$N 9=$K 10=$bC 14=$oT
input = $tA ? $M : $K,$tA ? $K : $M : -1.0,1.0
grid = M=1,3,7,8,17 N=1,3,7,8,15,17,33 K=1,3,7,8,15,17,33 tA=0,1 tB=0,1 oT=0,1 bC=0,1,2,3,4 alpha=0.75,1.0 beta=1.5,0.0
sample = 120

[mha-r13]
type = MultiHeadAttention
param = 0=$d 1=$h 2=$d*$d
input = $d,$seq : -0.8,0.8
grid = d=8,12,16,24,32,48 h=1,2,3,4,8 seq=1,3,7,15,17
when = $d % $h == 0
sample = 60

[matmul-r13-3d]
type = MatMul
param = 0=$tB
input = $K,$M,$C : -1.0,1.0
input = $tB ? $K : $N,$tB ? $N : $K,$Cb : -1.0,1.0
grid = M=1,3,7,8,17 N=1,3,7,8,17 K=1,3,7,8,17 C=1,3,4,7,8 Cb=1,3,4,7,8 tB=0,1
when = $Cb == 1 || $Cb == $C
sample = 80

[binop-r13-bcast3d]
type = BinaryOp
param = 0=$op
input = $w1,$h1,$c1 : 0.2,2.0
input = $w2,$h2,$c2 : 0.2,2.0
grid = op=0,1,2,3,4,5,7,8,9 w1=1,3,4,7,8 h1=1,3,4,7 c1=1,3,4,7,8,12 w2=1,3,4,7,8 h2=1,3,4,7 c2=1,3,4,7,8,12
when = ($w1 == $w2 || $w1 == 1 || $w2 == 1) && ($h1 == $h2 || $h1 == 1 || $h2 == 1) && ($c1 == $c2 || $c1 == 1 || $c2 == 1)
sample = 140

[binop-r13-bcast4d]
type = BinaryOp
param = 0=$op
input = $w1,$h1,$d1,$c1 : 0.2,2.0
input = $w2,$h2,$d2,$c2 : 0.2,2.0
grid = op=0,1,2,3 w1=1,3,4 h1=1,3,4 d1=1,3,4 c1=1,3,4,8 w2=1,3,4 h2=1,3,4 d2=1,3,4 c2=1,3,4,8
when = ($w1 == $w2 || $w1 == 1 || $w2 == 1) && ($h1 == $h2 || $h1 == 1 || $h2 == 1) && ($d1 == $d2 || $d1 == 1 || $d2 == 1) && ($c1 == $c2 || $c1 == 1 || $c2 == 1)
sample = 80

[quantize-r13]
type = Quantize
param = 0=$sd
input = $w,$h,$c : -2.0,2.0
grid = w=1,3,4,7,8,15,17 h=1,3,4,7 c=1,3,4,5,7,8,12,15,16 sd=1,3,4,5,7,8,12,15,16
when = $sd == 1 || $sd == $c
sample = 80

[conv3d-r13]
type = Convolution3D
param = 0=$co 1=$k 2=$d 3=$s 4=$p 14=$pr 15=$pb 16=$pf 5=$bias 6=$co*$ci*$k*$k*$k
input = $w,$h,$dep,$ci : -1.0,1.0
grid = w=4,5,7,8 h=4,5,7 dep=3,4,5,7 ci=1,3,4,7,8 co=1,3,4,7,8 k=1,2,3 d=1,2 s=1,2 p=0,1 pr=0,1 pb=0,1 pf=0,1 bias=0,1
when = $w + $p + $pr >= ($k - 1) * $d + 1 && $h + $p + $pb >= ($k - 1) * $d + 1 && $dep + $p + $p >= ($k - 1) * $d + 1
sample = 80

[pool3d-r13]
type = Pooling3D
param = 0=$pt 1=$k 2=$s 3=$p 13=$pr 14=$pb 15=$pf 5=$ceil
input = $w,$h,$dep,$c : -1.0,1.0
grid = w=3,4,5,7,8 h=3,4,5,7 dep=3,4,5,7 c=1,3,4,7,8 pt=0,1 k=2,3 s=1,2 p=0,1 pr=0,1 pb=0,1 pf=0,1 ceil=0,1
sample = 80

[lstm-r13]
type = LSTM
param = 0=$hid 1=4*$hid*$in*(1+($dir==2?1:0)) 2=$dir
input = $in,$T : -0.5,0.5
grid = in=1,3,4,7,8,15,16 hid=1,3,4,7,8,15,16 T=1,2,3,5,11 dir=0,1,2
sample = 60

[gru-r13]
type = GRU
param = 0=$hid 1=3*$hid*$in*(1+($dir==2?1:0)) 2=$dir
input = $in,$T : -0.5,0.5
grid = in=1,3,4,7,8,15 hid=1,3,4,7,8,15 T=1,2,3,5,11 dir=0,1,2
sample = 60

[rnn-r13]
type = RNN
param = 0=$hid 1=$hid*$in*(1+($dir==2?1:0)) 2=$dir
input = $in,$T : -0.5,0.5
grid = in=1,3,4,7,8,15 hid=1,3,4,7,8,15 T=1,2,3,5,11 dir=0,1,2
sample = 60
