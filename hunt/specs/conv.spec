# Convolution family sweeps. Shapes include non-4/8/16 channel tails, 1-pixel sides and odd sizes;
# kernels/strides/dilations/pads cover the direct, im2col-gemm, winograd and 1x1 paths.
# Param ids: docs/developer-guide/operators.md

[conv2d]
type = Convolution
param = 0=$cout 1=$k 2=$d 3=$s 4=$p 5=$bias 6=$cout*$cin*$k*$k 9=$act 11=$k 12=$d 13=$s 14=$p
input = $w,$h,$cin
grid = k=1,2,3,5,7 s=1,2,3 d=1,2 p=0,1,-233 bias=0,1 act=0,1,4 cin=1,3,4,8,15,16,17,24,33,64 cout=1,4,7,8,16,17,32,48 w=1,2,5,7,13,16,23 h=1,3,8,11
when = ($w + 2*max($p,0)) >= ($k-1)*$d+1 && ($h + 2*max($p,0)) >= ($k-1)*$d+1
sample = 1500

# activation params: 1 leakyrelu(slope) 2 clip(min,max) 3 sigmoid 4 relu6? (see layer) 5 mish 6 hardswish
[conv2d-act]
type = Convolution
param = 0=$cout 1=3 4=1 5=1 6=$cout*$cin*9 9=$act a10=0.1,6.0
input = 9,7,$cin : -4,4
grid = act=1,2,3,4,5,6 cin=4,16,17 cout=8,16,9
sample = 0

# large K (input channels x kernel) for split-K / tiled gemm paths
[conv2d-bigk]
type = Convolution
param = 0=$cout 1=$k 5=1 6=$cout*$cin*$k*$k 4=$p
input = $w,$h,$cin : -1,1
grid = k=1,3 p=0,1 cin=256,512,1023 cout=16,33,128 w=3,7,14 h=2,7
sample = 60

[conv2d-asym]
type = Convolution
param = 0=$cout 1=$kw 11=$kh 3=$sw 13=$sh 4=$pl 15=$pr 14=$pt 16=$pb 5=1 6=$cout*$cin*$kw*$kh 18=f$pv
input = $w,$h,$cin
grid = kw=1,3,5 kh=1,3 sw=1,2 sh=1,2 pl=0,1,2 pr=0,1 pt=0,2 pb=0,1 pv=0,0.5 cin=3,8,16 cout=8,13 w=6,9 h=5,8
sample = 300

[conv2d-int8]
type = Convolution
param = 0=$cout 1=$k 3=$s 4=$p 5=1 6=$cout*$cin*$k*$k 8=$q 9=$act
input = $w,$h,$cin
w2 = qs 0
w3 = qin
w4 = c 12.0
grid = q=1,101 act=0,1 k=1,3,5 s=1,2 p=0,1 cin=1,3,8,15,16,17,32,64 cout=1,4,8,16,17,31,64 w=1,4,7,15,16 h=3,8
when = $w + 2*$p >= $k && $h + 2*$p >= $k
sample = 800
tol = fp32:0.02 fp16s:0.03 fp16a:0.05 bf16:0.05

[convdw2d]
type = ConvolutionDepthWise
param = 0=$c*$m 1=$k 2=$d 3=$s 4=$p 5=1 6=$c*$m*$c/$g*$k*$k 7=$g 9=$act
input = $w,$h,$c
# g == c is depthwise, g < c grouped convolution (m = channel multiplier)
grid = g=1,2,3,4,8,16,17,32,64 c=4,8,16,17,32,64 m=1,2 k=1,3,5 s=1,2 d=1,2 p=0,1,2 act=0,1 w=1,5,9,16,27 h=1,6,13
when = $c % $g == 0 && ($c*$m) % $g == 0 && $w + 2*$p >= ($k-1)*$d+1 && $h + 2*$p >= ($k-1)*$d+1
sample = 1500

[convdw2d-int8]
type = ConvolutionDepthWise
param = 0=$c 1=$k 3=$s 4=$p 5=1 6=$c*$c/$g*$k*$k 7=$g 8=$q
input = $w,$h,$c
w2 = qs 0
w3 = qin
w4 = c 12.0
grid = q=1,101 g=1,2,4,8,16,17,32 c=8,16,17,32,64 k=3,5 s=1,2 p=1 w=5,8,15,16 h=4,9
when = $c % $g == 0
sample = 500
tol = fp32:0.02 fp16s:0.03 fp16a:0.05 bf16:0.05

[convdw2d-int8-s8]
# int8 weights as ncnn2int8 writes them (elemsize 1) with per-group scales
type = ConvolutionDepthWise
param = 0=$c*$m 1=$k 3=$s 4=$p 5=1 6=$c*$m*$c/$g*$k*$k 7=$g 8=$q 9=$act
input = $w,$h,$c
w0 = s8
w2 = u 50 150
w3 = qin
w4 = c 12.0
grid = q=1,101 act=0,1 m=1,2 g=1,2,3,4,8,16,17,32 c=8,16,17,24,32,48,64 k=1,3,5 s=1,2 p=1 w=5,8,15,16 h=4,9
when = $c % $g == 0 && ($c*$m) % $g == 0
sample = 700
tol = fp32:0.02 fp16s:0.03 fp16a:0.05 bf16:0.05

[conv2d-int8-s8]
type = Convolution
param = 0=$cout 1=$k 3=$s 4=$p 5=1 6=$cout*$cin*$k*$k 8=$q 9=$act
input = $w,$h,$cin
w0 = s8
w2 = u 50 150
w3 = qin
w4 = c 12.0
grid = q=1,101 act=0,1 k=1,3 s=1,2 p=0,1 cin=1,3,8,16,17,32,64 cout=1,4,8,16,17,32,64 w=1,4,7,16 h=3,8
when = $w + 2*$p >= $k && $h + 2*$p >= $k
sample = 500
tol = fp32:0.02 fp16s:0.03 fp16a:0.05 bf16:0.05

[deconv2d]
type = Deconvolution
param = 0=$cout 1=$k 2=$d 3=$s 4=$p 5=1 6=$cout*$cin*$k*$k 9=$act 18=$op 19=$op
input = $w,$h,$cin
grid = k=1,2,3,4,5 s=1,2,3 d=1,2 p=0,1 op=0,1 act=0,1 cin=1,3,4,8,15,16,17,32 cout=1,4,8,13,16,17,32 w=1,3,7,16 h=1,4,9
when = $op < $s
sample = 1200

[deconvdw2d]
type = DeconvolutionDepthWise
param = 0=$c*$m 1=$k 2=$d 3=$s 4=$p 5=1 6=$c*$m*$c/$g*$k*$k 7=$g 9=$act
input = $w,$h,$c
grid = g=1,2,4,8,16,17,32 c=4,8,16,17,32 m=1,2 k=2,3,4 s=1,2 d=1,2 p=0,1 act=0,1 w=1,5,9,16 h=1,6
when = $c % $g == 0 && ($c*$m) % $g == 0
sample = 900

[deconv2d-outsize]
type = Deconvolution
param = 0=$cout 1=$k 3=$s 5=1 6=$cout*$cin*$k*$k 20=($w-1)*$s+$k-$x 21=($h-1)*$s+$k-$y
input = $w,$h,$cin
grid = k=2,3,4 s=2 cin=8,16 cout=8,17 w=4,5 h=3 x=0,1,2 y=0,1
sample = 120

[conv1d]
type = Convolution1D
param = 0=$cout 1=$k 2=$d 3=$s 4=$p 15=$pr 5=$bias 6=$cout*$cin*$k 9=$act a10=0.1,6.0
input = $w,$cin
grid = k=1,2,3,5,7 s=1,2,3 d=1,2 p=0,1,2,-233,-234 pr=0,1 bias=0,1 act=0,1,2 cin=1,3,4,8,15,16,17,32,48,64 cout=1,4,8,13,16,17,32,64 w=1,3,4,7,16,17,31,64,100
when = $w + max($p,0) + $pr >= ($k-1)*$d+1
sample = 1500

[conv1d-winograd]
# vulkan conv1d winograd F(2,3)/F(4,3) path: k3 s1 d1 cin,cout >= 16
type = Convolution1D
param = 0=$cout 1=3 4=$p 5=1 6=$cout*$cin*3 9=$act
input = $w,$cin
grid = p=0,1 act=0,1 cin=16,17,24,32,33,64,128 cout=16,17,20,32,64,129 w=3,4,5,6,7,8,9,15,16,17,31,64,127,256
sample = 600

[convdw1d]
type = ConvolutionDepthWise1D
param = 0=$c*$m 1=$k 2=$d 3=$s 4=$p 15=$pr 5=1 6=$c*$m*$c/$g*$k 7=$g 9=$act
input = $w,$c
grid = g=1,2,4,8,16,17,32,64 c=4,8,16,17,32,64 m=1,2 k=1,3,5 s=1,2 d=1,2 p=0,1,-233,-234 pr=0,1 act=0,1 w=1,4,7,16,33
when = $c % $g == 0 && ($c*$m) % $g == 0 && $w + max($p,0) + $pr >= ($k-1)*$d+1
sample = 1200

[deconv1d]
type = Deconvolution1D
param = 0=$cout 1=$k 2=$d 3=$s 4=$p 15=$pr 5=1 6=$cout*$cin*$k 9=$act 18=$op 20=$ow
input = $w,$cin
grid = k=1,2,3,4,5 s=1,2,3 d=1,2 p=0,1 pr=0,1,2 op=0,1 ow=0,0,17 act=0,1 cin=1,4,8,15,16,17,32 cout=1,4,8,13,16,17,32,64 w=1,3,7,16,31
when = $op < $s
sample = 1200

[deconvdw1d]
type = DeconvolutionDepthWise1D
param = 0=$c*$m 1=$k 2=$d 3=$s 4=$p 5=1 6=$c*$m*$c/$g*$k 7=$g 9=$act
input = $w,$c
grid = g=1,2,4,8,16,17 c=4,8,16,17,32 m=1,2 k=2,3,4 s=1,2 d=1,2 p=0,1 act=0,1 w=1,5,9,16
when = $c % $g == 0 && ($c*$m) % $g == 0
sample = 700

[conv3d]
type = Convolution3D
param = 0=$cout 1=$k 2=$dl 3=$s 4=$p 5=1 6=$cout*$cin*$k*$k*$k 9=$act
input = $w,$h,$dd,$cin
grid = k=1,2,3 s=1,2 dl=1,2 p=0,1 act=0,1 cin=1,3,4,8,16,17 cout=1,4,8,13,16,17 w=1,4,7,9 h=3,6 dd=1,3,5
when = $w + 2*$p >= ($k-1)*$dl+1 && $h + 2*$p >= ($k-1)*$dl+1 && $dd + 2*$p >= ($k-1)*$dl+1
sample = 900

[convdw3d]
type = ConvolutionDepthWise3D
param = 0=$c 1=$k 3=$s 4=$p 5=1 6=$c*$c/$g*$k*$k*$k 7=$g 9=$act
input = $w,$h,$dd,$c
grid = g=1,2,4,8,16,17 c=4,8,16,17 k=1,3 s=1,2 p=0,1 act=0,1 w=3,7 h=4,5 dd=3,4
when = $c % $g == 0
sample = 400

[deconv3d]
type = Deconvolution3D
param = 0=$cout 1=$k 3=$s 4=$p 5=1 6=$cout*$cin*$k*$k*$k 9=$act
input = $w,$h,$dd,$cin
grid = k=1,2,3 s=1,2 p=0,1 act=0,1 cin=1,4,8,16,17 cout=1,4,8,16,17 w=1,3,5 h=2,4 dd=1,3
sample = 500

[deconvdw3d]
type = DeconvolutionDepthWise3D
param = 0=$c 1=$k 3=$s 4=$p 5=1 6=$c*$c/$g*$k*$k*$k 7=$g 9=$act
input = $w,$h,$dd,$c
grid = g=1,2,4,8,16 c=4,8,16 k=2,3 s=1,2 p=0,1 act=0,1 w=3,5 h=2,4 dd=2,3
when = $c % $g == 0
sample = 300

[innerproduct]
type = InnerProduct
param = 0=$n 1=1 2=$n*$k 9=$act a10=0.1,6.0
input = $k
grid = n=1,4,7,8,16,17,33,64,129,1000 k=1,3,8,15,16,17,64,100,255,512,1031 act=0,1,2
sample = 400

[innerproduct-2d]
type = InnerProduct
param = 0=$n 1=1 2=$n*$k
input = $k,$m
grid = n=1,4,8,16,17,64,129 k=1,8,15,16,17,64,255 m=1,2,3,4,5,8,13,16,31
sample = 400

[innerproduct-int8]
type = InnerProduct
param = 0=$n 1=1 2=$n*$k 8=1 9=$act
input = $k
w2 = qs 0
w3 = qin
grid = n=1,4,8,16,17,64,129,1000 k=1,8,15,16,17,64,255,1031 act=0,1
sample = 300
tol = fp32:0.02 fp16s:0.03 fp16a:0.05 bf16:0.05

[innerproduct-int8-2d]
type = InnerProduct
param = 0=$n 1=1 2=$n*$k 8=1
input = $k,$m
w2 = qs 0
w3 = qin
grid = n=1,4,8,16,17,64,129 k=8,16,17,64,255 m=1,2,3,4,5,8,16,31
sample = 300
tol = fp32:0.02 fp16s:0.03 fp16a:0.05 bf16:0.05

[deformableconv2d]
type = DeformableConv2D
param = 0=$cout 1=$k 3=$s 4=$p 5=1 6=$cout*$cin*$k*$k
input = $w,$h,$cin
input = $ow,$oh,2*$k*$k : -2,2
input = $ow,$oh,$k*$k : 0,1
grid = k=1,3 s=1,2 p=0,1 cin=3,8,16,17 cout=4,8,16,17 w=5,9 h=6 ow=floor(($w+2*$p-$k)/$s)+1 oh=floor(($h+2*$p-$k)/$s)+1
nogpu = 1
sample = 0

[conv2d-dil-small]
# dilated convolution whose output is smaller than the dilation (x86 with packing off takes the
# dilation1 path at create time but not at forward time)
type = Convolution
param = 0=$cout 1=$k 2=$d 4=$p 5=1 6=$cout*$cin*$k*$k
input = $w,$h,$cin
grid = k=1,3 d=2,3 p=0,1,2 cin=1,4,16 cout=1,4,16 w=1,2,3,5 h=1,2,4
when = $w + 2*$p >= ($k-1)*$d+1 && $h + 2*$p >= ($k-1)*$d+1
