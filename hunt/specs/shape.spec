# Round 11: layers that move data between shapes, packings and channel layouts, swept on shapes
# whose channel stride is padded (w*h*d odd with fp16 pack4, w*h % 4 with fp32 pack1) and whose
# channel count is off the 4/8 packing. Generalizes Tencent/ncnn#7376 (Vulkan Permute mixed cstep
# and w*h with padded pack4 channels) to the other layers of the same kind.

[reshape-3to1]
type = Reshape
param = 0=-1
input = $w,$h,$c : -3,3
grid = w=1,3,5,7,16 h=1,3,5,8 c=1,3,4,5,8,12,16,17
sample = 0

[reshape-3to2]
type = Reshape
param = 0=$nw 1=-1
input = $w,$h,$c : -3,3
grid = w=1,3,5,7,16 h=1,3,5,8 c=1,3,4,8,12,16 nw=1,3,4,5,8
when = ($w*$h*$c) % $nw == 0
sample = 0

[reshape-3to3]
type = Reshape
param = 0=$nw 1=$nh 2=-1
input = $w,$h,$c : -3,3
grid = w=1,3,5,7,16 h=1,3,5,8 c=1,3,4,8,12,16 nw=1,3,5,7 nh=1,3,5
when = ($w*$h*$c) % ($nw*$nh) == 0
sample = 600

[reshape-3to4]
type = Reshape
param = 0=$nw 1=$nh 11=$nd 2=-1
input = $w,$h,$c : -3,3
grid = w=1,3,5,15 h=1,3,5 c=4,8,12,16,24 nw=1,3,5 nh=1,3 nd=1,2,3
when = ($w*$h*$c) % ($nw*$nh*$nd) == 0
sample = 600

[reshape-4to3]
type = Reshape
param = 0=$nw 1=$nh 2=-1
input = $w,$h,$d,$c : -3,3
grid = w=1,3,5 h=1,3,5 d=1,2,3 c=4,8,12,16,3 nw=1,3,5,15 nh=1,3,5
when = ($w*$h*$d*$c) % ($nw*$nh) == 0
sample = 600

[reshape-2to3]
type = Reshape
param = 0=$nw 1=$nh 2=-1
input = $w,$h : -3,3
grid = w=1,3,5,15,16 h=4,8,12,16,3,5 nw=1,3,5 nh=1,3,5
when = ($w*$h) % ($nw*$nh) == 0
sample = 400

[reshape-1to3]
type = Reshape
param = 0=$nw 1=$nh 2=-1
input = $w : -3,3
grid = w=12,36,60,45,48,120,180 nw=1,3,5 nh=1,3,5
when = $w % ($nw*$nh) == 0
sample = 0

[flatten-3d]
type = Flatten
param = 0=0
input = $w,$h,$c : -3,3
grid = w=1,3,5,7,16 h=1,3,5,8 c=1,3,4,5,8,12,16,17
sample = 0

[flatten-4d]
type = Flatten
param = 0=0
input = $w,$h,$d,$c : -3,3
grid = w=1,3,5 h=1,3,5 d=1,2,3 c=1,3,4,8,12,16
sample = 0

[concat-3d-pad]
type = Concat
param = 0=$axis
input = $w,$h,$c : -3,3
input = $w,$h,$c2 : -3,3
grid = axis=0 w=1,3,5,7 h=1,3,5 c=1,3,4,5,8,12 c2=1,3,4,5,8,12
sample = 600

[concat-4d-pad]
type = Concat
param = 0=$axis
input = $w,$h,$d,$c : -3,3
input = ($axis == 3 ? $w2 : $w), ($axis == 2 ? $w2 : $h), ($axis == 1 ? $w2 : $d), ($axis == 0 ? $w2 : $c) : -3,3
grid = axis=0,1,2,3 w=1,3,5 h=1,3 d=1,3 c=3,4,8,12 w2=1,3,4,5
sample = 600

[concat-2d-pad]
type = Concat
param = 0=$axis
input = $w,$h : -3,3
input = ($axis == 1 ? $w2 : $w), ($axis == 0 ? $w2 : $h) : -3,3
grid = axis=0,1 w=1,3,5,7 h=3,4,5,8,12 w2=1,3,4,5,8
sample = 0

[slice-3d-pad]
type = Slice
param = a0=$s1,-233 1=$axis
input = $w,$h,$c : -3,3
outs = 2
grid = axis=0,1,2 w=3,5,7,15 h=3,5,7 c=4,8,12,16,7,9 s1=1,3,4,5
when = ($axis == 0 ? $c : $axis == 1 ? $h : $w) > $s1
sample = 800

[slice-4d-pad]
type = Slice
param = a0=$s1,-233 1=$axis
input = $w,$h,$d,$c : -3,3
outs = 2
grid = axis=0,1,2,3 w=3,5,7 h=3,5 d=2,3 c=4,8,12,7 s1=1,3,4
when = ($axis == 0 ? $c : $axis == 1 ? $d : $axis == 2 ? $h : $w) > $s1
sample = 600

[slice-2d-pad]
type = Slice
param = a0=$s1,-233 1=$axis
input = $w,$h : -3,3
outs = 2
grid = axis=0,1 w=3,5,7,15 h=4,8,12,16,7,9 s1=1,3,4,5
when = ($axis == 0 ? $h : $w) > $s1
sample = 0

[crop-3d-c]
type = Crop
param = 0=$wo 1=$ho 2=$co 3=$ow 4=$oh 5=$oc
input = $w,$h,$c : -3,3
grid = w=3,5,7,15 h=3,5,7 c=4,8,12,16,9 wo=0,1 ho=0,1 co=0,1,3,4 ow=-233,2 oh=-233,2 oc=-233,1,3,4,8
when = $co + max($oc,0) <= $c && $wo + max($ow,0) <= $w && $ho + max($oh,0) <= $h
sample = 800

[crop-3d-axes]
type = Crop
param = a9=$st a10=$en a11=$ax
input = $w,$h,$c : -3,3
grid = w=5,7,15 h=3,5,7 c=4,8,12,16,9 ax=0,1,2 st=0,1,2,4 en=-1,-2,-233
when = ($ax == 0 ? $c : $ax == 1 ? $h : $w) > $st + 2
sample = 600

[crop-4d]
type = Crop
param = 0=$wo 1=$ho 13=$do 2=$co 3=$ow 4=$oh 14=$od 5=$oc
input = $w,$h,$d,$c : -3,3
grid = w=3,5,7 h=3,5 d=2,3,5 c=4,8,12,9 wo=0,1 ho=0,1 do=0,1 co=0,1,4 ow=-233,2 oh=-233,2 od=-233,1 oc=-233,3,4
when = $co + max($oc,0) <= $c && $wo + max($ow,0) <= $w && $ho + max($oh,0) <= $h && $do + max($od,0) <= $d
sample = 600

[padding-c]
type = Padding
param = 0=$t 1=$b 2=$l 3=$r 4=$type 5=0.5 7=$f 8=$bh
input = $w,$h,$c : -3,3
grid = w=1,3,5,7 h=1,3,5 c=3,4,5,8,12 t=0,1 b=0,2 l=0,1 r=0,2 f=0,1,3,4 bh=0,1,4 type=0,1,2
when = !($type != 0 && ($f > 0 || $bh > 0)) && !($type == 2 && ($t >= $h || $b >= $h || $l >= $w || $r >= $w))
sample = 800

[padding-4d]
type = Padding
param = 0=$t 1=$b 2=$l 3=$r 4=0 5=0.5 7=$f 8=$bh
input = $w,$h,$d,$c : -3,3
grid = w=1,3,5 h=1,3 d=1,2,3 c=3,4,8,12 t=0,1 b=0,1 l=0,1 r=0,2 f=0,1,4 bh=0,3
sample = 500

[tile-3d]
type = Tile
param = a2=$rw,$rh,$rc
input = $w,$h,$c : -3,3
grid = w=1,3,5 h=1,3,5 c=1,3,4,8,12 rw=1,2,3 rh=1,2 rc=1,2,3,4
sample = 600

[tile-4d]
type = Tile
param = a2=$rw,$rh,$rd,$rc
input = $w,$h,$d,$c : -3,3
grid = w=1,3,5 h=1,3 d=1,2,3 c=3,4,8 rw=1,2 rh=1,3 rd=1,2 rc=1,2,3
sample = 500

[permute-3d-pad]
type = Permute
param = 0=$o
input = $w,$h,$c : -3,3
grid = o=0,1,2,3,4,5 w=1,3,5,7,15 h=1,3,5,7 c=3,4,8,12,16,9
sample = 800

[permute-4d-pad]
type = Permute
param = 0=$o
input = $w,$h,$d,$c : -3,3
grid = o=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 w=1,3,5 h=1,3,5 d=1,3 c=3,4,8,12
sample = 1200

[reorg]
type = Reorg
param = 0=$s 1=$mode
input = $w,$h,$c : -3,3
grid = s=2,3 mode=0,1 w=6,12,18 h=6,9,12 c=1,3,4,5,8,12
when = $w % $s == 0 && $h % $s == 0
sample = 0

[shufflechannel-pad]
type = ShuffleChannel
param = 0=$g 1=$rev
input = $w,$h,$c : -3,3
grid = g=2,3,4 rev=0,1 w=1,3,5,7 h=1,3,5 c=6,8,12,16,24,36
when = $c % $g == 0
sample = 0

[pixelshuffle-pad]
type = PixelShuffle
param = 0=$r 1=$mode
input = $w,$h,$c : -3,3
grid = r=2,3 mode=0,1 w=1,3,5,7 h=1,3,5 c=4,8,12,16,9,18,36
when = $c % ($r*$r) == 0
sample = 0

[eltwise-pad]
type = Eltwise
param = 0=$op
input = $w,$h,$c : -3,3
input = $w,$h,$c : -3,3
grid = op=0,1,2 w=1,3,5,7 h=1,3,5 c=3,4,5,8,12
sample = 0

[squeeze]
type = Squeeze
param = 0=$sw 1=$sh 2=$sc
input = $w,$h,$c : -3,3
grid = w=1,3,5 h=1,3,4 c=1,4,8,12,3 sw=0,1 sh=0,1 sc=0,1
nogpu = 1
sample = 0

[expanddims]
type = ExpandDims
param = a3=$ax
input = $w,$h : -3,3
grid = w=1,3,5,8 h=1,3,4,8,12 ax=0,1,2
nogpu = 1
sample = 0

[unfold]
type = Unfold
param = 1=$k 11=$k 3=$s 13=$s 4=$p 14=$p 15=$p 16=$p
input = $w,$h,$c : -3,3
grid = k=1,2,3 s=1,2 p=0,1 w=3,5,7,9 h=3,5,7 c=1,3,4,8,12
when = $w + 2*$p >= $k && $h + 2*$p >= $k
sample = 600
