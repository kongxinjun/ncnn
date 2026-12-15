# Round 11: vulkan layers not swept by the other specs (single-op, simple semantics); run with
# --poison to find unwritten outputs and reads of unwritten memory

[normalize]
type = Normalize
param = 0=$asp 4=$ach 1=$shared 2=1e-4 3=($shared ? 1 : $c) 9=$em
input = $w,$h,$c : -3,3
grid = asp=0,1 ach=0,1 shared=0,1 em=0,1 w=1,3,4,7,16 h=1,3,8 c=1,3,4,8,17
when = $asp == 1 || $ach == 1
sample = 600

[normalize-2d]
type = Normalize
param = 0=$asp 4=$ach 1=0 2=1e-4 3=$h
input = $w,$h : -3,3
grid = asp=0,1 ach=0,1 w=1,3,4,16,17 h=1,3,4,8,17
when = $asp == 1 || $ach == 1
sample = 0

[scale]
type = Scale
param = 0=$c 1=$bias
input = $w,$h,$c : -3,3
grid = bias=0,1 w=1,3,4,7,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[scale-blob]
type = Scale
param = 0=-233 1=0
input = $w,$h,$c : -3,3
input = $c : -2,2
grid = w=1,3,4,7,16 h=1,3,8 c=1,3,4,8,17
sample = 0


[shrink]
type = Shrink
param = 0=$b 1=$l
input = $w,$h,$c : -3,3
grid = b=0,0.5 l=0.25,1 w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[selu]
type = SELU
param = 0=1.67326324 1=1.050700987
input = $w,$h,$c : -5,5
grid = w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[erf]
type = Erf
param = 0=0
input = $w,$h,$c : -3,3
grid = w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[tanh]
type = TanH
param = 0=0
input = $w,$h,$c : -10,10
grid = w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[absval]
type = AbsVal
param = 0=0
input = $w,$h,$c : -3,3
grid = w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[relu-slope]
type = ReLU
param = 0=$s
input = $w,$h,$c : -3,3
grid = s=0,0.1 w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[dropout]
type = Dropout
param = 0=$s
input = $w,$h,$c : -3,3
grid = s=1,0.5 w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[quantize]
type = Quantize
param = 0=$n
input = $w,$h,$c : -3,3
w0 = qin
grid = n=1 w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[split]
type = Split
param = 0=0
input = $w,$h,$c : -3,3
outs = 2
grid = w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[deepcopy]
type = DeepCopy
param = 0=0
input = $w,$h,$c : -3,3
grid = w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
sample = 0

[memorydata-like-binaryop]
type = BinaryOp
param = 0=$op 1=1 2=$b
input = $w,$h,$c : -3,3
grid = op=0,1,2,3,4,5,6,7,8,9,10,11 b=0.5,2 w=1,3,4,16 h=1,3,8 c=1,3,4,8,17
when = $op != 3 || $b != 0
sample = 600
