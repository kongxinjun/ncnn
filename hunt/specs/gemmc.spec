# Round 11 follow-up: Gemm with constant B and constant C, around the n=256 k=8 cases that fail
# on NVIDIA in the vknew sweep (cc=1 only, every non-coopmat config, poison-dependent in fp16)

[gemmc]
type = Gemm
param = 2=$ta 3=$tb 4=0 5=1 6=$cc 7=$m 8=$n 9=$k 10=$bc 14=$oe
input = ($ta == 0 ? $k : $m), ($ta == 0 ? $m : $k) : -1,1
grid = cc=0,1 bc=1,4 ta=0,1 tb=0,1 oe=0 m=1,4,197 n=8,64,128,255,256,257,512 k=1,4,8,9,16
sample = 0

[gemmc-nk]
# which n x k combinations fail (constant B, transB 0)
type = Gemm
param = 2=0 3=0 4=0 5=1 6=0 7=$m 8=$n 9=$k 14=0
input = $k,$m : -1,1
grid = m=1,4 n=64,128,192,240,256,264,320,384,512,1024 k=2,4,6,7,8,10,12,16,32
sample = 0

[gemmc-dyn]
# the same shapes with a dynamic B
type = Gemm
param = 2=0 3=0
input = $k,$m : -1,1
input = $n,$k : -1,1
grid = m=1,4 n=128,256,512 k=4,8,16
sample = 0
