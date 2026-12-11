# Round 11 follow-up: Gemm with constant B and constant C, around the n=256 k=8 cases that fail
# on NVIDIA in the vknew sweep (cc=1 only, every non-coopmat config, poison-dependent in fp16)

[gemmc]
type = Gemm
param = 2=$ta 3=$tb 4=0 5=1 6=$cc 7=$m 8=$n 9=$k 10=$bc 14=$oe
input = ($ta == 0 ? $k : $m), ($ta == 0 ? $m : $k) : -1,1
grid = cc=0,1 bc=1,4 ta=0,1 tb=0,1 oe=0 m=1,4,197 n=8,64,128,255,256,257,512 k=1,4,8,9,16
sample = 0
