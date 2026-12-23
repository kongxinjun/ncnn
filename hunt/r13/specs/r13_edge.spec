# Round 13 fine-grained ARM64 + Vulkan edge-case matrix
# Covers:
#  1) LLM core ops: SDPA (GQA/MQA, 2D/3D/4D attn_mask, odd head_dim, unaligned seqlen, causal, scale),
#     RotaryEmbed (2D/3D, interleaved vs half, odd/non-4-aligned dim),
#     Gemm (transA/transB, alpha/beta, output_transpose, broadcast_type_C 0..4, dynamic/const mix),
#     MultiHeadAttention, Einsum, MatMul
#  2) Multi-dim / packing corners: 1D/2D/3D/4D BinaryOp broadcast x elempack 1/4/8,
#     Quantize/Dequantize/Requantize (per-channel + pack4/8/odd channels),
#     Convolution3D/Deconvolution3D/Pooling3D (asymmetric pad/dilation/stride),
#     LSTM/GRU/RNN (direction=2 bidirectional, T=1, odd hidden)

# --- 1. SDPA GQA/MQA + odd head_dim + mask broadcast ---
[sdpa-r13-edge]
type = SDPA
param = 5=$mask 6=$scale 7=$kv
input = ($hd, $lq, $hq) -0.8 0.8
input = ($hd, $lk, $hkv) -0.8 0.8
input = ($hd, $lk, $hkv) -0.8 0.8
grid hd = 5 7 12 16 17 31 32 33 48 64 65
grid lq = 1 2 3 7 15 17 33
grid lk = 1 3 7 15 17 33 65
grid hq = 4 8
grid hkv = 1 2 4
grid mask = 0 1
grid scale = 0 0.125
grid kv = 0
when = $hq % $hkv == 0 && ($mask == 0 || $lq <= $lk)
sample = 160

[sdpa-r13-mask2d]
type = SDPA
param = 5=0 6=0 7=0
input = ($hd, $lq, $hq) -0.8 0.8
input = ($hd, $lk, $hkv) -0.8 0.8
input = ($hd, $lk, $hkv) -0.8 0.8
input = ($lk, $lq) -1.0 0.0
grid hd = 7 16 32 33 64
grid lq = 1 3 15 17
grid lk = 1 3 15 17 33
grid hq = 4 8
grid hkv = 1 2 4
when = $hq % $hkv == 0
sample = 80

[sdpa-r13-mask3d]
type = SDPA
param = 5=0 6=0 7=0
input = ($hd, $lq, $hq) -0.8 0.8
input = ($hd, $lk, $hkv) -0.8 0.8
input = ($hd, $lk, $hkv) -0.8 0.8
input = ($lk, $lq, $hm) -1.0 0.0
grid hd = 8 16 32 33
grid lq = 1 3 17
grid lk = 3 17 33
grid hq = 4 8
grid hkv = 2 4
grid hm = 1 4 8
when = $hq % $hkv == 0 && ($hm == 1 || $hm == $hq)
sample = 60

# --- 2. RotaryEmbed 2D/3D interleaved vs half, non-4-aligned dim ---
[rope-r13-3d]
type = RotaryEmbed
param = 0=$interleaved
input = ($d, $seq, $h) -1.0 1.0
input = ($d/2, $seq) -1.0 1.0
input = ($d/2, $seq) -1.0 1.0
grid d = 2 4 6 8 10 14 16 18 30 32 34 62 64 66
grid seq = 1 2 3 7 15 17 33
grid h = 1 3 4 7 8 12
grid interleaved = 0 1
sample = 120

[rope-r13-2d]
type = RotaryEmbed
param = 0=$interleaved
input = ($d, $seq) -1.0 1.0
input = ($d/2, $seq) -1.0 1.0
input = ($d/2, $seq) -1.0 1.0
grid d = 2 6 8 14 16 30 34 64
grid seq = 1 3 7 15 33
grid interleaved = 0 1
sample = 64

# --- 3. Gemm dynamic/const + transA/transB + alpha/beta + output_transpose + broadcast C ---
[gemm-r13-dyn]
type = Gemm
param = 0=$alpha 1=$beta 2=$tA 3=$tB 14=$oT
input = ($tA ? $M : $K, $tA ? $K : $M) -1.0 1.0
input = ($tB ? $K : $N, $tB ? $N : $K) -1.0 1.0
grid M = 1 3 4 7 8 15 17 33
grid N = 1 3 4 7 8 15 17 33
grid K = 1 3 4 7 8 15 17 33
grid tA = 0 1
grid tB = 0 1
grid oT = 0 1
grid alpha = 1.0 0.5
grid beta = 1.0
sample = 120

[gemm-r13-constB-C]
type = Gemm
param = 0=$alpha 1=$beta 2=$tA 3=$tB 5=1 6=1 7=$M 8=$N 9=$K 10=$bC 14=$oT
input = ($tA ? $M : $K, $tA ? $K : $M) -1.0 1.0
grid M = 1 3 7 8 17
grid N = 1 3 7 8 15 17 33
grid K = 1 3 7 8 15 17 33
grid tA = 0 1
grid tB = 0 1
grid oT = 0 1
grid bC = 0 1 2 3 4
grid alpha = 0.75 1.0
grid beta = 1.5 0.0
sample = 120

# --- 4. MultiHeadAttention / MatMul / Einsum ---
[mha-r13]
type = MultiHeadAttention
param = 0=$d 1=$h 2=$d*$d
input = ($d, $seq) -0.8 0.8
grid d = 8 12 16 24 32 48
grid h = 1 2 3 4 8
grid seq = 1 3 7 15 17
when = $d % $h == 0
sample = 60

[matmul-r13-3d]
type = MatMul
param = 0=$tB
input = ($K, $M, $C) -1.0 1.0
input = ($tB ? $K : $N, $tB ? $N : $K, $Cb) -1.0 1.0
grid M = 1 3 7 8 17
grid N = 1 3 7 8 17
grid K = 1 3 7 8 17
grid C = 1 3 4 7 8
grid Cb = 1 3 4 7 8
grid tB = 0 1
when = $Cb == 1 || $Cb == $C
sample = 80

[einsum-r13]
type = Einsum
param = 0=$eq
input = ($a, $b, $c) -1.0 1.0
input = ($d, $e, $f) -1.0 1.0
grid eq = "ijk,ikl->ijl" "bij,bjk->bik"
grid a = 3 4 7 8
grid b = 3 4 7 8
grid c = 3 4 7 8
grid d = 3 4 7 8
grid e = 3 4 7 8
grid f = 3 4 7 8
when = $a == $e && $c == $f
sample = 40

# --- 5. BinaryOp 1D/2D/3D/4D broadcast x elempack 1/4/8 ---
[binop-r13-bcast3d]
type = BinaryOp
param = 0=$op
input = ($w1, $h1, $c1) 0.2 2.0
input = ($w2, $h2, $c2) 0.2 2.0
grid op = 0 1 2 3 4 5 7 8 9
grid w1 = 1 3 4 7 8
grid h1 = 1 3 4 7
grid c1 = 1 3 4 7 8 12
grid w2 = 1 3 4 7 8
grid h2 = 1 3 4 7
grid c2 = 1 3 4 7 8 12
when = ($w1 == $w2 || $w1 == 1 || $w2 == 1) && ($h1 == $h2 || $h1 == 1 || $h2 == 1) && ($c1 == $c2 || $c1 == 1 || $c2 == 1)
sample = 140

[binop-r13-bcast4d]
type = BinaryOp
param = 0=$op
input = ($w1, $h1, $d1, $c1) 0.2 2.0
input = ($w2, $h2, $d2, $c2) 0.2 2.0
grid op = 0 1 2 3
grid w1 = 1 3 4
grid h1 = 1 3 4
grid d1 = 1 3 4
grid c1 = 1 3 4 8
grid w2 = 1 3 4
grid h2 = 1 3 4
grid d2 = 1 3 4
grid c2 = 1 3 4 8
when = ($w1 == $w2 || $w1 == 1 || $w2 == 1) && ($h1 == $h2 || $h1 == 1 || $h2 == 1) && ($d1 == $d2 || $d1 == 1 || $d2 == 1) && ($c1 == $c2 || $c1 == 1 || $c2 == 1)
sample = 80

# --- 6. Quantize / Dequantize / Requantize per-channel + pack4/8/odd ---
[quantize-r13]
type = Quantize
param = 0=$sd
input = ($w, $h, $c) -2.0 2.0
grid w = 1 3 4 7 8 15 17
grid h = 1 3 4 7
grid c = 1 3 4 5 7 8 12 15 16
grid sd = 1 3 4 5 7 8 12 15 16
when = $sd == 1 || $sd == $c
sample = 80

[dequantize-r13]
type = Dequantize
param = 0=$sd 1=$bd
input = ($w, $h, $c) -100 100
grid w = 1 3 4 7 8 15
grid h = 1 3 4 7
grid c = 1 3 4 5 7 8 12 16
grid sd = 1 3 4 5 7 8 12 16
grid bd = 0 1 3 4 5 7 8 12 16
when = ($sd == 1 || $sd == $c) && ($bd == 0 || $bd == 1 || $bd == $c)
sample = 80

[requantize-r13]
type = Requantize
param = 0=$sdi 1=$sdo 2=$bd 3=$act
input = ($w, $h, $c) -100 100
grid w = 1 3 4 7 8 15
grid h = 1 3 4 7
grid c = 1 3 4 5 7 8 12 16
grid sdi = 1 3 4 5 7 8 12 16
grid sdo = 1 3 4 5 7 8 12 16
grid bd = 0 1 3 4 5 7 8 12 16
grid act = 0 1 2 3 4
when = ($sdi == 1 || $sdi == $c) && ($sdo == 1 || $sdo == $c) && ($bd == 0 || $bd == 1 || $bd == $c)
sample = 80

# --- 7. Conv3D / Deconv3D / Pooling3D asymmetric pad/dilation/stride ---
[conv3d-r13]
type = Convolution3D
param = 0=$co 1=$k 2=$d 3=$s 4=$p 14=$pr 15=$pb 16=$pf 5=$bias 6=$co*$ci*$k*$k*$k
input = ($w, $h, $dep, $ci) -1.0 1.0
grid w = 4 5 7 8
grid h = 4 5 7
grid dep = 3 4 5 7
grid ci = 1 3 4 7 8
grid co = 1 3 4 7 8
grid k = 1 2 3
grid d = 1 2
grid s = 1 2
grid p = 0 1
grid pr = 0 1
grid pb = 0 1
grid pf = 0 1
grid bias = 0 1
when = $w + $p + $pr >= ($k - 1) * $d + 1 && $h + $p + $pb >= ($k - 1) * $d + 1 && $dep + $p + $pf >= ($k - 1) * $d + 1
sample = 80

[pool3d-r13]
type = Pooling3D
param = 0=$pt 1=$k 2=$s 3=$p 13=$pr 14=$pb 15=$pf 5=$ceil
input = ($w, $h, $dep, $c) -1.0 1.0
grid w = 3 4 5 7 8
grid h = 3 4 5 7
grid dep = 3 4 5 7
grid c = 1 3 4 7 8
grid pt = 0 1
grid k = 2 3
grid s = 1 2
grid p = 0 1
grid pr = 0 1
grid pb = 0 1
grid pf = 0 1
grid ceil = 0 1
sample = 80

# --- 8. LSTM / GRU / RNN bidirectional, T=1, odd hidden ---
[lstm-r13]
type = LSTM
param = 0=$hid 1=4*$hid*$in*(1+($dir==2?1:0)) 2=$dir
input = ($in, $T) -0.5 0.5
grid in = 1 3 4 7 8 15 16
grid hid = 1 3 4 7 8 15 16
grid T = 1 2 3 5 11
grid dir = 0 1 2
sample = 60

[gru-r13]
type = GRU
param = 0=$hid 1=3*$hid*$in*(1+($dir==2?1:0)) 2=$dir
input = ($in, $T) -0.5 0.5
grid in = 1 3 4 7 8 15
grid hid = 1 3 4 7 8 15
grid T = 1 2 3 5 11
grid dir = 0 1 2
sample = 60

[rnn-r13]
type = RNN
param = 0=$hid 1=$hid*$in*(1+($dir==2?1:0)) 2=$dir
input = ($in, $T) -0.5 0.5
grid in = 1 3 4 7 8 15
grid hid = 1 3 4 7 8 15
grid T = 1 2 3 5 11
grid dir = 0 1 2
sample = 60
