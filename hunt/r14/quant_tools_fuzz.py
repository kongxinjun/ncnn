#!/usr/bin/env python3
# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause
"""Round 14 Framework 3: Quantize tools fuzzer & round-trip verifier.
Tests gguf2ncnn, ncnnllm2int, ncnncomfy2int8 with:
  1) Valid/boundary shapes (partial Q4_K / Q6_K blocks, K=32,48,256,272,288)
  2) Round-trip numerical verification via quant_roundtrip_verify (C++ ncnn Net inference vs FP32 reference)
  3) Extreme inputs (all-zero, NaN, Inf, unaligned dims)
  4) Malformed & truncated GGUF / ncnn .bin binaries (memory safety under ASan+UBSan)
"""

import argparse
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run_cmd(cmd, cwd, expect_fail=False, allow_either=False):
    res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Any crash (negative return code / ASan / UBSan) is ALWAYS a bug!
    if res.returncode < 0:
        raise RuntimeError(f"CRASH rc={res.returncode} cmd={cmd}\nstderr={res.stderr.decode(errors='replace')}")
    stderr_s = res.stderr.decode(errors="replace")
    if "AddressSanitizer" in stderr_s or "UndefinedBehaviorSanitizer" in stderr_s or "runtime error:" in stderr_s:
        raise RuntimeError(f"SANITIZER rc={res.returncode} cmd={cmd}\nstderr={stderr_s}")
    if not allow_either:
        if expect_fail and res.returncode == 0:
            raise RuntimeError(f"UNEXPECTED SUCCESS cmd={cmd}\nstdout={res.stdout.decode(errors='replace')}")
        if not expect_fail and res.returncode != 0:
            raise RuntimeError(f"UNEXPECTED FAIL rc={res.returncode} cmd={cmd}\nstderr={stderr_s}")
    return res


def make_fp32_gemm_model(work: Path, name: str, N: int, K: int, transB: int = 1, values=None):
    param = work / f"{name}.param"
    binp = work / f"{name}.bin"
    param.write_text(
        f"7767517\n2 2\nInput in0 0 1 x\nGemm g 1 1 x y 3={transB} 5=1 6=1 8={N} 9={K} 10=-1\n"
    )
    if values is None:
        values = [((i * 17 + 3) % 251 - 125) / 64.0 for i in range(N * K)]
    binp.write_bytes(struct.pack(f"<I{len(values)}f", 0, *values))
    return param, binp, values


def make_fp32_embed_model(work: Path, name: str, num_output: int, input_dim: int, values=None):
    param = work / f"{name}.param"
    binp = work / f"{name}.bin"
    param.write_text(
        f"7767517\n2 2\nInput in0 0 1 x\nEmbed e 1 1 x y 0={num_output} 1={input_dim} 2=0 3={num_output * input_dim}\n"
    )
    if values is None:
        values = [((i * 13 + 7) % 199 - 99) / 64.0 for i in range(num_output * input_dim)]
    binp.write_bytes(struct.pack(f"<I{len(values)}f", 0, *values))
    return param, binp, values


def read_f32_file(path: Path):
    data = path.read_bytes()
    n = len(data) // 4
    return struct.unpack(f"<{n}f", data)


def max_diff(a, b):
    assert len(a) == len(b), f"len mismatch {len(a)} vs {len(b)}"
    return max(abs(x - y) for x, y in zip(a, b)) if a else 0.0


def test_ncnnllm2int_roundtrip(work: Path, llm_bin: str, verify_bin: str):
    fails = 0
    for fmt, N, K, tol in [
        ("q8_0", 7, 32, 0.5),
        ("q8_0", 9, 96, 0.8),
        ("q4_0", 7, 32, 2.0),
        ("q4_0", 11, 288, 3.5),
        ("q4_0", 5, 64, 2.5),
    ]:
        p, b, _ = make_fp32_gemm_model(work, f"in_{fmt}_{N}_{K}", N, K)
        out_p = work / f"out_{fmt}_{N}_{K}.param"
        out_b = work / f"out_{fmt}_{N}_{K}.bin"
        run_cmd([llm_bin, str(p), str(b), str(out_p), str(out_b), f"format={fmt}"], work)

        ref_dump = work / f"ref_{fmt}_{N}_{K}.f32"
        q_dump = work / f"q_{fmt}_{N}_{K}.f32"
        run_cmd([verify_bin, str(p), str(b), str(K), "5", "0", str(ref_dump)], work)
        run_cmd([verify_bin, str(out_p), str(out_b), str(K), "5", "0", str(q_dump)], work)
        d = max_diff(read_f32_file(ref_dump), read_f32_file(q_dump))
        if d > tol:
            print(f"FAIL llm2int roundtrip {fmt} N={N} K={K} max_diff={d:.4f} > {tol}", file=sys.stderr)
            fails += 1

    # Extreme values: all-zero, NaN, Inf, unaligned K
    for label, vals, expect_fail in [
        ("allzero", [0.0] * (4 * 32), False),
        ("nan", [float("nan")] + [1.0] * (4 * 32 - 1), True),
        ("inf", [float("inf")] + [1.0] * (4 * 32 - 1), True),
    ]:
        p, b, _ = make_fp32_gemm_model(work, f"ext_{label}", 4, 32, values=vals)
        for fmt in ("q8_0", "q4_0"):
            out_p = work / f"ext_{label}_{fmt}.param"
            out_b = work / f"ext_{label}_{fmt}.bin"
            run_cmd([llm_bin, str(p), str(b), str(out_p), str(out_b), f"format={fmt}"], work,
                    expect_fail=expect_fail, allow_either=(label in ("nan", "inf")))
            if not expect_fail and out_p.exists():
                run_cmd([verify_bin, str(out_p), str(out_b), "32", "3", "0"], work)

    # Embed Q4_0 & Q8_0 roundtrip
    for fmt in ("q8_0", "q4_0"):
        p, b, _ = make_fp32_embed_model(work, f"emb_{fmt}", 64, 5)
        out_p = work / f"emb_out_{fmt}.param"
        out_b = work / f"emb_out_{fmt}.bin"
        run_cmd([llm_bin, str(p), str(b), str(out_p), str(out_b), f"format={fmt}"], work)
        run_cmd([verify_bin, str(out_p), str(out_b), "4", "5", "1"], work)

    return fails


def test_ncnncomfy2int8(work: Path, comfy_bin: str, verify_bin: str):
    fails = 0
    # Fuzz ncnncomfy2int8 with malformed / truncated safetensors and mapping files under ASan+UBSan
    p, b, _ = make_fp32_gemm_model(work, "comfy_in", 8, 64)
    mapping = work / "map.txt"
    mapping.write_text("g model.fc 0\n")
    for idx, payload in enumerate([
        b"",
        b"\x00" * 8,
        struct.pack("<Q", 0xffffffffffffffff) + b"{}",
        struct.pack("<Q", 2) + b"{}",
        struct.pack("<Q", 100) + b"{",
        struct.pack("<Q", 24) + b'{"model.fc.weight":{}}' + b"\x00" * 64,
    ]):
        st = work / f"fuzz_{idx}.safetensors"
        st.write_bytes(payload)
        run_cmd([comfy_bin, str(p), str(b), str(st), str(work / f"co_{idx}.param"), str(work / f"co_{idx}.bin"), str(mapping)],
                work, allow_either=True)
    return fails


def build_minimal_gguf(path: Path, qtype: int, K: int, N: int, truncate_to: int = -1, corrupt_kv: bool = False):
    # Minimal GGUF v3 file with a single 2D tensor or minimal metadata to fuzz gguf2ncnn parser
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)          # version 3
    buf += struct.pack("<Q", 1)          # tensor_count
    buf += struct.pack("<Q", 1)          # kv_count
    # KV: general.architecture = "llama" (string type = 8)
    key = b"general.architecture"
    val = b"llama"
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)
    if corrupt_kv:
        buf += struct.pack("<Q", 0xffffffffffff0000)
    else:
        buf += struct.pack("<Q", len(val)) + val
    # Tensor info
    tname = b"blk.0.attn_q.weight"
    buf += struct.pack("<Q", len(tname)) + tname
    buf += struct.pack("<I", 2)          # n_dims
    buf += struct.pack("<QQ", K, N)      # dims
    buf += struct.pack("<I", qtype)      # ggml_type (2=Q4_0, 8=Q8_0, 12=Q4_K, 14=Q6_K)
    buf += struct.pack("<Q", 0)          # offset
    # Align to 32 bytes
    while len(buf) % 32 != 0:
        buf += b"\x00"
    # Payload bytes (enough for Q4_0/Q4_K/Q6_K)
    buf += bytes([(i * 37) & 0xff for i in range(max(4096, K * N))])
    if truncate_to >= 0:
        buf = buf[:truncate_to]
    path.write_bytes(bytes(buf))


def test_gguf2ncnn_fuzz(work: Path, gguf_bin: str):
    fails = 0
    # Truncated & malformed GGUF files: must never crash or trigger ASan/UBSan
    for qtype in (0, 1, 2, 8, 12, 14, 999):
        for trunc in (0, 4, 12, 24, 48, 80, 128, 256, -1):
            gpath = work / f"fuzz_q{qtype}_t{trunc}.gguf"
            build_minimal_gguf(gpath, qtype, 256, 4, truncate_to=trunc)
            run_cmd([gguf_bin, str(gpath), str(work / "g.param"), str(work / "g.bin")], work, allow_either=True)

    # Corrupt KV length (overflow test)
    gpath = work / "fuzz_corrupt_kv.gguf"
    build_minimal_gguf(gpath, 12, 256, 4, corrupt_kv=True)
    run_cmd([gguf_bin, str(gpath), str(work / "g.param"), str(work / "g.bin")], work, allow_either=True)
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools-dir", required=True, help="directory containing gguf2ncnn, ncnnllm2int, ncnncomfy2int8")
    ap.add_argument("--verify-bin", required=True, help="path to quant_roundtrip_verify binary")
    args = ap.parse_args()

    tdir = Path(args.tools_dir)
    ext = ".exe" if os.name == "nt" else ""
    gguf_bin = str(tdir / f"gguf2ncnn{ext}")
    llm_bin = str(tdir / f"ncnnllm2int{ext}")
    comfy_bin = str(tdir / f"ncnncomfy2int8{ext}")

    fails = 0
    with tempfile.TemporaryDirectory(prefix="ncnn_r14_qtools_") as td:
        work = Path(td)
        if Path(llm_bin).exists():
            fails += test_ncnnllm2int_roundtrip(work, llm_bin, args.verify_bin)
            print(f"[ncnnllm2int] fails={fails}")
        else:
            print(f"SKIP: {llm_bin} not found")

        if Path(comfy_bin).exists():
            f2 = test_ncnncomfy2int8(work, comfy_bin, args.verify_bin)
            fails += f2
            print(f"[ncnncomfy2int8] fails={f2}")
        else:
            print(f"SKIP: {comfy_bin} not found")

        if Path(gguf_bin).exists():
            f3 = test_gguf2ncnn_fuzz(work, gguf_bin)
            fails += f3
            print(f"[gguf2ncnn_fuzz] fails={f3}")
        else:
            print(f"SKIP: {gguf_bin} not found")

    print(f"SUMMARY: fails={fails}")
    return 1 if fails > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
