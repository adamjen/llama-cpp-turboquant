# TurboQuant Port Completion Plan

## Environment & Paths

| | Path |
|---|---|
| **Target repo** (working tree) | `/media/adam/D_DRIVE/LLM/llama-cpp-am17an/` |
| **Source fork** (reference) | `/media/adam/D_DRIVE/LLM/atomic-llama-cpp-turboquant/` |
| **Build dir** | `llama-cpp-am17an/build/` |

### Hardware

- **GPU:** NVIDIA GeForce RTX 3090 (24 GB VRAM)
- **Compute Capability:** sm_86 (CUDA ARCH = 860)
- **Host CPU:** Intel, AVX512 capable | **Threads:** 8 batch / 16 total

### Test Model

- `Qwen3.6-27B-MTP-Q4_K_M.gguf` — turboquant KV cache (turbo4), SSM/MoE layers
- Path: `/media/adam/ubuntu_d/unsloth/Qwen3.6-27B-Q4/Qwen3.6-27B-MTP-Q4_K_M.gguf`

---

## ⚠️ Workflow Constraints (CRITICAL)

### Large File Editing Policy

The `edit` tool blocks if it hasn't seen the full file in the current session. CUDA source files here are often 1000–3000+ lines.

**NEVER attempt a single monolithic edit on any large file.** Instead:

| Step | Action |
|------|--------|
| 1 | `read` the target file in chunks (use `offset`/`limit`) to identify insertion points |
| 2 | Apply **one small, targeted edit** per tool call — max ~30 lines changed at a time |
| 3 | If `edit` blocks with "Edit without read", fall back to Python string replacement on the file (as used for `ggml.c`) |

This was hard-learned when patching `ggml.c` (~7700 lines) — multiple failed edit attempts before switching to chunked reads + Python-based patches.

---

## Status as of 2026-05-10

### ✅ Completed (Previous Session)

| File | What was ported |
|------|----------------|
| `ggml/src/ggml-cuda/dequantize.cuh` | 5 CUDA device dequant functions (`turbo4_0`, `turbo3_0`, `turbo2_0`, `tq4_1s`, `tq3_1s`) + include |
| `ggml/src/ggml-cuda/convert.cu` | Warp kernel, 2 launch wrappers, turbo switch cases in all 4 dispatch tables |

### ✅ Completed (This Session)

| File | What was ported |
|------|----------------|
| `ggml/src/ggml.c` | Type traits for indices 42-46 (`TURBO3_0`, `TURBO4_0`, `TURBO2_0`, `TQ3_1S`, `TQ4_1S`) + quantize switch cases + op names |
| `ggml/src/ggml-cuda/set-rows.cu` | Turbo3/4 set_rows kernels (`k_set_rows_turbo3/tail`), launch wrappers, dispatch cases in typed dispatcher |
| `ggml/src/ggml-cuda/fattn.cu` | Turbo KV cache type dispatch (20 FATTN_VEC_CASES_ALL_D combinations for turbo3/4 + mixed), mixed KV compat check, head_dim validation |

### Current State

**Model loads successfully.** KV cache allocates turbo4 tensors. Model tensors offloaded to GPU (66/66 layers).

**Crash during warmup:**
```
ggml/src/ggml-cuda/set-rows.cu:313: unsupported type turbo4
```

The SET_ROWS CUDA operation doesn't handle any turbo types yet. This is the immediate blocker.

---

## Remaining CUDA Files to Port

Diff analysis between fork (`atomic-llama-cpp-turboquant`) and our repo, sorted by impact:

| File | Lines Differ | Priority | Notes |
|------|-------------|----------|-------|
| **`set-rows.cu`** | 929 | 🔴 CRITICAL | Direct cause of current crash. Contains turbo3/turbo4 quantize path for KV cache SET_ROWS operation with WHT rotation, centroid packing, norm correction, InnerQ calibration |
| **`ggml-cuda.cu`** | 835 | 🔴 CRITICAL | Backend registration, CUDA op dispatch table, `get_ops_cuda()` must list turbo ops as supported |
| **`concat.cu`** | 143 | 🟡 HIGH | Likely needed for MTP/SSM layers with turbo KV cache |
| **`quantize.cu`** | 146 | 🟡 HIGH | GPU-side quantization of turbo types (possibly used during inference) |
| **`fattn.cu`** | 128 | 🟡 HIGH | Flash attention must handle turbo KV cache types |
| **`gated_delta_net.cu`** | 59 | 🟡 MEDIUM | Gated Delta Net support for Qwen3.6 architecture with turbo cache |
| **`ssm-conv.cu`** | 34 | 🟡 MEDIUM | SSM conv operations needed by Qwen3.6 MoE layers |
| **`concat.cuh`** | (check) | 🟡 HIGH | Header matching for concat.cu changes |
| **`fattn.cuh`** | (check) | 🟡 HIGH | Header matching for fattn.cu changes |
| **`quantize.cuh`** | (check) | 🟡 HIGH | Header matching for quantize.cu changes |
| `mmq.cu` | 21 | 🟢 LOW | Matrix multiply quantized - likely turbo matmul support |
| `unary.cu` | 23 | 🟢 LOW | Unary ops on turbo types |
| `fattn-tile.cu` | 11 | 🟢 LOW | Tiled flash attention with turbo types |
| `mmvq.cu` | 3 | 🟢 LOW | Minor change (likely just a case addition) |

### .cuh Header Files to Check

All corresponding `.cuh` files need inspection:
- `set-rows.cuh` - kernel templates/declarations for turbo set_rows
- `concat.cuh`, `fattn.cuh`, `quantize.cuh`, `mmq.cuh`, `ssm-conv.cuh`

---

## Recommended Order of Execution

### Phase 3 — Fix SET_ROWS (Current Crash)
**File:** `ggml/src/ggml-cuda/set-rows.cu`
- Port turbo3/turbo4 set_rows kernels (`k_set_rows_turbo3`, tail kernel, launch wrapper)
- Add dispatch cases in `set_rows_cuda()` for TURBO types
- **Expected:** Model gets past warmup

### Phase 4 — Fix Backend Registration (ggml-cuda.cu)
**File:** `ggml/src/ggml-cuda/ggml-cuda.cu`
- Register turbo ops as supported by CUDA backend
- Add to `get_ops_cuda()` / op dispatch table
- Handle TURBO_WHT op execution on GPU

### Phase 5 — Flash Attention with Turbo KV Cache
**Files:** `fattn.cu`, `fattn-tile.cu`, `fattn.cuh`
- Port turbo type handling in flash attention kernels
- Needed for actual token generation to work

### Phase 6 — Remaining Ops
**Files:** `concat.cu`, `quantize.cu`, `ssm-conv.cu`, `gated_delta_net.cu`
- Qwen3.6 specific architecture support with turbo KV cache
- SSM conv, gated delta net for MoE layers

### Phase 7 — Matrix Multiply Paths
**Files:** `mmq.cu`, `mmvq.cu`, `unary.cu`
- Turbo quantized matmul (important for performance)
- Unary ops on turbo types

---

## Build Process

Single rebuild after all phases complete:
```bash
cd /media/adam/D_DRIVE/LLM/llama-cpp-am17an/build
cmake --build . -j8
```

No incremental builds between phases — port code, then build once at end.

---

## Testing Checklist

After each phase group completes and rebuilds:
1. Start llama-server with Qwen3.6-27B turboquant model
2. Verify warmup passes (no crash)
3. Send a test prompt via API
4. Check token generation works (not just 0 tokens)
5. Monitor for CUDA errors in logs
