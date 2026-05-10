# Turboquant Repo Comparison: QuinsZouls/llama-cpp-turboquant vs llama.cpp am17an

**Date:** 2026-05-10  
**Purpose:** Inventory of all turboquant custom code to determine what we've ported vs what's still missing.

---

## Environment

| Item | Detail |
|------|--------|
| **Source Repo (turboquant)** | `/media/adam/D_DRIVE/LLM/atomic-llama-cpp-turboquant` |
| **Target Repo (working copy)** | `/media/adam/D_DRIVE/LLM/llama-cpp-am17an` |
| **Build Directory** | `/media/adam/D_DRIVE/LLM/llama-cpp-am17an/build` |
| **GPU** | NVIDIA GeForce RTX 3090 (24 GB VRAM, compute capability 8.6) |
| **CUDA Architecture** | `sm_86` (CMake: `-DCMAKE_CUDA_ARCHITECTURES=86`) |
| **OS** | Linux (Ubuntu on WSL/VM via Contabo VPS or local) |

---

## Rebuild Steps

### Full clean rebuild:
```bash
cd /media/adam/D_DRIVE/LLM/llama-cpp-am17an/build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build . -j8
```

### Incremental rebuild (code changes only, no Dockerfile):
```bash
cd /media/adam/D_DRIVE/LLM/llama-cpp-am17an/build
cmake --build . -j8
```

### After a rebuild — deploy to VPS:
```bash
# On local machine: commit and push (after approval)
git add -A && git commit -m "feat: turboquant CPU traits fix"
# DO NOT PUSH without explicit approval!

# SSH to VPS
ssh root@217.76.53.248

# On VPS:
cd /home/adam/phoenix-ai-widget
git pull
docker compose down && docker compose up -d --build api  # Full rebuild if Dockerfile changed
# OR (prefer for code-only changes):
docker compose up -d --build api   # Single container update
```

### Verify deployment:
```bash
https://api.phoenixai.group        # API endpoint
https://phoenixai.group/dashboard.html  # Dashboard
```

---

## Files Unique to Turboquant (not in am17an)

| File | Purpose |
|------|---------|
| `ggml/src/ggml-metal/turbo-matrices.h` | Metal GPU WHT kernels for turbo types |
| `ggml/src/ggml-metal/turbo-wht.h` | Metal Walsh-Hadamard Transform |
| `ggml/src/ggml-openvino/openvino/pass/eliminate_zp.cpp` | OpenVINO turbo support |
| `ggml/src/ggml-openvino/openvino/pass/eliminate_zp.h` | OpenVINO turbo support (header) |
| `src/turbo-rotation-data-32.h` | Rotation matrix data for TQ types (size 32) |
| `src/turbo-rotation-data.h` | Rotation matrix data for TQ types |
| `tests/test-speculative-mtp.cpp` | Speculative MTP test |

> **Note:** These are all Metal/OpenVINO/platform-specific or test files. None affect CUDA builds.

---

## Critical CUDA Files with Missing Turbo Content

### 1. `ggml/src/ggml-cuda/dequantize.cuh` — ⚠️ 102 lines differ

The turboquant version includes GPU dequantization kernels that our copy is missing:

- `#include "turbo-quant.cuh"` include line
- `dequantize_turbo4_0()` — Turbo4 (PolarQuant, 4-bit nibble packed, block size 128)
- `dequantize_turbo3_0()` — Turbo3 (PolarQuant, 3-bit, block size 32)
- `dequantize_turbo2_0()` — Turbo2 (PolarQuant, 2-bit no sign, block size 32)
- `dequantize_tq4_1s()` — TQ4_1S with inverse WHT butterfly + normalize+unsign
- `dequantize_tq3_1s()` — TQ3_1S with 3-bit unpacking (4 groups × 8 indices in 3 bytes each)

These are needed if CUDA needs to convert turbo/TQ tensors from quantized → FP16/FP32.

### 2. `ggml/src/ggml-cuda/convert.cu` — ⚠️ 85 lines differ

The turboquant version includes optimized warp-cooperative TQ dequant:

- `#include "turbo-quant.cuh"` include line
- `k_dequantize_tq4_1s_warp<>()` kernel — one warp per 32-element block, WHT via `__shfl_xor_sync` (16× faster than generic template)
- `dequantize_tq4_1s_warp_cuda()` — CUDA launch wrapper for contiguous tensors
- `dequantize_tq4_1s_warp_nc_cuda()` — non-contiguous tensor layout version

### 3. `ggml/src/ggml-cuda/ggml-cuda.cu` — ⚠️ 835 lines differ (mostly upstream, some turbo)

Turbo-specific additions in our version:
- TQ type upload logging (`tq_upload_count`)
- TURBO allocation logging (`turbo_alloc_count`)
- Conditional checks for `GGML_TYPE_TQ4_1S`, `TQ3_1S`, `TURBO2/3/4`

Non-turbo diffs are upstream llama.cpp improvements: memory pool management, error handling, compute graph changes.

---

## Files Already Matching (✅ identical)

| File | Status |
|------|--------|
| `ggml/src/ggml-cuda/turbo-innerq.cu` | ✅ Present and identical |
| `ggml/src/ggml-cuda/turbo-innerq.cuh` | ✅ Present and identical |
| `ggml/src/ggml-cuda/turbo-quant.cuh` | ✅ Present and identical |
| `ggml/src/ggml-cuda/turbo-wht.cu` | ✅ Present and identical |
| `ggml/src/ggml-cuda/turbo-wht.cuh` | ✅ Present and identical |
| `ggml/src/ggml-cuda/mmvq-tq.cu` | ✅ Present and identical |
| `ggml/src/ggml-cuda/mmvq-tq.cuh` | ✅ Present and identical |
| `ggml/src/ggml-turbo-quant.c` | ✅ Identical (0 line diff) |

---

## CPU Files Ported Successfully

Changes already applied to `ggml/src/ggml-cpu/ggml-cpu.c`:

1. **Added missing include** — `#include "ggml-quants.h"`
2. **5 vec_dot forward declarations** added before `type_traits_cpu` table:
   - `ggml_vec_dot_turbo3_0_f32`
   - `ggml_vec_dot_turbo2_0_f32`
   - `ggml_vec_dot_turbo4_0_f32`
   - `ggml_vec_dot_tq3_1s_q8_0`
   - `ggml_vec_dot_tq4_1s_q8_0`
3. **5 CPU type traits entries** added to `type_traits_cpu`:
   - `[GGML_TYPE_TURBO3_0]`, `[TURBO2_0]`, `[TURBO4_0]`, `[TQ3_1S]`, `[TQ4_1S]`
4. **5 vec_dot function implementations** added (fallback dequantize-to-f32 on CPU)

Changes in `ggml/src/ggml-cpu/ops.cpp`:
- TQ3_1S and TQ4_1S cases added to all 6 `ggml_compute_forward_*` functions (add, add1, acc, out_prod, scale, set) — 7 occurrences each

Changes in `common/arg.cpp`:
- Turboquant argument parsing for turbo quant types

---

## Minor Diffs (non-turbo, upstream divergence)

| File | Diff Lines | Significance |
|------|-----------|-------------|
| `ggml/include/ggml.h` | 11 lines | Type definitions — upstream model support additions |
| `ggml/src/ggml-quants.h` | 9 lines | Just declaration ordering of IQ2XS/IQ3XS init/free functions |
| `src/llama-quant.cpp` | 31 lines | Quantization logic changes (likely new quant types) |

---

## Impact Assessment for Standard Models

For models using standard GGML types (Q4_K_M, Q5_K_M, etc.), the missing dequantize.cuh and convert.cu turbo kernels are **not required**. These only matter when a model tensor is actually in TURBO2/3/4 or TQ3/TQ4 format.

The stalling issue with `Qwen3.6-27B-Q4_K_M.gguf` (standard Q4 quant) is likely unrelated to turboquant porting gaps — it's probably a CUDA runtime/architecture issue.

## Build Status

After fix: `-DCMAKE_CUDA_ARCHITECTURES=86` applied, reconfiguring and rebuilding in progress.
