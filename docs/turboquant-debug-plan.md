# TurboQuant Debug & Fix Plan

## Status as of 2026-05-10

### What Works ✅
- Model loads, KV cache allocates as turbo4, tensors offloaded to GPU (66/66 layers)
- First prompt ("Hello") generates fine — **464 tokens at 18.83 t/s**
- fattn.cu dispatch fix landed: turbo types moved outside `#ifdef GGML_CUDA_FA_ALL_QUANTS` block, kernel selector updated

### What Fails ❌
| Symptom | From Logs | Impact |
|---------|-----------|--------|
| **Duplicate allocations** | `cache_k_l3` allocated 6 times (#161,#193-#195), same pattern for every layer | Wasted VRAM or memory corruption |
| **"forcing full prompt re-processing"** | Second turn cannot restore KV checkpoint | Every new prompt replays entire conversation from scratch |
| **Garbage output + hang** | Second prompt produces garbage then stops | Model unusable after first turn |

### Hardware & Test Setup
- **GPU:** RTX 3090, 24GB VRAM (sm_86)
- **Model:** Qwen3.6-27B-MTP-Q4_K_M.gguf (~15 GiB, turbo4 KV cache, SSM/hybrid memory)
- **Path:** `/media/adam/ubuntu_d/unsloth/Qwen3.6-27B-Q4/Qwen3.6-27B-MTP-Q4_K_M.gguf`
- **Build config:** `GGML_CUDA_FA_ALL_QUANTS=OFF`, CUDA ARCHS = 860

---

## Problem Analysis

### Problem A: Duplicate TURBO Allocations
Each turbo KV tensor (`cache_k_lN`, `cache_v_lN`) is allocated ~3x per layer. The debug log in `ggml-cuda.cu` line 853 fires repeatedly for the same named tensor.

**Likely cause:** The graph builder or KV cache init code creates tensors multiple times — possibly the recurrent memory (SSM R/S buffers) also triggers turbo allocation paths, or MTP head re-creates its own copies.

**Investigation needed before fixing:**
1. Find where `ggml_new_tensor_3d(ctx, type_k/turbo4, ...)` is called for KV cache — likely in `llama-kv-cache.cpp` around line 209-210
2. Trace the call chain to see if `init_batch`, `init_full`, or `init_update` are each creating separate tensor sets
3. Check if MTP speculative head creates its own turbo KV cache independently

**Estimated effort:** Low-medium — likely a logic bug, not a missing dispatch case

### Problem B: KV Checkpoint Save/Restore Fails for Turbo Types
The server saves context checkpoints to resume partial prompts. On second turn it cannot restore and forces full re-processing.

**Likely cause:** The state serialization code (`state_seq_get_data` / `llama_state_seq_set_data_ext`) doesn't know how to handle turbo4 tensor data — either:
- Missing quantize/dequantize support in the checkpoint I/O path
- Tensor data size mismatch between save and restore (corrupted by duplicate allocations)

**Investigation needed:**
1. Look at `llama-context.cpp` function `state_seq_get_data` (~line 2479) — trace how KV tensor data is serialized
2. Check if turbo types have proper `ggml_type_traits` for size/copy operations (already done in `ggml.c` per plan.md)
3. Verify checkpoint save actually writes turbo data vs silently zeroing it

**Estimated effort:** Medium — may need to add turbo-specific serialization hooks

### Problem C: Garbage Output + Hang on Second Turn
After forced full re-processing, generation produces garbage then stops (no crash, just hangs).

**Likely cause:** Downstream effect of A or B. Most probable specific triggers:
- `set-rows.cu` — the original crash was "unsupported type turbo4" at line 313. May still fire on different code paths during multi-turn
- Missing ops in CUDA backend registration (`ggml-cuda.cu`) — turbo ops may not be listed as supported, causing fallback to CPU with wrong data layout
- SSM/Recurrent memory operations (Qwen3.6 uses hybrid architecture) hitting unsupported turbo types

**Investigation needed:** Run again with `--verbose` logging to capture the exact point where generation stalls.

**Estimated effort:** Medium — depends on what op fires during multi-turn that isn't handled

---

## Phase Plan

### Phase 1: Clean Debug Logging (15 min)
**Goal:** Remove noise, add useful diagnostics

| Step | Action |
|------|--------|
| 1a | Strip the TURBO alloc debug log from `ggml-cuda.cu` line ~853 — it clutters output and we don't need per-alloc tracing anymore |
| 1b | Add a single diagnostic: log the **total** turbo tensor count and total turbo VRAM at KV cache init time |

### Phase 2: Fix Duplicate Allocations (30 min) 
**Goal:** Each KV layer's K/V tensors allocated exactly once

| Step | Action |
|------|--------|
| 2a | Read `llama-kv-cache.cpp` lines 79-250 — trace how many times `ggml_new_tensor_3d(ctx, type_k)` is called per layer |
| 2b | Check if the model init creates tensors for ALL layers then prunes, or if there's a loop issue |
| 2c | Fix the allocation logic so each turbo KV tensor is created once |

### Phase 3: Verify Backend Registration (30 min)
**Goal:** Confirm all turbo ops are registered as CUDA-supported

| Step | Action |
|------|--------|
| 3a | Read `ggml-cuda.cu` — find the op support table / `get_ops_cuda()` function |
| 3b | Cross-reference with reference fork (`atomic-llama-cpp-turboquant`) for any missing turbo ops |
| 3c | Add any missing registrations |

### Phase 4: Fix Checkpoint Serialization (30 min)
**Goal:** Multi-turn conversations work without full re-processing

| Step | Action |
|------|--------|
| 4a | Read `llama-context.cpp` lines ~2479-2550 — trace how KV tensor data is serialized in checkpoints |
| 4b | Compare with reference fork for turbo-specific serialization changes |
| 4c | Add missing turbo support if found |

### Phase 5: Rebuild & Test (15 min)
```bash
cd /media/adam/D_DRIVE/LLM/llama-cpp-am17an/build
cmake --build . -j8
# Then test with the server + two prompts
```

**Test checklist:**
- [ ] Model loads, no duplicate alloc spam in logs
- [ ] First prompt generates correctly
- [ ] Second prompt resumes from checkpoint (no "forcing full re-processing")
- [ ] Both turns produce sensible output and complete normally

### Phase 6: Handle Remaining Failures (as needed)
If problems persist after Phase 5, run with `--verbose` to identify the exact failing op and port that specific dispatch case.

**Files likely to need work based on original diff analysis:**
| File | Priority | What it handles |
|------|----------|-----------------|
| `set-rows.cu` | 🔴 | KV cache row operations during multi-turn |
| `ggml-cuda.cu` | 🔴 | Backend op registration table |
| `concat.cu` | 🟡 | Tensor concatenation for MTP/SSM layers |
| `quantize.cu` | 🟡 | GPU-side turbo quantization |
| `ssm-conv.cu` | 🟡 | SSM conv ops (Qwen3.6 architecture) |
| `gated_delta_net.cu` | 🟡 | Gated delta net for hybrid memory |

---

## Editing Strategy Reminder

**Large CUDA files (>1000 lines):** Read in chunks, make small targeted edits (~20-30 lines max per edit tool call). If `edit` blocks, fall back to Python string replacement scripts.

**Reference fork:** `/media/adam/D_DRIVE/LLM/atomic-llama-cpp-turboquant/` — diff against this when unsure what changes are needed in a file.
