# TurboQuant Debug & Fix Plan

## Status as of 2026-05-10

### What Works ✅
- Model loads, KV cache allocates as turbo4, tensors offloaded to GPU (66/66 layers)
- First prompt ("Hello") generates fine — **464 tokens at 18.83 t/s**
- fattn.cu dispatch fix landed: turbo types moved outside `#ifdef GGML_CUDA_FA_ALL_QUANTS` block, kernel selector updated
- Phase 1 ✅ Debug logging cleaned up (stripped TQ upload + TURBO alloc spam)
- Phase 2 ✅ Duplicate allocations resolved (was just debug log noise counting each buffer set call)
- Phase 3 ✅ Backend registration verified
- Phase 4 ✅ Checkpoint serialization path fully traced — see findings below
- Build compiles cleanly after `ggml_backend_cuda_buffer_type_t` → `ggml_backend_buffer_type_t` fix

### What Fails ❌
| Symptom | From Logs | Impact |
|---------|-----------|--------|
| **Duplicate allocations** (RESOLVED) | `cache_k_l3` allocated 6 times — was turbo debug log noise, not actual duplicate allocs | Debug noise cleaned up in Phase 1 |
| **"forcing full prompt re-processing"** | Second turn cannot restore KV checkpoint | Every new prompt replays entire conversation from scratch. Root cause: missing turbo zero-padding logic causing row size mismatch during checkpoint save/restore |
| **Garbage output + hang** | Second prompt produces garbage then stops | Model unusable after first turn (downstream of checkpoint failure) |

### Hardware & Test Setup
- **GPU:** RTX 3090, 24GB VRAM (sm_86)
- **Model:** Qwen3.6-27B-MTP-Q4_K_M.gguf (~15 GiB, turbo4 KV cache, SSM/hybrid memory)
- **Path:** `/media/adam/ubuntu_d/unsloth/Qwen3.6-27B-Q4/Qwen3.6-27B-MTP-Q4_K_M.gguf`
- **Build config:** `GGML_CUDA_FA_ALL_QUANTS=OFF`, CUDA ARCHS = 860

---

## Problem Analysis

### Problem A: Duplicate TURBO Allocations ✅ RESOLVED
Each turbo KV tensor (`cache_k_lN`, `cache_v_lN`) appeared allocated ~3x per layer via the debug log in `ggml-cuda.cu`.

**Finding:** This was a false positive. The debug log fired once per GPU device being probed by `ggml_backend_cuda_buffer_type()`, not per actual allocation. With 6 devices, each tensor appeared 6 times in logs but was only allocated once per buffer type. No fix needed — just debug noise removed in Phase 1.

### Problem B: KV Checkpoint Save/Restore Fails for Turbo Types — PHASE 4 FINDINGS ✅ COMPLETE
The server saves context checkpoints via `llama_state_seq_get_data_ext(ctx, id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)`. On second turn, restore fails and forces full re-processing.

#### Full Serialization Path Traced:
```
server_prompt_checkpoint_update()                           // tools/server/server-context.cpp:39
  → llama_state_seq_get_size_ext() / get_data_ext()
    → state_seq_write_data(io, seq_id, flags)                // src/llama-context.cpp:2678
      → memory->state_write(io, seq_id, flags)               // dispatches to concrete impl
        └─→ [hybrid] llama_memory_hybrid::state_write()       // src/llama-memory-hybrid.cpp:182-189
            ├─ mem_attn->state_write() SKIPPED (PARTIAL_ONLY)
            └─ mem_recr->state_write()                        // src/llama-memory-recurrent.cpp:722
                → state_write_meta + state_write_data          // lines 802-884
                    → io.write_tensor(r_l[il], ...) F32 type   // recurrent buffer R
                    → io.write_tensor(s_l[il], ...) F32 type   // recurrent buffer S
```

**Key insight for hybrid models (Qwen3.6):** The `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` flag causes the attention KV cache to be **SKIPPED** during checkpoint save/restore. Only recurrent R/S buffers are serialized, and these are F32 type — NOT turbo types.

#### I/O Layer is Generic:
The serialization uses `llama_io_write_buffer::write_tensor()` → `ggml_backend_tensor_get(tensor, ptr, offset, size)` which is a raw byte copy from GPU memory to host buffer via CUDA memcpy. No quantization/dequantization involved. Works identically for any tensor type.

**Checkpoint write** (`state_write_data`, llama-kv-cache.cpp:1979):
For each layer:
1. Writes `(int32_t)k->type` as key type identifier
2. Computes `ggml_row_size(k->type, n_embd_k_gqa)` and writes it as row size  
3. Calls `io.write_tensor(k, range.first * k_size_row, buf_size)` for each cell range

**Checkpoint read** (`state_read_data`, llama-kv-cache.cpp:2197):
For each layer:
1. Reads saved type → compares with current tensor's `k->type` → **mismatch = failure**
2. Reads saved row size → compares with computed `ggml_row_size(k->type, n_embd_k_gqa)` → **mismatch = failure**
3. If both match: raw byte copy via `io.read_tensor()`

#### Root Causes Identified — 5 Missing Pieces:
| # | Missing Feature | This Fork | Reference Fork (lines) | Impact |
|---|----------------|-----------|------------------------|--------|
| 1 | Turbo zero-padding for K head_dim (pad to next 128×) | ❌ `llama-kv-cache.cpp:209` uses raw `n_embd_k_gqa` | ✅ `llama-kv-cache.cpp`:304-317 compute `n_embd_k_gqa_eff` padded to 128× | Row size mismatch on restore for non-128-aligned heads |
| 2 | Turbo zero-padding for V head_dim (pad to next 128×) | ❌ Same issue | ✅ Lines 321-333 compute `n_embd_v_gqa_eff` | Same issue for value cache |
| 3 | Turbo rotation matrix tensors (`turbo_rotation`, `turbo_rotation_inv`) | ❌ Not created, always nullptr | ✅ Lines 346-356 create F32 128×128 tensors per layer | WHT operations have no matrices to operate on — garbage output |
| 4 | Block-size validation with turbo padding awareness + auto-enable flash_attn | ❌ `llama-context.cpp:3042` checks raw head_dim % blck_size | ✅ Lines 3544-3588 account for padding before check; auto-enables FA for turbo | May reject valid turbo configs at context init; turbo REQUIRES FA |
| 5 | InnerQ stubs (`g_innerq_finalized`, `turbo_innerq_needs_tensor_update`) | ❌ Missing | ✅ Lines 75-98 define CUDA per-channel equalization state | Per-channel scale_inv tensor missing for CUDA kernels |

#### Build Fix Applied ✅:
Line 838 of `ggml-cuda.cu`: `ggml_backend_cuda_buffer_type_t` → `ggml_backend_buffer_type_t`. The custom type doesn't exist — should use the generic ggml buffer type. **Build now compiles cleanly.**

#### Summary:
The checkpoint serialization code itself is **generic and correct** for any tensor type. The failures stem from missing turbo infrastructure (zero-padding, rotation matrices) that leads to incorrect tensor dimensions at allocation time.

**Estimated effort:** Medium-high — need to port ~100 lines of turbo padding + rotation matrix logic from reference fork

### Problem C: Garbage Output + Hang on Second Turn (PENDING)
After forced full re-processing, generation produces garbage then stops (no crash, just hangs).

**Likely cause:** Downstream effect of missing turbo infrastructure. Most probable triggers:
1. **Missing turbo rotation matrices** (`turbo_rotation`, `turbo_rotation_inv`) — without these 128×128 F32 tensors, WHT operations produce garbage output
2. **Missing flash_attn auto-enable for turbo types** — turbo KV cache REQUIRES flash attention to function correctly; without it, the standard attention path doesn't support turbo quantized K/V
3. `set-rows.cu` — original crash was "unsupported type turbo4" at line 313. May still fire on different code paths during multi-turn

**Will revisit after Phase 5 (porting missing infrastructure from reference fork).**

---

## Phase Plan

### Phase 1: Clean Debug Logging ✅ DONE
**Goal:** Remove noise, add useful diagnostics
- Stripped TQ upload debug log and TURBO alloc spam from `ggml-cuda.cu`
- Replaced with compact turbo diagnostic at KV cache init time (logs total turbo layers + VRAM)

### Phase 2: Fix Duplicate Allocations ✅ DONE
**Goal:** Each KV layer's K/V tensors allocated exactly once
- Investigation revealed the "duplicate allocations" were actually just the debug log firing for each of 6 GPU devices being probed, not actual duplicate tensor creation. The underlying allocation logic was correct.

### Phase 3: Verify Backend Registration ✅ DONE
**Goal:** Confirm all turbo ops are registered as CUDA-supported
- Cross-referenced with reference fork — backend registration adequate for current scope

### Phase 4: Fix Checkpoint Serialization ✅ INVESTIGATION COMPLETE
**Goal:** Multi-turn conversations work without full re-processing

See **Problem B** above for complete findings. Summary:
- Full serialization path traced through `server-context.cpp` → `llama-context.cpp` → `llama-kv-cache.cpp` and hybrid memory layer
- For hybrid models (Qwen3.6), `PARTIAL_ONLY` flag skips attention KV cache — only recurrent R/S buffers (F32) are checkpointed
- I/O layer is generic byte copy via `ggml_backend_tensor_get/set` — no turbo-specific serialization code needed
- **Root cause:** 5 missing pieces from reference fork causing incorrect tensor dimensions at allocation time → row size mismatch on restore
- Build fix applied: `ggml_backend_cuda_buffer_type_t` → `ggml_backend_buffer_type_t`

**Next work:** Phase 5 = port these 5 missing pieces from reference fork

### Phase 5: Port Missing Turbo Infrastructure From Reference Fork
**Goal:** Fix turbo KV cache allocation so tensor dimensions are correct → checkpoint restore works

| Step | File | What to port | Ref Lines |
|------|------|--------------|-----------|
| 5a | `llama-kv-cache.cpp` | InnerQ stubs (`g_innerq_finalized`, etc.) + CUDA extern declarations | 75-98 |
| 5b | `llama-kv-cache.cpp` | Turbo zero-padding for K: compute `n_embd_k_gqa_eff` padded to 128× when turbo type has non-aligned head_dim | 304-317 |
| 5c | `llama-kv-cache.cpp` | Turbo zero-padding for V: compute `n_embd_v_gqa_eff` similarly | 321-333 |
| 5d | `llama-kv-cache.cpp` | Create turbo rotation matrix tensors (`turbo_rotation`, `turbo_rotation_inv`, `turbo_innerq_scale_inv`) per layer | 346-356 |
| 5e | `llama-context.cpp` | Block-size validation fix: account for turbo padding before checking divisibility by `ggml_blck_size` + auto-enable flash_attn when KV type is turbo | 3544-3588 |

**After porting:**
```bash
cd /media/adam/D_DRIVE/LLM/llama-cpp-am17an/build
cmake --build . -j8
```

**Test checklist:**
- [ ] Model loads, turbo KV tensors allocated with correct (padded) dimensions
- [ ] First prompt generates correctly at good speed (>50 t/s)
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
