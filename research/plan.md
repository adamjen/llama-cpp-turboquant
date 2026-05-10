# Fix: MTP Head KV Cache Crash (`ggml_new_tensor` assertion failure)

## Error Summary

```
/media/adam/D_DRIVE/LLM/llama-cpp-am17an/ggml/src/ggml.c:1810: GGML_ASSERT(obj_new) failed
```

**Stack trace:**
```
#3  ggml_new_tensor() → libggml-base.so.0
#4  ggml_new_tensor_2d() → libggml-base.so.0
#5  llama_kv_cache::llama_kv_cache(...) → libllama.so.0
#6  llama_model::create_memory() → libllama.so.0
#7  llama_context::llama_context(...) → libllama.so.0
#8  common_speculative_init() → libllama-common.so.0   ← MTP head init
```

**Root cause:** `ggml_new_object()` returns NULL because the ggml context's memory pool is exhausted when trying to allocate auxiliary tensors (rotation matrices) during KV cache construction for the MTP draft head model.

## Why It Happens

### Model Architecture
- **Main model (Qwen3.6-27B with TurboQuant):** Every 4th layer gets KV cache → `n_layer_kv ≈ 16`
- **MTP head model (qwen35_mtp):** Only the last MTP block has KV cache (`kv_only_nextn = true`, `nextn_predict_layers = 1`) → `n_layer_kv = 1`

### Initial Context Sizing Bug

In `llama_kv_cache::llama_kv_cache()`, the `ctx_for_buft()` lambda creates a ggml context with:
```cpp
.mem_size = size_t(2u*(1 + n_stream)*n_layer_kv * ggml_tensor_overhead())
```

This only accounts for **tensor metadata overhead** (~144 bytes/tensor), NOT actual data buffers.

For the MTP model (`n_layer_kv=1, n_stream=1`):
- Initial context size = `2 * 2 * 1 * 144 = 576 bytes` (barely enough for metadata)

Then during construction, when TurboQuant types are detected:
```cpp
turbo_rotation = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 128);   // needs 64KB data!
turbo_rotation_inv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 128); // needs 64KB data!
```

`ggml_new_tensor_2d` with `view_src == NULL && !ctx->no_alloc` tries to allocate **data** in the pool → fails because only 576 bytes were reserved.

### Why First Model Load Works
- Main model has `n_layer_kv ≈ 16` (TurboQuant layers)
- Initial context = `2 * 2 * 16 * 144 = 9,216 bytes` — enough for metadata of ~64 tensors
- Rotation matrices fit within the remaining space

### Why MTP Head Fails
- Only `n_layer_kv = 1` → tiny initial context (576 bytes)
- No room for rotation matrix data buffers

## The Fix

**File:** `/media/adam/D_DRIVE/LLM/llama-cpp-am17an/src/llama-kv-cache.cpp`

### Change: `ctx_for_buft()` lambda — increase initial context size to account for auxiliary tensor data

The current formula only reserves metadata space. We need to also reserve space for the 3 auxiliary tensors that are lazily created during construction:
- `turbo_rotation` (128×128 F32 = 64KB data)
- `turbo_rotation_inv` (128×128 F32 = 64KB data)  
- `turbo_innerq_scale_inv` (128 F32 = 512B data)

**Current:**
```cpp
.mem_size = size_t(2u*(1 + n_stream)*n_layer_kv * ggml_tensor_overhead()),
```

**Fixed:**
```cpp
// Reserve space for KV cache tensor metadata + auxiliary tensors (rotation matrices, scale_inv)
const uint64_t aux_tensors = 3; // turbo_rotation + turbo_rotation_inv + turbo_innerq_scale_inv
const size_t aux_data_size = 2 * 128 * 128 * sizeof(float) + INNERQ_MAX_CHANNELS * sizeof(float);
.mem_size = size_t(2u*(1 + n_stream)*n_layer_kv * ggml_tensor_overhead() 
                   + aux_tensors * ggml_tensor_overhead() 
                   + aux_data_size),
```

This ensures the initial context has enough room for:
1. KV cache tensor metadata (existing)
2. Auxiliary tensor metadata (+3 tensors)
3. **Auxiliary tensor data buffers** (~129KB new)

### Why This Works
- For models with many KV layers (`n_layer_kv ≥ 4`): the existing space is already sufficient; this adds a small buffer
- For MTP model (`n_layer_kv = 1`): adds ~129KB of data space, which fits within available GPU memory (6GB free)
- The tensors are later moved to backend buffers via `ggml_backend_alloc_ctx_tensors_from_buft()`

## Files to Modify

| File | Change |
|------|--------|
| `src/llama-kv-cache.cpp` | Increase initial context size in `ctx_for_buft()` lambda (line ~136) |

## Verification Steps
1. Rebuild: `cd build && make -j$(nproc)`
2. Run server with MTP model and verify no crash during warmup
3. Check that both main model and MTP head load successfully
4. Verify generation works correctly
