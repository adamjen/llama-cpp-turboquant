# TurboQuant + MTP Speculative Decoding Limitations

## Overview
This document covers known limitations when using TurboQuant (turbo2, turbo3, turbo4) KV cache compression with Multi-Token Prediction (MTP) speculative decoding.

## Known Limitations

### 1. Quantization Level Requirements for MTP Models

**Issue:** Lower quantization levels (Q4_K_M, Q5_0) degrade MTP head prediction accuracy below the acceptance threshold, resulting in ~0% draft token acceptance rates.

**Affected Models:** All MTP-capable models (Gemma 3/4, DeepSeek V3, etc.)

**Recommendation:**
- Use **Q6_K or higher** for MTP models with speculative decoding enabled
- Q8_0 provides best MTP head accuracy but uses more VRAM
- If using Q4_K_M or lower, disable speculative decoding (`--speculative 0`) as it adds compute overhead with zero speedup

### 2. TurboQuant + Speculative Decoding Performance

**Issue:** With turbo cache types (turbo2/turbo3/turbo4), the rotation matrix operations add latency to each verification step during speculative decoding.

**Impact:** 
- Base model throughput unaffected (~19-20 tok/s on RTX 4070)
- Speculative verification overhead may negate speedup from draft acceptance

**Recommendation:**
- Test both configurations (spec decoding enabled vs disabled) for your specific model/quantization combo
- For most setups, the turbo compression benefits outweigh speculative decoding overhead

### 3. Non-128-Aligned Head Dimensions

**Issue:** Models with head dimensions not divisible by 128 (e.g., DeepSeek V3/V4 with head_dim=192) require zero-padding of KV cache tensors for WHT operations in turbo kernels.

**Status:** Fixed in Phase 5 port - automatic padding is now applied during KV cache construction.

## Configuration Examples

### Recommended: Q6_K + TurboQuant (no spec decoding)
```bash
llama-server \
    --model /path/to/model.Q6_K.gguf \
    --kv-cache-type-k turbo4 \
    --kv-cache-type-v turbo4 \
    # No speculative decoding flag = disabled by default
```

### High Performance: Q8_0 + TurboQuant + Spec Decoding (if MTP head quality sufficient)
```bash
llama-server \
    --model /path/to/model.Q8_0.gguf \
    --kv-cache-type-k turbo4 \
    --kv-cache-type-v turbo4 \
    --speculative 3
```

### Avoid: Q4_K_M + Spec Decoding
```bash
# This combination results in ~0% draft acceptance
llama-server \
    --model /path/to/model.Q4_K_M.gguf \
    --kv-cache-type-k turbo4 \
    --speculative 3  # Will be ineffective, adds overhead only
```

## Technical Details

### Root Cause of Low Acceptance at Q4 Quantization
The MTP head weights are quantized separately from the main model. At Q4_K_M:
- Each weight is stored as 4-bit integers with per-group scaling (32-element groups)
- This introduces ~1-2% quantization error per weight on average
- Over thousands of layers, these errors compound in the MTP head output logits
- The verification step compares main model logits vs draft token logits
- Small quantization differences cause argmax mismatches → rejection

### Phase 5 Infrastructure (Ported)
The following fixes were ported from the atomic-llama-cpp-turboquant reference fork:

1. **Rotation Matrices** (`turbo_rotation`, `turbo_rotation_inv`): 128x128 WHT rotation matrices stored as F32 tensors, initialized after buffer clear
2. **InnerQ Scale Inv**: Per-channel scale vectors for Q/V equalization (128 floats, default all 1.0)
3. **Zero-Padding**: Automatic padding of head dimensions to next multiple of 128 for turbo types
4. **Destructor Guards**: Explicit nullification of rotation tensor pointers to prevent double-free

## References
- [llama.cpp TurboQuant Documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/turboquant.md)
- [Speculative Decoding Overview](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- Reference fork: [atomic-llama-cpp-turboquant](https://github.com/tomicBot-ai/atomic-llama-cpp-turboquant)
