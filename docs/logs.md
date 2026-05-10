# Turbo Diagnostic Logs

## 2026-05-10 — Run on port 18181 (after OOM fixes)

### Configuration
```
Model: Qwen3.6-27B-MTP-Q4_K_M.gguf
Cache: --cache-type-k turbo4 --cache-type-v turbo4
Speculative: --spec-type mtp --spec-draft-n-max 3
Context: --ctx-size 100000
GPU: -ngl 99 (full offload)
Parallel: --parallel 1 (MTP requirement)
Flash Attention: -fa on
```

### Result: Server ran, but two critical issues found

---

#### Issue 1: MTP Draft Acceptance = 0%

**Every decode step shows `accepted 0/3 draft tokens`.** The MTP head generates 3 speculative drafts but the main model rejects ALL of them consistently across 320+ decode steps.

Example from logs (repeated identically for every step):
```
D common_speculative_draft: called impl mtp, hist size = 278, call_count = 258, gen = 3
...
D slot update_slots: id  0 | task 0 | accepted 0/3 draft tokens, new n_tokens = 278
```

**Impact:** Speculative decoding provides **zero speedup**. The ~20 tok/s throughput is entirely from the main model doing single-token decoding. The MTP head adds compute overhead with no benefit.

**Possible causes to investigate:**
- MTP head weights not properly aligned with main model during quantization
- KV cache type `turbo4` incompatible with MTP draft quality
- Quantization (Q4_K_M) degrading MTP head accuracy below acceptance threshold
- Bug in MTP draft scoring/acceptance logic

---

#### Issue 2: `double free or corruption (!prev)` at Cleanup

After sending stop signal, the server crashes during destructor:

```
W srv          stop: cancel task, id_task = 0
I slot      release: id  0 | task 0 | stop processing: n_tokens = 337, truncated = 0
D ~llama_context:      CUDA0 compute buffer size is 495.0000 MiB, matches expectation of 495.0000 MiB
D ~llama_context:  CUDA_Host compute buffer size is 215.7852 MiB, matches expectation of 215.7852 MiB
double free or corruption (!prev)
```

**Impact:** Clean shutdown impossible — always crashes with heap corruption in `~llama_context`. Likely a memory management bug in the CUDA buffer cleanup path, possibly related to `turbo4` cache type freeing buffers that were already freed.

---

### VRAM Breakdown at Exit
```
|   - CUDA0 (RTX 3090)   | 24124 = 4093 + (17791 = 15036 +    2260 +     495) +        2239 |
|   - Host               |                   897 =   682 +       0 +     215                |
```

- Model weights: ~15 GiB on GPU
- KV context cache: ~2.2 GiB (small — only ~337 tokens generated)
- Compute buffers: ~495 MiB CUDA + ~216 MiB host
- Free VRAM at exit: ~4 GiB

### Performance Stats
| Metric | Value |
|--------|-------|
| Throughput | ~19.5 tok/s (P50) |
| Predicted tokens/sec | ~19.7 tok/s |
| Draft acceptance rate | 0% (0 out of 3 per step, across 320+ steps) |
| Effective speedup from MTP | None |
