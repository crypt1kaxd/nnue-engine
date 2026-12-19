# NNUE Binary Format Specification (`.nnue`)

This document specifies the exact byte-by-byte layout of the exported float32 network file produced by `train/train.py` and consumed by the C++ engine in Stage 5.

## Overview

- **Endianness:** Little-endian for all fields.
- **Header size:** **32 bytes**.
- **Weight precision:** IEEE-754 32-bit float (`float32`, little-endian `<f4`), row-major (`C` order).
- **Total file size:** **`857,508` bytes** (`32 + 214,369 * 4`).

## Architecture

1. **Input features (per perspective):** `768 = 12 * 64` sparse binary features.
   - `feature_id = rel_piece * 64 + rel_sq`
   - `rel_piece`:
     - `0..5`: own pieces (`P, N, B, R, Q, K`)
     - `6..11`: opponent pieces (`p, n, b, r, q, k`)
   - Square index `sq = rank * 8 + file` (`0 = a1`, `7 = h1`, ..., `56 = a8`, `63 = h8`).
   - **White's perspective:** `rel_piece = piece`, `rel_sq = sq`
   - **Black's perspective:** `rel_piece = (piece + 6) % 12`, `rel_sq = sq ^ 56` (vertical rank mirror)
2. **Accumulator (shared weights for both perspectives):**
   - `stm_acc  = acc_bias + sum(acc_weight[f] for f in stm_features)` → `[256]`
   - `nstm_acc = acc_bias + sum(acc_weight[f] for f in nstm_features)` → `[256]`
3. **Concatenation:** `x = concat(stm_acc, nstm_acc)` → `[512]`
4. **Activation:** `x = clamp(x, 0.0, 1.0)` (Clipped ReLU)
5. **Hidden layer 1:** `x = clamp(fc1_weight @ x + fc1_bias, 0.0, 1.0)` → `[32]`
6. **Hidden layer 2:** `x = clamp(fc2_weight @ x + fc2_bias, 0.0, 1.0)` → `[32]`
7. **Output layer:** `cp = (out_weight @ x + out_bias)[0]` → scalar centipawns from **side-to-move perspective**

> **Note on output scaling:** During training, `train/train.py` computes `out(x) * 400.0` so AdamW optimizes in logit space. On export, `400.0` is folded directly into `out_weight` and `out_bias`. C++ inference must **not** multiply the output by `400.0` again.

## Header Layout (bytes `0..31`)

Packed with `struct.pack("<4sIIIIIII", ...)`:

| Offset | Size (bytes) | Type | Field | Expected Value |
|---:|---:|---|---|---|
| `0` | `4` | `char[4]` | `magic` | `"NNUE"` (`0x4E 0x4E 0x55 0x45`) |
| `4` | `4` | `uint32` | `version` | `1` |
| `8` | `4` | `uint32` | `input_dim` | `768` |
| `12` | `4` | `uint32` | `hidden1_dim` | `256` (per perspective) |
| `16` | `4` | `uint32` | `hidden2_dim` | `32` |
| `20` | `4` | `uint32` | `hidden3_dim` | `32` |
| `24` | `4` | `uint32` | `output_dim` | `1` |
| `28` | `4` | `uint32` | `reserved` | `0` |

## Weight Payload Layout (bytes `32..857507`)

All tensors are contiguous little-endian `float32`, stored in C (row-major) order:

| Offset | Size (bytes) | Floats | Shape | Tensor | Indexing |
|---:|---:|---:|---|---|---|
| `32` | `786,432` | `196,608` | `[768][256]` | `accumulator_weight` | `w[feature_id * 256 + h]` |
| `786,464` | `1,024` | `256` | `[256]` | `accumulator_bias` | `b[h]` |
| `787,488` | `65,536` | `16,384` | `[32][512]` | `fc1_weight` | `w[out_idx * 512 + in_idx]` |
| `853,024` | `128` | `32` | `[32]` | `fc1_bias` | `b[out_idx]` |
| `853,152` | `4,096` | `1,024` | `[32][32]` | `fc2_weight` | `w[out_idx * 32 + in_idx]` |
| `857,248` | `128` | `32` | `[32]` | `fc2_bias` | `b[out_idx]` |
| `857,376` | `128` | `32` | `[1][32]` | `output_weight` | `w[in_idx]` (pre-scaled by `400.0`) |
| `857,504` | `4` | `1` | `[1]` | `output_bias` | `b[0]` (pre-scaled by `400.0`) |

**Total bytes:** `32 + 786,432 + 1,024 + 65,536 + 128 + 4,096 + 128 + 128 + 4 = 857,508`.

## Linear Layer Computation (C++ Reference)

For every linear layer with weight `[out_dim][in_dim]` and bias `[out_dim]`:

```cpp
for (int o = 0; o < out_dim; ++o) {
    float sum = bias[o];
    const float* row = weight + o * in_dim;
    for (int i = 0; i < in_dim; ++i) {
        sum += row[i] * x[i];
    }
    out[o] = sum;
}
```
