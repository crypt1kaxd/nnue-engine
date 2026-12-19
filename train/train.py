#!/usr/bin/env python3
"""
NNUE trainer for the C++ chess engine (Stage 4).

Reads compact 40-byte little-endian binary records produced by
`chess_engine.exe datagen` (see DATAGEN.md), trains a 768->256x2->32->32->1
NNUE network with PyTorch, exports the best-validation-loss checkpoint to a
documented float32 .nnue file (see NNUE_FORMAT.md), and verifies exported-file
inference against PyTorch on 100 random records.

Example (Kaggle / CUDA):
    python train/train.py --data train1.bin --epochs 10 --out net1.nnue --device cuda
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - allows syntax/pure-Python testing locally
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - torch is only required for training
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Architecture & Binary Format Constants (must match DATAGEN.md / NNUE_FORMAT.md)
# ---------------------------------------------------------------------------

RECORD_FMT = "<32sBBBbhH"
RECORD_SIZE = struct.calcsize(RECORD_FMT)
assert RECORD_SIZE == 40

NNUE_MAGIC = b"NNUE"
NNUE_VERSION = 1
NNUE_HEADER_FMT = "<4sIIIIIII"  # 32 bytes
NNUE_HEADER_SIZE = struct.calcsize(NNUE_HEADER_FMT)
assert NNUE_HEADER_SIZE == 32

INPUT_DIM = 768      # 12 piece types * 64 squares per perspective
HIDDEN1_DIM = 256    # per perspective (concatenated = 512)
CONCAT_DIM = HIDDEN1_DIM * 2
HIDDEN2_DIM = 32
HIDDEN3_DIM = 32
OUTPUT_DIM = 1
SCALE_CP = 400.0

PIECE_CHARS = "PNBRQKpnbrqk"
CHAR_TO_PIECE = {ch: i for i, ch in enumerate(PIECE_CHARS)}
EMPTY_PIECE = 12


# ---------------------------------------------------------------------------
# Pure-Python helpers (usable without numpy or torch for local verification)
# ---------------------------------------------------------------------------

def stable_sigmoid(x: float) -> float:
    x = max(-60.0, min(60.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def decode_record_bytes(raw: bytes) -> Tuple[List[int], int, int, int, int, int, int, int]:
    """Decode one 40-byte datagen record into (pieces[64], stm, castling, ep, hm, result_w, score_w, fm)."""
    board_bytes, flags, ep_sq, halfmove, result_w, score_w, fullmove = struct.unpack(RECORD_FMT, raw)
    pieces = [EMPTY_PIECE] * 64
    for i in range(32):
        b = board_bytes[i]
        pieces[2 * i] = b & 0x0F
        pieces[2 * i + 1] = (b >> 4) & 0x0F
    stm = flags & 1          # 0=White, 1=Black
    castling = (flags >> 1) & 0x0F
    return pieces, stm, castling, ep_sq, halfmove, result_w, score_w, fullmove


def record_to_fen_py(raw: bytes) -> Tuple[str, int, int]:
    """Decode one 40-byte datagen record into (fen, white_score_cp, white_result)."""
    pieces, stm, castling, ep_sq, halfmove, result_w, score_w, fullmove = decode_record_bytes(raw)
    ranks: List[str] = []
    for r in range(7, -1, -1):
        empty = 0
        row_chars: List[str] = []
        for f in range(8):
            p = pieces[r * 8 + f]
            if p >= EMPTY_PIECE:
                empty += 1
            else:
                if empty > 0:
                    row_chars.append(str(empty))
                    empty = 0
                row_chars.append(PIECE_CHARS[p])
        if empty > 0:
            row_chars.append(str(empty))
        ranks.append("".join(row_chars))

    stm_ch = "w" if stm == 0 else "b"
    castle_chars = []
    if castling & 1: castle_chars.append("K")
    if castling & 2: castle_chars.append("Q")
    if castling & 4: castle_chars.append("k")
    if castling & 8: castle_chars.append("q")
    castle_str = "".join(castle_chars) if castle_chars else "-"

    if ep_sq < 64:
        ep_str = chr(ord("a") + (ep_sq & 7)) + str((ep_sq >> 3) + 1)
    else:
        ep_str = "-"

    fen = f"{'/'.join(ranks)} {stm_ch} {castle_str} {ep_str} {halfmove} {fullmove}"
    return fen, score_w, result_w


def parse_fen_features(fen: str) -> Tuple[List[int], List[int], int]:
    """
    Parse a FEN string into (stm_features, nstm_features, stm).

    Piece index relative to perspective:
      0..5  = own P, N, B, R, Q, K
      6..11 = opponent p, n, b, r, q, k
    For Black's perspective, squares are flipped vertically (sq ^ 56).
    Feature id = rel_piece * 64 + rel_sq.
    """
    parts = fen.strip().split()
    if len(parts) < 2:
        raise ValueError(f"Invalid FEN: {fen!r}")
    placement, stm_str = parts[0], parts[1]
    if stm_str == "w":
        stm = 0
    elif stm_str == "b":
        stm = 1
    else:
        raise ValueError(f"Invalid side to move in FEN: {fen!r}")

    w_feats: List[int] = []
    b_feats: List[int] = []
    r = 7
    f = 0
    for ch in placement:
        if ch == "/":
            if f != 8 or r == 0:
                raise ValueError(f"Invalid FEN rank layout: {fen!r}")
            r -= 1
            f = 0
        elif "1" <= ch <= "8":
            f += int(ch)
        elif ch in CHAR_TO_PIECE:
            p = CHAR_TO_PIECE[ch]
            sq = r * 8 + f
            w_feats.append(p * 64 + sq)
            b_feats.append(((p + 6) % 12) * 64 + (sq ^ 56))
            f += 1
        else:
            raise ValueError(f"Invalid piece char {ch!r} in FEN: {fen!r}")
    if r != 0 or f != 8:
        raise ValueError(f"Incomplete FEN placement: {fen!r}")

    if stm == 0:
        return w_feats, b_feats, stm
    return b_feats, w_feats, stm


def compute_target_py(score_w: int, result_w: int, stm: int, lam: float) -> Tuple[float, float]:
    """Convert White-perspective (score_w, result_w) to STM perspective and compute training target."""
    sign = 1.0 if stm == 0 else -1.0
    score_stm = sign * float(score_w)
    result_stm = sign * float(result_w)
    result_mapped = 0.5 * (result_stm + 1.0)  # win=1.0, draw=0.5, loss=0.0
    target = lam * stable_sigmoid(score_stm / SCALE_CP) + (1.0 - lam) * result_mapped
    return score_stm, target


# ---------------------------------------------------------------------------
# Reference NNUE loader & inference (works with numpy alone)
# ---------------------------------------------------------------------------

def _require_numpy() -> None:
    if np is None:
        raise RuntimeError("numpy is required for this operation.")


def _require_torch() -> None:
    if np is None or torch is None:
        raise RuntimeError("Both numpy and PyTorch are required for training.")


def load_nnue_file(path: str) -> Dict[str, "np.ndarray"]:
    """Load an exported .nnue file and verify header magic, version, dims, and byte size."""
    _require_numpy()
    with open(path, "rb") as f:
        header = f.read(NNUE_HEADER_SIZE)
        if len(header) != NNUE_HEADER_SIZE:
            raise ValueError(f"Truncated .nnue header in {path}")
        magic, version, in_d, h1_d, h2_d, h3_d, out_d, reserved = struct.unpack(NNUE_HEADER_FMT, header)
        if magic != NNUE_MAGIC:
            raise ValueError(f"Bad magic {magic!r}, expected {NNUE_MAGIC!r}")
        if version != NNUE_VERSION:
            raise ValueError(f"Unsupported version {version}, expected {NNUE_VERSION}")
        if (in_d, h1_d, h2_d, h3_d, out_d) != (INPUT_DIM, HIDDEN1_DIM, HIDDEN2_DIM, HIDDEN3_DIM, OUTPUT_DIM):
            raise ValueError(
                f"Unexpected architecture dims {(in_d, h1_d, h2_d, h3_d, out_d)}; "
                f"expected {(INPUT_DIM, HIDDEN1_DIM, HIDDEN2_DIM, HIDDEN3_DIM, OUTPUT_DIM)}"
            )
        raw_weights = f.read()

    expected_floats = (
        INPUT_DIM * HIDDEN1_DIM
        + HIDDEN1_DIM
        + HIDDEN2_DIM * CONCAT_DIM
        + HIDDEN2_DIM
        + HIDDEN3_DIM * HIDDEN2_DIM
        + HIDDEN3_DIM
        + OUTPUT_DIM * HIDDEN3_DIM
        + OUTPUT_DIM
    )
    if len(raw_weights) != expected_floats * 4:
        raise ValueError(
            f"Unexpected weight payload size {len(raw_weights)} bytes, expected {expected_floats * 4}"
        )

    arr = np.frombuffer(raw_weights, dtype="<f4")
    off = 0

    def take(shape: Tuple[int, ...]) -> "np.ndarray":
        nonlocal off
        n = int(np.prod(shape))
        view = arr[off : off + n].reshape(shape).copy()
        off += n
        return view

    return {
        "acc_weight": take((INPUT_DIM, HIDDEN1_DIM)),
        "acc_bias": take((HIDDEN1_DIM,)),
        "fc1_weight": take((HIDDEN2_DIM, CONCAT_DIM)),
        "fc1_bias": take((HIDDEN2_DIM,)),
        "fc2_weight": take((HIDDEN3_DIM, HIDDEN2_DIM)),
        "fc2_bias": take((HIDDEN3_DIM,)),
        "out_weight": take((OUTPUT_DIM, HIDDEN3_DIM)),
        "out_bias": take((OUTPUT_DIM,)),
    }


def evaluate_fen_nnue(weights: Dict[str, "np.ndarray"], fen: str) -> float:
    """Reference inference: evaluate a FEN using loaded .nnue float32 weights -> centipawns (STM)."""
    _require_numpy()
    stm_feats, nstm_feats, _ = parse_fen_features(fen)

    acc_w = weights["acc_weight"]
    acc_b = weights["acc_bias"]

    stm_acc = acc_b.copy()
    if stm_feats:
        stm_acc += acc_w[stm_feats].sum(axis=0)

    nstm_acc = acc_b.copy()
    if nstm_feats:
        nstm_acc += acc_w[nstm_feats].sum(axis=0)

    x = np.concatenate([stm_acc, nstm_acc], axis=0)
    x = np.clip(x, 0.0, 1.0)
    x = np.clip(weights["fc1_weight"] @ x + weights["fc1_bias"], 0.0, 1.0)
    x = np.clip(weights["fc2_weight"] @ x + weights["fc2_bias"], 0.0, 1.0)
    cp = (weights["out_weight"] @ x + weights["out_bias"])[0]
    return float(cp)


# ---------------------------------------------------------------------------
# Vectorized NumPy memmap reader
# ---------------------------------------------------------------------------

def open_dataset_memmap(path: str, max_records: Optional[int] = None) -> "np.memmap":
    """Memory-map a flat 40-byte-per-record datagen binary file."""
    _require_numpy()
    dtype = np.dtype([
        ("board", np.uint8, (32,)),
        ("flags", np.uint8),
        ("ep_square", np.uint8),
        ("halfmove_clock", np.uint8),
        ("result", np.int8),
        ("score", "<i2"),
        ("fullmove_number", "<u2"),
    ])
    assert dtype.itemsize == RECORD_SIZE

    file_size = os.path.getsize(path)
    if file_size % RECORD_SIZE != 0:
        raise ValueError(f"File size {file_size} is not a multiple of {RECORD_SIZE} bytes: {path}")
    total_records = file_size // RECORD_SIZE
    if total_records == 0:
        raise ValueError(f"Dataset is empty: {path}")
    if max_records is not None and max_records > 0:
        total_records = min(total_records, max_records)

    return np.memmap(path, dtype=dtype, mode="r", shape=(total_records,))


def decode_batch_numpy(
    records: "np.ndarray",
    lam: float,
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray", "np.ndarray"]:
    """
    Vectorized decode of a slice/gather of B structured records.

    Returns:
        stm_feats:  int64 [M] active feature indices for side-to-move perspective
        nstm_feats: int64 [M] active feature indices for opponent perspective
        offsets:    int64 [B] start offset in stm_feats/nstm_feats for each record
        targets:    float32 [B] training target in [0, 1] from STM perspective
    """
    board_bytes = records["board"]  # uint8 [B, 32]
    b = board_bytes.shape[0]

    # Unpack 4-bit nibbles into [B, 64] piece array (no Python loops).
    pieces = np.empty((b, 64), dtype=np.uint8)
    pieces[:, 0::2] = board_bytes & 0x0F
    pieces[:, 1::2] = board_bytes >> 4

    rows, sqs = np.nonzero(pieces < EMPTY_PIECE)
    p = pieces[rows, sqs].astype(np.int64)

    w_feat = p * 64 + sqs
    b_feat = ((p + 6) % 12) * 64 + (sqs ^ 56)

    stm = (records["flags"] & 1).astype(np.int8)  # 0=White, 1=Black
    row_is_black = stm[rows].astype(bool)

    stm_feats = np.where(row_is_black, b_feat, w_feat)
    nstm_feats = np.where(row_is_black, w_feat, b_feat)

    # rows is guaranteed sorted in non-decreasing order by np.nonzero.
    counts = np.bincount(rows, minlength=b)
    offsets = np.empty(b, dtype=np.int64)
    offsets[0] = 0
    if b > 1:
        np.cumsum(counts[:-1], out=offsets[1:])

    sign = np.where(stm == 0, 1.0, -1.0).astype(np.float32)
    score_stm = sign * records["score"].astype(np.float32)
    result_stm = sign * records["result"].astype(np.float32)
    result_mapped = 0.5 * (result_stm + 1.0)

    x = np.clip(score_stm / SCALE_CP, -60.0, 60.0)
    score_prob = 1.0 / (1.0 + np.exp(-x))
    targets = (lam * score_prob + (1.0 - lam) * result_mapped).astype(np.float32)

    return stm_feats, nstm_feats, offsets, targets


# ---------------------------------------------------------------------------
# PyTorch Model, Training & Export
# ---------------------------------------------------------------------------

def build_model() -> "nn.Module":
    _require_torch()

    class NNUENet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.acc_weight = nn.Parameter(torch.empty(INPUT_DIM, HIDDEN1_DIM))
            self.acc_bias = nn.Parameter(torch.zeros(HIDDEN1_DIM))
            self.fc1 = nn.Linear(CONCAT_DIM, HIDDEN2_DIM)
            self.fc2 = nn.Linear(HIDDEN2_DIM, HIDDEN3_DIM)
            # Internal output layer trains in scaled logit space (cp / 400.0) so
            # AdamW with lr=1e-3 converges smoothly; SCALE_CP is folded into
            # out_weight/out_bias when exporting to .nnue.
            self.out = nn.Linear(HIDDEN3_DIM, OUTPUT_DIM)

            # Initialize so ~half of CReLU units start strictly active in (0, 1).
            nn.init.normal_(self.acc_weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.acc_bias)
            nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity="relu")
            nn.init.zeros_(self.fc1.bias)
            nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity="relu")
            nn.init.zeros_(self.fc2.bias)
            nn.init.normal_(self.out.weight, mean=0.0, std=0.1)
            nn.init.zeros_(self.out.bias)

        def forward(
            self,
            stm_feats: "torch.Tensor",
            nstm_feats: "torch.Tensor",
            offsets: "torch.Tensor",
        ) -> "torch.Tensor":
            stm_acc = F.embedding_bag(stm_feats, self.acc_weight, offsets=offsets, mode="sum") + self.acc_bias
            nstm_acc = F.embedding_bag(nstm_feats, self.acc_weight, offsets=offsets, mode="sum") + self.acc_bias
            x = torch.cat([stm_acc, nstm_acc], dim=1)
            x = torch.clamp(x, 0.0, 1.0)
            x = torch.clamp(self.fc1(x), 0.0, 1.0)
            x = torch.clamp(self.fc2(x), 0.0, 1.0)
            return self.out(x).squeeze(-1) * SCALE_CP

    return NNUENet()


def export_nnue(model: "nn.Module", out_path: str) -> None:
    """Export PyTorch NNUE model to little-endian float32 .nnue binary file."""
    _require_torch()
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    sd = {k: v.detach().to("cpu", dtype=torch.float32).contiguous() for k, v in model.state_dict().items()}

    # Fold SCALE_CP into the exported output layer so inference outputs centipawns directly.
    out_w = (sd["out.weight"] * SCALE_CP).contiguous()
    out_b = (sd["out.bias"] * SCALE_CP).contiguous()

    header = struct.pack(
        NNUE_HEADER_FMT,
        NNUE_MAGIC,
        NNUE_VERSION,
        INPUT_DIM,
        HIDDEN1_DIM,
        HIDDEN2_DIM,
        HIDDEN3_DIM,
        OUTPUT_DIM,
        0,  # reserved
    )

    arrays = [
        sd["acc_weight"].numpy().astype("<f4", copy=False),  # [768, 256]
        sd["acc_bias"].numpy().astype("<f4", copy=False),    # [256]
        sd["fc1.weight"].numpy().astype("<f4", copy=False),  # [32, 512]
        sd["fc1.bias"].numpy().astype("<f4", copy=False),    # [32]
        sd["fc2.weight"].numpy().astype("<f4", copy=False),  # [32, 32]
        sd["fc2.bias"].numpy().astype("<f4", copy=False),    # [32]
        out_w.numpy().astype("<f4", copy=False),             # [1, 32]
        out_b.numpy().astype("<f4", copy=False),             # [1]
    ]

    with open(out_path, "wb") as f:
        f.write(header)
        for arr in arrays:
            f.write(arr.tobytes(order="C"))


def self_test_export(model: "nn.Module", data_mm: "np.memmap", nnue_path: str, device: "torch.device", seed: int) -> None:
    """Verify exported .nnue reference inference matches PyTorch output within 1e-3 on 100 random records."""
    _require_torch()
    weights = load_nnue_file(nnue_path)
    rng = np.random.default_rng(seed + 12345)
    n_test = min(100, len(data_mm))
    sample_indices = rng.choice(len(data_mm), size=n_test, replace=False)

    model.eval()
    max_diff = 0.0
    with torch.no_grad():
        batch = np.asarray(data_mm[sample_indices])
        stm_f, nstm_f, offsets, _ = decode_batch_numpy(batch, lam=0.7)
        pt_out = model(
            torch.from_numpy(stm_f).to(device),
            torch.from_numpy(nstm_f).to(device),
            torch.from_numpy(offsets).to(device),
        ).cpu().numpy()

    for i, rec_idx in enumerate(sample_indices):
        raw = data_mm[rec_idx].tobytes()
        fen, _, _ = record_to_fen_py(raw)
        ref_cp = evaluate_fen_nnue(weights, fen)
        diff = abs(float(pt_out[i]) - ref_cp)
        if diff > max_diff:
            max_diff = diff

    print(f"Self-test ({n_test} random records): max_abs_diff = {max_diff:.6f} cp (tolerance 1e-3)")
    if max_diff >= 1e-3:
        raise AssertionError(f"Export self-test failed: max_abs_diff={max_diff} >= 1e-3")
    print("Self-test PASSED.")


def run_eval_loop(
    model: "nn.Module",
    data_mm: "np.memmap",
    indices: "np.ndarray",
    batch_size: int,
    lam: float,
    device: "torch.device",
) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            idx = indices[start : start + batch_size]
            batch = np.asarray(data_mm[idx])
            stm_f, nstm_f, offsets, targets = decode_batch_numpy(batch, lam)

            t_stm = torch.from_numpy(stm_f).to(device, non_blocking=True)
            t_nstm = torch.from_numpy(nstm_f).to(device, non_blocking=True)
            t_off = torch.from_numpy(offsets).to(device, non_blocking=True)
            t_tgt = torch.from_numpy(targets).to(device, non_blocking=True)

            out_cp = model(t_stm, t_nstm, t_off)
            pred = torch.sigmoid(out_cp / SCALE_CP)
            loss = F.mse_loss(pred, t_tgt, reduction="sum")
            total_loss += float(loss.item())
            total_count += len(idx)

    return total_loss / max(1, total_count)


def train(args: argparse.Namespace) -> None:
    _require_torch()

    device_str = args.device
    if device_str is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    data_mm = open_dataset_memmap(args.data, args.max_records)
    num_records = len(data_mm)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(num_records)
    n_val = max(1, int(num_records * 0.02)) if num_records >= 2 else 0
    val_idx = perm[:n_val]
    train_idx = perm[n_val:] if n_val > 0 else perm

    print(
        f"Loaded {num_records:,} records from {args.data} "
        f"(train={len(train_idx):,}, val={len(val_idx):,})"
    )
    print(
        f"Config: device={device}, epochs={args.epochs}, batch_size={args.batch_size}, "
        f"lr={args.lr}, weight_decay={args.weight_decay}, lambda={args.lam}, seed={args.seed}"
    )

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, "torch.Tensor"]] = None

    t_global = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        rng.shuffle(train_idx)

        model.train()
        train_loss_sum = 0.0
        seen = 0

        for start in range(0, len(train_idx), args.batch_size):
            idx = train_idx[start : start + args.batch_size]
            batch = np.asarray(data_mm[idx])
            stm_f, nstm_f, offsets, targets = decode_batch_numpy(batch, args.lam)

            t_stm = torch.from_numpy(stm_f).to(device, non_blocking=True)
            t_nstm = torch.from_numpy(nstm_f).to(device, non_blocking=True)
            t_off = torch.from_numpy(offsets).to(device, non_blocking=True)
            t_tgt = torch.from_numpy(targets).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            out_cp = model(t_stm, t_nstm, t_off)
            pred = torch.sigmoid(out_cp / SCALE_CP)
            loss = F.mse_loss(pred, t_tgt)
            loss.backward()
            optimizer.step()

            bs = len(idx)
            train_loss_sum += float(loss.item()) * bs
            seen += bs

        scheduler.step()
        train_loss = train_loss_sum / max(1, seen)
        val_loss = run_eval_loop(model, data_mm, val_idx, args.batch_size, args.lam, device) if len(val_idx) > 0 else train_loss

        elapsed = time.perf_counter() - t0
        rec_per_sec = seen / max(1e-9, elapsed)
        cur_lr = scheduler.get_last_lr()[0]

        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            export_nnue(model, args.out)
            marker = " *"

        print(
            f"Epoch {epoch:3d}/{args.epochs} | train_loss {train_loss:.6f} | val_loss {val_loss:.6f} | "
            f"{rec_per_sec:,.0f} rec/s | {elapsed:.2f}s | lr {cur_lr:.2e}{marker}",
            flush=True,
        )

    total_time = time.perf_counter() - t_global
    print(f"Training complete in {total_time:.2f}s. Best val_loss={best_val:.6f} at epoch {best_epoch}.")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        export_nnue(model, args.out)

    print(f"Exported best model to {args.out} ({os.path.getsize(args.out):,} bytes).")
    self_test_export(model, data_mm, args.out, device, args.seed)


# ---------------------------------------------------------------------------
# Pure-Python decode smoke test (runs locally even without numpy/torch)
# ---------------------------------------------------------------------------

def run_decode_test(path: str, count: int, lam: float) -> None:
    file_size = os.path.getsize(path)
    if file_size % RECORD_SIZE != 0:
        raise ValueError(f"File size {file_size} not divisible by {RECORD_SIZE}")
    total = file_size // RECORD_SIZE
    n = min(count, total)
    print(f"Pure-Python decode check on {path}: {total:,} records ({file_size:,} bytes)")
    with open(path, "rb") as f:
        for i in range(n):
            raw = f.read(RECORD_SIZE)
            fen, score_w, result_w = record_to_fen_py(raw)
            stm_f, nstm_f, stm = parse_fen_features(fen)
            score_stm, target = compute_target_py(score_w, result_w, stm, lam)
            print(
                f"[{i}] {fen} | score_w={score_w} result_w={result_w} | "
                f"stm={stm} score_stm={score_stm:.0f} target={target:.4f} | "
                f"n_feats=({len(stm_f)}, {len(nstm_f)})"
            )
            assert len(stm_f) == len(nstm_f)
            assert all(0 <= x < INPUT_DIM for x in stm_f)
            assert all(0 <= x < INPUT_DIM for x in nstm_f)
            assert len(set(stm_f)) == len(stm_f)
            assert len(set(nstm_f)) == len(nstm_f)
    print("Pure-Python decode check PASSED.")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a 768->256x2->32->32->1 NNUE model.")
    parser.add_argument("--data", required=True, help="Path to datagen .bin file (40 bytes/record)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10)")
    parser.add_argument("--out", default="net1.nnue", help="Output .nnue file path (default: net1.nnue)")
    parser.add_argument("--max-records", type=int, default=None, help="Optional cap on records loaded")
    parser.add_argument("--batch-size", type=int, default=16384, help="Batch size (default: 16384)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate (default: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    parser.add_argument("--lambda", dest="lam", type=float, default=0.7, help="Score/result mix lambda (default: 0.7)")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None, help="Training device (auto if omitted)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split/shuffling/init (default: 42)")
    parser.add_argument(
        "--decode-test",
        type=int,
        default=0,
        help="Run a pure-Python decode verification on the first N records and exit (no torch required)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.decode_test > 0:
        run_decode_test(args.data, args.decode_test, args.lam)
        return 0
    train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
