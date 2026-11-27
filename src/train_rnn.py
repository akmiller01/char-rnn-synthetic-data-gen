#!/usr/bin/env python3
"""Train a character-level LSTM on the census CSV, in a single character sequence."""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import CharRNN, param_count, count_params_for
from text_encode import dataframe_to_text_with_bos


def build_vocab(text):
    chars = sorted(set(text))
    return chars, {ch: i for i, ch in enumerate(chars)}


def encode_text(text, stoi):
    return np.array([stoi[c] for c in text], dtype=np.int64)


def load_and_prepare(data_path, n_rows=None, seed=42, val_frac=0.1):
    df = pd.read_csv(data_path)
    if n_rows is not None and n_rows < len(df):
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(df), size=n_rows, replace=False)
        df = df.iloc[np.sort(keep)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    n_val = max(1, int(len(df) * val_frac))
    val_idx = set(idx[:n_val])
    train_rows = df.iloc[[i for i in idx if i not in val_idx]].reset_index(drop=True)
    val_rows = df.iloc[[i for i in idx if i in val_idx]].reset_index(drop=True)
    return train_rows, val_rows


def sample_windows(text, n_windows, window, rng):
    L = len(text)
    starts = rng.integers(0, L - window - 1, size=n_windows)
    return np.stack([text[s:s + window] for s in starts])


def run_step(model, text, rng, batch_size, window, device, optimizer=None,
             grad_clip=1.0):
    model.train(optimizer is not None)
    batch = sample_windows(text, batch_size, window, rng)
    x = torch.tensor(batch, dtype=torch.long, device=device)
    logits, _ = model(x[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
    if optimizer is not None:
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
    return loss.item()


def evaluate_loss(model, text, n_windows, window, rng, batch_size=16, device="cpu"):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for _ in range(max(1, n_windows // batch_size)):
            batch = sample_windows(text, batch_size, window, rng)
            x = torch.tensor(batch, dtype=torch.long, device=device)
            logits, _ = model(x[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            total += loss.item()
            count += 1
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/census_county.csv")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--embedding_dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--bptt", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="checkpoints/model.pt")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--val_every", type=int, default=200)
    ap.add_argument("--val_windows", type=int, default=64)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--force_finish", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_rows, val_rows = load_and_prepare(args.data, args.rows, args.seed)
    print(f"train rows: {len(train_rows)}, val rows: {len(val_rows)}")

    train_text = dataframe_to_text_with_bos(train_rows)
    val_text = dataframe_to_text_with_bos(val_rows)
    print(f"train text chars: {len(train_text)}, val text chars: {len(val_text)}")

    # vocab built from train+val text so all val chars are representable
    chars, stoi = build_vocab(train_text + val_text)
    vocab_size = len(chars)
    train_seq = encode_text(train_text, stoi)
    val_seq = encode_text(val_text, stoi)

    model = CharRNN(vocab_size, args.hidden, args.num_layers, args.embedding_dim, args.dropout).to(device)
    n_params = param_count(model)
    print(f"vocab: {vocab_size}, params: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)

    window = min(args.bptt, max(16, len(train_text) - 1))
    best_val = float("inf")
    best_state = None
    steps_since_improve = 0
    history = []
    t0 = time.time()
    for step in range(1, args.max_steps + 1):
        loss = run_step(model, train_seq, rng, args.batch_size, window, device, optimizer)
        if step % args.log_every == 0:
            print(f"step {step}/{args.max_steps}: loss {loss:.4f}")
        if step % args.val_every == 0 or step == 1:
            val_loss = evaluate_loss(model, val_seq, args.val_windows, window, rng, device=device)
            print(f"step {step}: val_loss {val_loss:.4f}")
            history.append({"step": step, "val_loss": val_loss})
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                steps_since_improve = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                steps_since_improve += 1
            if steps_since_improve >= args.patience and not args.force_finish:
                print(f"early stop at step {step} (best val {best_val:.4f})")
                break
    elapsed = time.time() - t0
    print(f"training done in {elapsed:.1f}s, best val {best_val:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "chars": chars,
        "stoi": stoi,
        "config": {
            "vocab_size": vocab_size,
            "hidden_size": args.hidden,
            "num_layers": args.num_layers,
            "embedding_dim": args.embedding_dim,
            "dropout": args.dropout,
        },
        "args": vars(args),
        "best_val_loss": best_val,
        "history": history,
        "n_params": n_params,
        "n_rows": len(train_rows),
        "elapsed_sec": elapsed,
    }, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
