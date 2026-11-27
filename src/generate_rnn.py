#!/usr/bin/env python3
"""Sample synthetic rows from a trained CharRNN checkpoint."""
import argparse
import os
import random
import time

import numpy as np
import torch

from model import CharRNN
from text_encode import BOS, without_bos, parse_generated_rows
import json


def generate(checkpoint_path, n_rows=500, temperature=0.8, max_chars=200,
             seed=42, device="cuda", top_p=None):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    chars = ckpt["chars"]
    stoi = ckpt["stoi"]
    vocab_size = len(chars)
    bos_id = stoi[BOS]

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = CharRNN(vocab_size, config["hidden_size"], config["num_layers"],
                    config["embedding_dim"], config["dropout"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    torch.manual_seed(seed)
    rng = random.Random(seed)

    rows = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(n_rows):
            state = model.init_hidden(1, device)
            x = torch.tensor([[bos_id]], dtype=torch.long, device=device)
            row_chars = []
            for _ in range(max_chars):
                logits, hidden = model(x, state)
                state = hidden
                # next-char distribution
                logp = logits[:, -1, :].squeeze(0)
                if temperature <= 0:
                    next_idx = torch.argmax(logp).item()
                else:
                    probs = torch.softmax(logp / temperature, dim=0)
                    # exclude BOS
                    probs[bos_id] = 0.0
                    probs = probs / probs.sum()
                    next_idx = torch.multinomial(probs, 1).item()
                ch = chars[next_idx]
                if ch == "\n":
                    break
                row_chars.append(ch)
                x = torch.tensor([[next_idx]], dtype=torch.long, device=device)
            row = "".join(row_chars)
            if row.strip():
                rows.append(row)
    elapsed = time.time() - t0
    text = "\n".join(rows)
    if text:
        text += "\n"
    return text, {"elapsed_sec": elapsed, "n_rows_raw": len(rows),
                  "temperature": temperature}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rows", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_chars", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/synthetic.csv")
    args = ap.parse_args()

    text, meta = generate(args.checkpoint, args.rows, args.temperature,
                          args.max_chars, args.seed, args.device)
    parsed, report = parse_generated_rows(text)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    header = "geography_name,total_population,median_household_age,poverty_count,median_household_income,housing_units,median_gross_rent,avg_household_size\n"
    import io, csv
    buf = io.StringIO()
    writer = csv.writer(buf)
    for row in parsed:
        writer.writerow(row)
    with open(args.out, "w") as f:
        f.write(header)
        f.write(buf.getvalue())
    meta["validity"] = report
    meta["n_valid_rows"] = len(parsed)
    print("saved", args.out)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
