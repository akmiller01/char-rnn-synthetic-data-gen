#!/usr/bin/env python3
import torch
import torch.nn as nn


class CharRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size=256, num_layers=2, embedding_dim=128,
                 dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.embedding_dim = embedding_dim
        self.dropout_p = dropout
        # separate LSTM for each layer, dropout applied between them (as in Karpathy)
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            inp = embedding_dim if i == 0 else hidden_size
            self.layers.append(nn.LSTM(inp, hidden_size, batch_first=True))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, vocab_size)
        # forget gate bias init to 1
        with torch.no_grad():
            for lstm in self.layers:
                lstm.bias_ih_l0.data[self.hidden_size:2 * self.hidden_size].fill_(1.0)
                lstm.bias_hh_l0.data[self.hidden_size:2 * self.hidden_size].fill_(1.0)
        nn.init.orthogonal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, hidden=None):
        emb = self.embedding(x)
        if hidden is None:
            hidden = [(None, None)] * self.num_layers
        out = emb
        for li, lstm in enumerate(self.layers):
            h_in, c_in = hidden[li]
            out, (h_out, c_out) = lstm(out, (h_in, c_in)) if h_in is not None else lstm(out)
            if li < self.num_layers - 1:
                out = self.dropout(out)
            hidden[li] = (h_out, c_out)
        logits = self.head(out)
        return logits, hidden

    def init_hidden(self, batch_size, device):
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        # per-layer (h, c) with shape (1, batch, hidden) each (num_layers=1 per module)
        per_layer = []
        for li in range(self.num_layers):
            per_layer.append((h0[li:li + 1].clone(), c0[li:li + 1].clone()))
        return per_layer


def param_count(model):
    return sum(p.numel() for p in model.parameters())


def count_params_for(vocab_size, hidden_size, num_layers=2, embedding_dim=128):
    p = vocab_size * embedding_dim
    for i in range(num_layers):
        inp = embedding_dim if i == 0 else hidden_size
        p += 4 * (inp + hidden_size) * hidden_size
        p += 8 * hidden_size
    p += hidden_size * vocab_size + vocab_size
    return p
