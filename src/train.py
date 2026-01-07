import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from src.model import MiniTransformer


import os
from typing import List, Tuple

def read_dataset(path: str) -> List[str]:
    lines: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            seq = parts[1].strip() if len(parts) > 1 else parts[0].strip()
            lines.append(seq)
    return lines

def build_vocab(sequences: List[str]) -> Tuple[dict, dict]:
    vocab = {"<PAD>": 0}
    inv = {0: "<PAD>"}
    idx = 1
    for seq in sequences:
        for tok in seq.split():
            if tok not in vocab:
                vocab[tok] = idx
                inv[idx] = tok
                idx += 1
    return vocab, inv

def tokenize(sequences: List[str], vocab: dict, max_len: int | None = None) -> torch.Tensor:
    token_ids = []
    for seq in sequences:
        ids = [vocab.get(tok, 0) for tok in seq.split()]
        token_ids.append(ids)
    if max_len is None:
        max_len = max(len(x) for x in token_ids)
    padded = [(ids[:max_len] + [0] * max(0, max_len - len(ids))) for ids in token_ids]
    return torch.tensor(padded, dtype=torch.long)

def prepare_data(batch_size: int = 8):
    data_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "dataset.txt"))
    sequences = read_dataset(data_path)
    if not sequences:
        raise RuntimeError(f"No sequences found in {data_path}")
    vocab, _inv = build_vocab(sequences)
    X = tokenize(sequences, vocab)
    # Create causal LM targets (next-token prediction). Use pad idx 0.
    Y = torch.zeros_like(X)
    Y[:, :-1] = X[:, 1:]
    Y[:, -1] = 0
    dataset = TensorDataset(X, Y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader, len(vocab)

def train():
    batch_size = 8
    loader, vocab_size = prepare_data(batch_size)
    model = MiniTransformer(vocab_size)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)

    epochs = 10
    for epoch in range(epochs):
        epoch_loss = 0.0
        n = 0
        for xb, yb in loader:
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1), ignore_index=0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
            n += xb.size(0)
        epoch_loss /= max(1, n)
        print(f"Epoch {epoch+1}, Loss: {epoch_loss:.4f}, Vocab: {vocab_size}")


if __name__ == "__main__":
    train()
