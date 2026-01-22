import torch
from torch.utils.data import TensorDataset, DataLoader

def read_dataset(path: str) -> list[str]:
    lines: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            seq = parts[1].strip() if len(parts) > 1 else parts[0].strip()
            lines.append(seq)
    return lines

def build_vocab(sequences: list[str]) -> tuple[dict, dict]:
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

def tokenize(sequences: list[str], vocab: dict, max_len: int | None = None) -> torch.Tensor:
    token_ids = []
    for seq in sequences:
        ids = [vocab.get(tok, 0) for tok in seq.split()]
        token_ids.append(ids)
    if max_len is None:
        max_len = max(len(x) for x in token_ids)
    padded = [(ids[:max_len] + [0] * max(0, max_len - len(ids))) for ids in token_ids]
    return torch.tensor(padded, dtype=torch.long)

def prepare_data(data_path: str, batch_size: int = 8):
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
