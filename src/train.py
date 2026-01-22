import os
import torch.optim as optim

from src.model import MiniTransformer
from src.executor import Executor
from src.data import prepare_data

def main():
    batch_size = 8
    data_path = os.path.normpath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "data",
            "dataset.txt"
        )
    )
    loader, vocab_size = prepare_data(data_path=data_path, batch_size=batch_size)
    model = MiniTransformer(vocab_size)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    executor = Executor()
    executor.train(loader=loader, model=model, optimizer=optimizer, epochs=100)

if __name__ == "__main__":
    main()