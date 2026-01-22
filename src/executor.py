import torch
import torch.nn.functional as F

class Executor:

    def train(
        self,
        loader: torch.utils.data.DataLoader,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epochs: int = 100,
    ):
        for epoch in range(epochs):
            epoch_loss = 0.0
            n = 0
            correct_total = 0
            total_tokens = 0
            for xb, yb in loader:
                logits: torch.Tensor = model(xb)
                loss = F.cross_entropy(
                    logits.view(-1, logits.shape[-1]), yb.view(-1), ignore_index=0
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
                n += xb.size(0)

                # compute token-level precision (top-1) ignoring padding (index 0)
                preds = logits.argmax(dim=-1)
                mask = yb != 0
                correct = ((preds == yb) & mask).sum().item()
                total = mask.sum().item()
                correct_total += correct
                total_tokens += total

            epoch_loss /= max(1, n)
            precision = (correct_total / total_tokens) if total_tokens > 0 else 0.0
            epoch_str = f"Epoch {epoch+1}"
            loss_str = f"Loss: {epoch_loss:.4f}"
            precision_str = f"Precision: {precision:.2%}"
            print(
                f"{epoch_str}, {loss_str}, {precision_str}"
            )