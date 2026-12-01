import torch
import torch.nn as nn
import torch.optim as optim
import json
import os

from model.book_model import BookMLP
from model.dataloader import prepare_data

MODEL_PATH = "model/book_mlp.pt"
METRICS_PATH = "model/metrics.json"


def train(epochs=30, lr=0.001, hidden_dim=256, dropout_rate=0.3, batch_size=16):
    train_loader, test_loader, input_dim, le = prepare_data(batch_size=batch_size)

    model = BookMLP(input_dim=input_dim, hidden_dim=hidden_dim, dropout_rate=dropout_rate)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == y_batch).sum().item()
            total += y_batch.size(0)
        scheduler.step()

        val_loss, val_correct, val_total = 0, 0, 0
        model.eval()
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                out = model(X_batch)
                val_loss += criterion(out, y_batch).item()
                val_correct += (out.argmax(1) == y_batch).sum().item()
                val_total += y_batch.size(0)

        history["train_loss"].append(round(total_loss / len(train_loader), 4))
        history["train_acc"].append(round(correct / total, 4))
        history["val_loss"].append(round(val_loss / len(test_loader), 4))
        history["val_acc"].append(round(val_correct / val_total, 4))

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {history['train_loss'][-1]:.4f} Acc: {history['train_acc'][-1]:.4f} | "
              f"Val Loss: {history['val_loss'][-1]:.4f} Acc: {history['val_acc'][-1]:.4f}")

    os.makedirs("model", exist_ok=True)
    torch.save({"model_state": model.state_dict(), "input_dim": input_dim,
                "hidden_dim": hidden_dim, "dropout_rate": dropout_rate}, MODEL_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump({
            "history": history,
            "hyperparams": {"epochs": epochs, "lr": lr, "hidden_dim": hidden_dim,
                            "dropout_rate": dropout_rate, "batch_size": batch_size},
            "final_val_acc": history["val_acc"][-1],
            "input_dim": input_dim
        }, f)

    print(f"\nModel saved to {MODEL_PATH}")
    return model, history


if __name__ == "__main__":
    train()
