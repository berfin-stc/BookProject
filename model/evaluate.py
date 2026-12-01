import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import json
import io
import base64

from model.book_model import BookMLP, GENRES
from model.dataloader import prepare_data

MODEL_PATH = "model/book_mlp.pt"
METRICS_PATH = "model/metrics.json"


def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    model = BookMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        dropout_rate=checkpoint["dropout_rate"]
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def get_predictions(model, test_loader):
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds = model(X_batch).argmax(1)
            all_preds.extend(preds.numpy())
            all_labels.extend(y_batch.numpy())
    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=GENRES, yticklabels=GENRES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def plot_training_history(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], "b-o", markersize=3, label="Train")
    ax1.plot(epochs, history["val_loss"], "r-o", markersize=3, label="Validation")
    ax1.set_title("Loss Over Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-o", markersize=3, label="Train")
    ax2.plot(epochs, history["val_acc"], "r-o", markersize=3, label="Validation")
    ax2.set_title("Accuracy Over Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def plot_genre_distribution():
    import pandas as pd
    df = pd.read_csv("data/books.csv")
    counts = df["genre"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values, color=["#4e73df", "#1cc88a", "#36b9cc",
                                                        "#f6c23e", "#e74a3b", "#858796"])
    ax.set_title("Books per Genre in Dataset")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Count")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(val), ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def get_classification_report(y_true, y_pred):
    report = classification_report(y_true, y_pred, target_names=GENRES, output_dict=True)
    return report


def run_full_evaluation():
    _, test_loader, _, _ = prepare_data()
    model = load_model()
    y_true, y_pred = get_predictions(model, test_loader)

    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    return {
        "confusion_matrix_img": plot_confusion_matrix(y_true, y_pred),
        "history_img": plot_training_history(metrics["history"]),
        "report": get_classification_report(y_true, y_pred),
        "hyperparams": metrics["hyperparams"],
        "final_val_acc": metrics["final_val_acc"],
        "history": metrics["history"],
    }
