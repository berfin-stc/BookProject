import torch
import torch.nn as nn


GENRES = ["Fiction", "Science Fiction", "Mystery", "Biography", "Science", "History"]
NUM_CLASSES = len(GENRES)


class BookMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.3):
        super(BookMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, NUM_CLASSES)
        )

    def forward(self, x):
        return self.network(x)

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1)
        return pred, probs
