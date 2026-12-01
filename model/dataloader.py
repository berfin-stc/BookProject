import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
import os

from model.book_model import GENRES

VECTORIZER_PATH = "model/vectorizer.pkl"
ENCODER_PATH = "model/label_encoder.pkl"


class BookDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def build_text(row):
    return f"{row['title']} {row['description']}"


def prepare_data(csv_path="data/books.csv", batch_size=16, test_size=0.2):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["title", "genre", "description"])
    df["text"] = df.apply(build_text, axis=1)

    le = LabelEncoder()
    le.fit(GENRES)
    df["label"] = le.transform(df["genre"])

    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    X = vectorizer.fit_transform(df["text"]).toarray()
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    os.makedirs("model", exist_ok=True)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)

    train_loader = DataLoader(BookDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(BookDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, X.shape[1], le


def vectorize_text(text):
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    vec = vectorizer.transform([text]).toarray()
    return torch.tensor(vec, dtype=torch.float32)
