import os
import json
import sqlite3
import csv

import torch
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify

from model.book_model import GENRES

app = Flask(__name__)
app.secret_key = "booklisting-secret"
DATABASE = "library.db"
METRICS_PATH = "model/metrics.json"
MODEL_PATH = "model/book_mlp.pt"


# ── Database ──────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    db = get_db()
    db.execute("""
        CREATE TABLE IF NOT EXISTS books (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            title       TEXT    NOT NULL,
            author      TEXT    NOT NULL,
            genre       TEXT,
            year        INTEGER,
            isbn        TEXT,
            description TEXT,
            date_added  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.commit()

    # Seed from CSV if table is empty
    if db.execute("SELECT COUNT(*) FROM books").fetchone()[0] == 0:
        csv_path = os.path.join("data", "books.csv")
        if os.path.exists(csv_path):
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    db.execute(
                        "INSERT INTO books (title, author, genre, year, isbn, description) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        [row["title"], row["author"], row["genre"],
                         row.get("year"), row.get("isbn"), row.get("description")]
                    )
            db.commit()
    db.close()


# ── Helpers ───────────────────────────────────────────────────────────────────

def model_is_ready():
    return os.path.exists(MODEL_PATH) and os.path.exists("model/vectorizer.pkl")


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    db = get_db()
    search = request.args.get("search", "").strip()
    genre_filter = request.args.get("genre", "").strip()

    query = "SELECT * FROM books WHERE 1=1"
    params = []

    if search:
        query += " AND (title LIKE ? OR author LIKE ?)"
        params += [f"%{search}%", f"%{search}%"]
    if genre_filter:
        query += " AND genre = ?"
        params.append(genre_filter)

    query += " ORDER BY date_added DESC"

    books = db.execute(query, params).fetchall()
    genres = db.execute("SELECT DISTINCT genre FROM books WHERE genre IS NOT NULL ORDER BY genre").fetchall()
    genre_counts = db.execute("SELECT genre, COUNT(*) as cnt FROM books GROUP BY genre").fetchall()
    total_books = db.execute("SELECT COUNT(*) FROM books").fetchone()[0]
    authors = db.execute("SELECT COUNT(DISTINCT author) FROM books").fetchone()[0]
    newest = db.execute("SELECT MAX(year) FROM books WHERE year IS NOT NULL").fetchone()[0]
    db.close()

    return render_template("index.html",
        books=books, genres=genres, genre_counts=genre_counts,
        total_books=total_books, authors=authors, newest_year=newest,
        search=search, genre_filter=genre_filter)


@app.route("/add", methods=["GET", "POST"])
def add_book():
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        author = request.form.get("author", "").strip()
        genre = request.form.get("genre", "").strip()
        year = request.form.get("year") or None
        isbn = request.form.get("isbn", "").strip() or None
        description = request.form.get("description", "").strip() or None

        if not title or not author:
            flash("Title and Author are required.", "warn")
            return redirect(url_for("add_book"))

        db = get_db()
        db.execute(
            "INSERT INTO books (title, author, genre, year, isbn, description) VALUES (?, ?, ?, ?, ?, ?)",
            [title, author, genre or None, year, isbn, description]
        )
        db.commit()
        db.close()
        flash(f'"{title}" added to the library.', "success")
        return redirect(url_for("index"))

    return render_template("add_book.html", model_ready=model_is_ready())


@app.route("/delete/<int:id>", methods=["POST"])
def delete_book(id):
    db = get_db()
    db.execute("DELETE FROM books WHERE id = ?", [id])
    db.commit()
    db.close()
    flash("Book removed.", "info")
    return redirect(url_for("index"))


@app.route("/predict", methods=["POST"])
def predict():
    if not model_is_ready():
        return jsonify({"error": "Model not trained yet"}), 503

    from model.book_model import BookMLP
    from model.dataloader import vectorize_text

    data = request.get_json()
    text = f"{data.get('title', '')} {data.get('description', '')}".strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    model = BookMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        dropout_rate=checkpoint["dropout_rate"]
    )
    model.load_state_dict(checkpoint["model_state"])

    vec = vectorize_text(text)
    pred, probs = model.predict(vec)
    genre = GENRES[pred.item()]
    confidence = probs[0][pred.item()].item()

    return jsonify({"genre": genre, "confidence": round(confidence, 3)})


@app.route("/dataset")
def dataset():
    import pandas as pd
    from model.evaluate import plot_genre_distribution

    df = pd.read_csv("data/books.csv")
    stats = {
        "total": len(df),
        "genres": df["genre"].nunique(),
        "missing": int(df[["title", "genre", "description"]].isnull().sum().sum()),
        "year_range": f"{int(df['year'].min())}–{int(df['year'].max())}",
        "features": 500,
        "train_size": int(len(df) * 0.8),
        "test_size": int(len(df) * 0.2),
    }

    try:
        genre_chart = plot_genre_distribution()
    except Exception:
        genre_chart = None

    return render_template("dataset.html", stats=stats, genre_chart=genre_chart)


@app.route("/model")
def model_info():
    from model.evaluate import plot_training_history
    metrics = load_metrics()
    history_img = None
    if metrics:
        try:
            history_img = plot_training_history(metrics["history"])
        except Exception:
            pass
    return render_template("model_info.html", metrics=metrics, history_img=history_img)


@app.route("/training", methods=["GET", "POST"])
def training():
    training_done = False
    final_acc = None

    if request.method == "POST":
        from model.train import train as run_train
        epochs = int(request.form.get("epochs", 30))
        lr = float(request.form.get("lr", 0.001))
        hidden_dim = int(request.form.get("hidden_dim", 256))
        dropout_rate = float(request.form.get("dropout_rate", 0.3))
        batch_size = int(request.form.get("batch_size", 16))

        _, history = run_train(
            epochs=epochs, lr=lr,
            hidden_dim=hidden_dim, dropout_rate=dropout_rate,
            batch_size=batch_size
        )
        training_done = True
        final_acc = history["val_acc"][-1]
        flash(f"Training complete! Validation accuracy: {final_acc*100:.1f}%", "success")

    return render_template("training.html", training_done=training_done, final_acc=final_acc)


@app.route("/evaluation")
def evaluation():
    if not model_is_ready():
        return render_template("evaluation.html", model_ready=False, genres=GENRES, results=None)

    from model.evaluate import run_full_evaluation
    try:
        results = run_full_evaluation()
    except Exception as e:
        flash(f"Evaluation error: {e}", "warn")
        return render_template("evaluation.html", model_ready=False, genres=GENRES, results=None)

    return render_template("evaluation.html", model_ready=True, genres=GENRES, results=results)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)
