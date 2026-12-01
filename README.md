# BookProject

Kitap başlığı ve açıklamasından kitabın türünü otomatik tahmin eden, çok sınıflı metin sınıflandırma ve model eğitim/değerlendirme arayüzü sunan **Python / Flask / PyTorch** uygulaması[cite: 1].

## Hedef ve Problem Tanımı

* **Görev Türü:** Çok sınıflı (multi-class) metin sınıflandırması — bir girdi için tek bir tür tahmini yapılır[cite: 1].
* **Hedef Sınıflar (6 Sınıf):** `Fiction`, `Science Fiction`, `Mystery`, `Biography`, `Science`, `History`[cite: 1].
* **Öznitelik Seçimi:** Türü belirleyen güçlü metinsel ipuçları sunduğu için `title` ve `description` alanları birleştirilerek kullanılır[cite: 1].

## Veri Hazırlama ve Öznitelik Mühendisliği

* **Veri Seti:** `data/books.csv` (51 kitap kaydı, `title`, `author`, `genre`, `year`, `isbn`, `description` sütunları)[cite: 1].
* **Ön İşleme:** Eksik kritik kayıtların temizlenmesi, `title + description` metin birleştirme, `LabelEncoder` ile etiket kodlama ve `stratify=y` ile `%80` eğitim / `%20` test bölünmesi[cite: 1].
* **TF-IDF & PyTorch DataLoader:** İngilizce stop-word filtreli `TfidfVectorizer(max_features=500)` ile 500 boyutlu vektör üretimi ve `BookDataset` / `DataLoader` (`batch_size=16`) yapısı[cite: 1].
* **Kaydedilen Bileşenler:** Canlı tahmin için `model/vectorizer.pkl`, `model/label_encoder.pkl` ve eğitim metrikleri için `model/metrics.json`[cite: 1].

## Model Mimarisi ve Eğitim Süreci

* **Mimari (`BookMLP`):** `500 -> 256 -> ReLU -> Dropout -> 128 -> ReLU -> Dropout -> 6` boyutlu çok katmanlı algılayıcı[cite: 1].
* **Optimizasyon:** `Adam` optimizer, `CrossEntropyLoss` ve `StepLR` öğrenme hızı zamanlayıcısı[cite: 1].
* **Web Arayüzü Üzerinden Deneyler:** `/dataset`, `/training`, `/model` ve `/evaluation` sayfaları üzerinden tür dağılımı grafikleri, hiper-parametre denemeleri (`epochs`, `lr`, `hidden_dim`, `dropout_rate`, `batch_size`), eğitim geçmişi, karmaşıklık matrisi (Confusion Matrix) ve `classification_report` sunumu[cite: 1].

## Kullanılan Teknolojiler

* **Backend & Web:** Python, Flask[cite: 1]
* **Derin Öğrenme & ML:** PyTorch, scikit-learn, NumPy, pandas[cite: 1]
* **Görselleştirme & Arayüz:** matplotlib, seaborn, HTML/CSS şablonları[cite: 1]

## Kurulum ve Çalıştırma

```bash
git clone [https://github.com/berfin-stc/BookProject.git](https://github.com/SENIN_KULLANICI_ADIN/BookProject.git)
cd BookProject
pip3 install -r requirements.txt
python3 app.py
