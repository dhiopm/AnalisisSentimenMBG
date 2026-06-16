# DSS Analisis Sentimen MBG

Sistem Pendukung Keputusan untuk analisis sentimen komentar publik terhadap Program Makan Bergizi Gratis (MBG), menggunakan IndoBERT + KeyBERT + SentenceTransformer.

---

## Struktur Project

```
sentimen_dss/
├── app.py                  ← Aplikasi Streamlit (jalankan ini)
├── train.py                ← Script training (jalankan di Colab/GPU)
├── requirements.txt
├── model/
│   ├── __init__.py
│   ├── inference.py        ← Pipeline analisis (sentiment, keyword, isu, rekomendasi)
│   └── saved_model/        ← Hasil fine-tune IndoBERT (dibuat setelah training)
│       ├── config.json
│       ├── tokenizer_config.json
│       └── pytorch_model.bin / model.safetensors
└── data/
    └── Hasil Processing.csv  ← Dataset kamu
```

---

## Cara Pakai

### 1. Install Dependensi

```bash
pip install -r requirements.txt
```

### 2. (Opsional) Training ulang model

Jika kamu ingin melatih ulang dari awal, letakkan `Hasil Processing.csv` di folder `data/`, lalu jalankan:

```bash
python Training.py
```

Model akan tersimpan di `model/saved_model/`.

> **Tip:** Training sebaiknya dilakukan di Google Colab dengan GPU. Setelah selesai, download folder `saved_model/` dan taruh di sini.

### 3. Jalankan Aplikasi

```bash
streamlit run app.py
```

Buka browser ke `http://localhost:8501`.

---

## Catatan

- Jika folder `model/saved_model/` tidak ditemukan, aplikasi akan otomatis memuat base model `indobert-base-p2` dari HuggingFace (tanpa fine-tuning).
- Model di-cache setelah pertama kali dimuat, jadi reload halaman tidak akan memuat ulang model.
- Confidence score menunjukkan probabilitas model untuk setiap kelas sentimen.
- Skor similarity pada deteksi isu menggunakan cosine similarity (0–1).

---

## Stack

| Komponen | Library |
|---|---|
| Klasifikasi Sentimen | `transformers` (IndoBERT) |
| Ekstraksi Keyword | `keybert` |
| Deteksi Isu | `sentence-transformers` |
| UI | `streamlit` |
