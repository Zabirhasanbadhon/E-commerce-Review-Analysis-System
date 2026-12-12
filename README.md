<div align="center">

# 🌿 E-commerce Review Analysis & Sentiment Intelligence


*Turn customer reviews into clear, data-backed insight, fully offline.*

![Python](https://img.shields.io/badge/Python-3.10%2B-16A36A?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-087A50?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Database-16A36A?style=for-the-badge&logo=sqlite&logoColor=white)
![Offline](https://img.shields.io/badge/Works-Offline-F59E0B?style=for-the-badge)

[✨ Features](#-features) · [🚀 Quick Start](#-quick-start) · [📦 Dataset](#-dataset-setup) · [🧠 Training](#-train-your-model) · [🛠 Troubleshooting](#-troubleshooting)

</div>

---

## ✨ Features

| | Page | What it does |
|---|---|---|
| 📊 | **Dashboard** | Review counts, sentiment split, average rating, active model, top products, most reported complaints. Live from the database. |
| 📝 | **Review Analysis** | Sentiment, class probabilities, keywords, aspects and a summary for a single review. |
| 📁 | **Batch Analysis** | CSV/Excel upload with column mapping, background processing, skipped-row report. |
| 🧠 | **ML Center** | Train and compare 5 algorithms, auto-save the best model. |
| 🕘 | **Review History** | Search, filter, delete, export to CSV or Excel. |
| ⚙️ | **Settings** | Database info, backup, restore, clear data. |

> 🚧 **Not in this build yet:** charts, word clouds, topic clustering, product comparison, PDF reports, lemmatization.

---

## 🚀 Quick Start

**1️⃣ Install** (use the same Python you run the app with)

```bash
python -m pip install -r requirements.txt
```

**2️⃣ Launch**

```bash
python main.py
```

> 💡 On Windows, if `python` isn't recognised, use `py` instead.

First launch creates `reviews.db` and a `models/` folder automatically.

---

## 📦 Dataset Setup

| File | Use it? |
|---|---|
| `Reviews.csv` | ✅ Yes, this is the one |
| `database.sqlite` | ❌ Ignore |
| `hashes.txt` | ❌ Ignore |

### 🗺 Column mapping for `Reviews.csv`

| Field | 🧠 ML Center | 📁 Batch Analysis |
|---|---|---|
| `review_text` | `Text` | `Text` |
| `sentiment` | `(none)` | n/a |
| `rating` | `Score` | `Score` |
| `product_name` | n/a | `ProductId` |
| `product_category`, `review_date` | n/a | `(none)` |

### 🏷 Labels

No sentiment column? Labels are derived from the rating:

| Rating | Label |
|---|---|
| ⭐ 4–5 | 🟢 POSITIVE |
| ⭐ 3 | 🟡 NEUTRAL |
| ⭐ 1–2 | 🔴 NEGATIVE |

> ⚠️ These are **weak proxy labels**, not human-verified sentiment.

### 📏 File size

`Reviews.csv` has ~568,000 rows. Use the **Max rows to load** box: default **30,000** in ML Center and **2,000** in Batch Analysis. Start small, then scale up.

---

## 🧠 Train Your Model

1. Open **ML Center** → **Upload Training Dataset**
2. Pick the file and wait for loading
3. Map the columns → **Train & Compare Models**
4. The best model (by **macro-F1**) is saved to `models/sentiment_pipeline.joblib` and used instantly

| Algorithm | Included |
|---|---|
| Logistic Regression | ✅ |
| Multinomial Naive Bayes | ✅ |
| Complement Naive Bayes | ✅ |
| Random Forest | ✅ |
| Linear SVM (calibrated) | ✅ |

**Method:** stratified 80/20 split · single scikit-learn Pipeline · TF-IDF (1–2 grams) fitted on training data only (no leakage) · HTML/URL/special-character cleaning · stopwords with negations kept.

> 🔎 No trained model? The app falls back to **VADER** (lexicon-based) and says so on screen. Its values are score proportions, not calibrated probabilities.

---

## 🔬 How Aspects & Summaries Work

- 🏷 **Aspects:** quality, price, battery, performance, camera, design, packaging, delivery, customer service, durability, comfort, usability. Found with a keyword lexicon, then scored per clause with VADER. This is **rule-based, not a trained ABSA model**. Extend the `ASPECTS` dictionary in `core.py` to add more.
- 📄 **Summaries:** automated extractive summaries (top-scoring sentences).

---

## 💾 Data & Backups

- All analyses live in `reviews.db` (SQLite) and survive restarts.
- **Settings** → Backup / Restore / Clear.
- Don't use Kaggle's `database.sqlite` with Restore. It's a different format.
- Only review text, rating, date and product are stored. No customer identities.

---

## 🗂 Project Structure

```
E-commerce Review Analysis System/
├── 🖥  main.py            GUI: sidebar and pages
├── 🧩 core.py            database, ML, aspects, summaries, file reading
├── 📋 requirements.txt
├── 📘 README.md
├── 🗄  reviews.db         created on first run
└── 🤖 models/            created on first run
```

---

## 🛠 Troubleshooting

| 😕 Problem | ✅ Fix |
|---|---|
| `ModuleNotFoundError` | Run `python -m pip install -r requirements.txt` with the same Python you launch with |
| Window freezes on upload | Use the latest `main.py` + `core.py` and lower **Max rows to load** |
| "Need at least 2 classes" | Labels have one class or too few examples. Load more rows or check the mapping |
| Predictions say *VADER* | No trained model yet. Train one in ML Center |
| Batch is slow | Reviews are saved one by one. Use fewer rows or chunks |

---

## 👨‍💻 Developer

<p align="center">
  <b>Zabir Hasan</b>
  <br />
  Python Developer | Machine Learning Enthusiast
  <br />
  🌐 <a href="https://www.zabirhasan.com">www.zabirhasan.com</a>
</p>

