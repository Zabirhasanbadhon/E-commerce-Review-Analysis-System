import re, sqlite3, shutil, time, os, joblib
from collections import Counter
from datetime import datetime
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "reviews.db"); MODEL = os.path.join(BASE, "models", "sentiment_pipeline.joblib")
os.makedirs(os.path.dirname(MODEL), exist_ok=True)
LABELS = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
_vader = SentimentIntensityAnalyzer()

def clean(t):
    t = re.sub(r"<[^>]+>", " ", str(t).lower()); t = re.sub(r"http\S+", " ", t)
    return re.sub(r"[^a-z0-9' ]+", " ", t).strip()

def conn():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
    c.executescript("""
    CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY, name TEXT, category TEXT, UNIQUE(name,category));
    CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, product_id INTEGER REFERENCES products(id),
      text TEXT, rating REAL, review_date TEXT, sentiment TEXT, probability REAL, pos REAL, neg REAL, neu REAL,
      method TEXT, analyzed_at TEXT);
    CREATE TABLE IF NOT EXISTS aspect_results(id INTEGER PRIMARY KEY, review_id INTEGER REFERENCES reviews(id) ON DELETE CASCADE,
      aspect TEXT, sentiment TEXT);
    CREATE TABLE IF NOT EXISTS model_information(id INTEGER PRIMARY KEY, name TEXT, trained_at TEXT, macro_f1 REAL, accuracy REAL, label_source TEXT);
    PRAGMA foreign_keys=ON;""")
    return c

def save_review(product, category, text, rating, date, res, aspects):
    with conn() as c:
        c.execute("INSERT OR IGNORE INTO products(name,category) VALUES(?,?)", (product or "Unknown", category or ""))
        pid = c.execute("SELECT id FROM products WHERE name=? AND category=?", (product or "Unknown", category or "")).fetchone()[0]
        cur = c.execute("INSERT INTO reviews(product_id,text,rating,review_date,sentiment,probability,pos,neg,neu,method,analyzed_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (pid, text, rating, date, res["label"], res["probability"], res["probs"]["POSITIVE"], res["probs"]["NEGATIVE"],
             res["probs"]["NEUTRAL"], res["method"], datetime.now().isoformat(timespec="seconds")))
        c.executemany("INSERT INTO aspect_results(review_id,aspect,sentiment) VALUES(?,?,?)", [(cur.lastrowid, a, s) for a, s in aspects])
        return cur.lastrowid

def stats():
    with conn() as c:
        r = c.execute("SELECT COUNT(*) n, SUM(sentiment='POSITIVE') p, SUM(sentiment='NEGATIVE') ng, SUM(sentiment='NEUTRAL') nu, AVG(rating) ar FROM reviews").fetchone()
        prods = c.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        m = c.execute("SELECT * FROM model_information ORDER BY id DESC LIMIT 1").fetchone()
        top = c.execute("SELECT p.name, COUNT(*) n, AVG(r.pos) s FROM reviews r JOIN products p ON p.id=r.product_id GROUP BY p.id ORDER BY s DESC LIMIT 5").fetchall()
        asp = c.execute("SELECT aspect, COUNT(*) n FROM aspect_results WHERE sentiment='NEGATIVE' GROUP BY aspect ORDER BY n DESC LIMIT 5").fetchall()
    return dict(n=r["n"] or 0, pos=r["p"] or 0, neg=r["ng"] or 0, neu=r["nu"] or 0, avg=r["ar"], products=prods, model=m, top=top, complaints=asp)

# ---------- ML ----------
def make_models():
    return {"Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Multinomial NB": MultinomialNB(), "Complement NB": ComplementNB(),
            "Random Forest": RandomForestClassifier(n_estimators=150, n_jobs=-1, class_weight="balanced"),
            "Linear SVM (calibrated)": CalibratedClassifierCV(LinearSVC(class_weight="balanced"))}

def derive_labels(rating):
    return rating.map(lambda r: "POSITIVE" if r >= 4 else "NEUTRAL" if r == 3 else "NEGATIVE")

def train(df, text_col, label_col, label_source, progress=lambda s: None):
    df = df[[text_col, label_col]].dropna(); df[label_col] = df[label_col].astype(str).str.upper().str.strip()
    df = df[df[label_col].isin(LABELS)]
    if df[label_col].nunique() < 2 or df[label_col].value_counts().min() < 2:
        raise ValueError("Need at least 2 classes with 2+ examples each (labels: POSITIVE/NEGATIVE/NEUTRAL).")
    Xtr, Xte, ytr, yte = train_test_split(df[text_col].astype(str), df[label_col], test_size=0.2, stratify=df[label_col], random_state=42)
    results, best = [], None
    for name, clf in make_models().items():
        progress(f"Training {name}..."); t0 = time.time()
        pipe = Pipeline([("tfidf", TfidfVectorizer(preprocessor=clean, stop_words=list(ENGLISH_STOP_WORDS - {"not", "no", "nor"}), ngram_range=(1, 2), min_df=2, max_features=50000)), ("clf", clf)])
        pipe.fit(Xtr, ytr); pred = pipe.predict(Xte)
        p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
        res = dict(name=name, accuracy=accuracy_score(yte, pred), precision=p, recall=r, f1=f, secs=time.time() - t0,
                   cm=confusion_matrix(yte, pred, labels=sorted(set(yte))).tolist())
        results.append(res)
        if best is None or f > best[0]["f1"]: best = (res, pipe)
    joblib.dump(best[1], MODEL)
    with conn() as c:
        c.execute("INSERT INTO model_information(name,trained_at,macro_f1,accuracy,label_source) VALUES(?,?,?,?,?)",
                  (best[0]["name"], datetime.now().isoformat(timespec="seconds"), best[0]["f1"], best[0]["accuracy"], label_source))
    return results, best[0]["name"]

_pipe = None
def load_model():
    global _pipe
    _pipe = joblib.load(MODEL) if os.path.exists(MODEL) else None
    return _pipe

def predict(text):
    if _pipe is None: load_model()
    if _pipe is not None:
        pr = _pipe.predict_proba([text])[0]; probs = {k: 0.0 for k in LABELS}
        probs.update(dict(zip(_pipe.classes_, map(float, pr))))
        label = max(probs, key=probs.get)
        return dict(label=label, probability=probs[label], probs=probs, method="Trained ML model")
    s = _vader.polarity_scores(text)
    probs = {"POSITIVE": s["pos"], "NEGATIVE": s["neg"], "NEUTRAL": s["neu"]}
    label = "POSITIVE" if s["compound"] >= .05 else "NEGATIVE" if s["compound"] <= -.05 else "NEUTRAL"
    return dict(label=label, probability=probs[label], probs=probs, method="VADER lexicon (no trained model; proportions, not calibrated probabilities)")

# ---------- NLP ----------
def keywords(texts, n=10):
    w = Counter(t for x in texts for t in clean(x).split() if len(t) > 2 and t not in ENGLISH_STOP_WORDS)
    return [k for k, _ in w.most_common(n)]

ASPECTS = {"Product Quality": ["quality", "build", "material", "defective", "broken"], "Price": ["price", "cheap", "expensive", "value", "cost", "worth"],
 "Battery": ["battery", "charge", "charging"], "Performance": ["performance", "speed", "fast", "slow", "lag"], "Camera": ["camera", "photo", "picture", "lens"],
 "Design": ["design", "look", "looks", "style", "color"], "Packaging": ["packaging", "package", "box", "packed"], "Delivery": ["delivery", "shipping", "arrived", "shipped", "delayed"],
 "Customer Service": ["service", "support", "refund", "seller"], "Durability": ["durable", "durability", "lasted", "broke"], "Comfort": ["comfortable", "comfort", "fit", "soft"],
 "Usability": ["easy", "use", "setup", "intuitive", "interface"]}

def aspects(text):
    """Rule-based ABSA: aspect lexicon + VADER on the clause containing the aspect term. Not a trained ABSA model."""
    out = {}
    for cl in re.split(r"[.;!?]|\bbut\b|\bhowever\b|\balthough\b|,|\band\b", text.lower()):
        for a, terms in ASPECTS.items():
            if any(re.search(rf"\b{t}\b", cl) for t in terms):
                s = _vader.polarity_scores(cl)["compound"]
                out[a] = "POSITIVE" if s >= .05 else "NEGATIVE" if s <= -.05 else "NEUTRAL"
    return list(out.items())

def summarize(texts, k=2):
    sents = [s.strip() for t in texts for s in re.split(r"(?<=[.!?])\s+", str(t)) if len(s.split()) > 3]
    if not sents: return "Not enough text to summarize."
    f = Counter(w for s in sents for w in clean(s).split() if w not in ENGLISH_STOP_WORDS)
    top = sorted(sents, key=lambda s: -sum(f[w] for w in clean(s).split()) / (len(s.split()) ** .5))[:k]
    return "[Automated extractive summary] " + " ".join(top)

def read_table(path, nrows=None):
    if path.lower().endswith((".xlsx", ".xls")): return pd.read_excel(path, nrows=nrows)
    try: return pd.read_csv(path, nrows=nrows)
    except UnicodeDecodeError: return pd.read_csv(path, nrows=nrows, encoding="latin-1")

def backup(dst): shutil.copy(DB, dst)
def restore(src): shutil.copy(src, DB)
