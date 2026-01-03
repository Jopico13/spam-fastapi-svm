import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import pickle
import os

print("📌 Mulai training model...")

# BACA DATA
data = pd.read_csv("spam.csv")

# SESUAIKAN KOLOM DENGAN DATASET
data = data[["Category", "Message"]]
data.columns = ["label", "text"]

# KONVERSI LABEL
data["label"] = data["label"].map({"ham": 0, "spam": 1})

X = data["text"]
y = data["label"]

# SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# PIPELINE SVM
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("svm", SVC(kernel="linear", probability=True))
])

# TRAIN MODEL
pipeline.fit(X_train, y_train)

# EVALUASI
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# SIMPAN MODEL
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")

with open(model_path, "wb") as f:
    pickle.dump(pipeline, f)

print("✅ model.pkl BERHASIL dibuat")
print("📦 Lokasi:", model_path)
print("📦 Ukuran:", os.path.getsize(model_path), "bytes")
