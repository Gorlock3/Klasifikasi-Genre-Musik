# Panduan Pengerjaan: Klasifikasi Genre Musik (GTZAN Dataset Lokal)

Panduan ini berisi langkah-langkah detail pengerjaan proyek pengenalan pola menggunakan file CSV lokal hasil unduhan dari **GTZAN Dataset** (`features_30_sec.csv` atau `features_3_sec.csv`).

---

## Langkah 1: Ekstrak Dataset dan Rapikan Folder Kerja

Ekstrak file `archive.zip` yang sudah diunduh dari Kaggle. Di dalamnya terdapat folder `Data/` yang berisi `features_30_sec.csv` dan `features_3_sec.csv`.

* **Jupyter / VS Code / Antigravity (Lokal):** Taruh kedua file CSV tersebut di dalam folder proyek, misalnya di `./dataset/features_30_sec.csv`.
* **Google Colab:** *Upload* file `features_30_sec.csv` ke panel kiri, atau simpan di Google Drive lalu *mount* dengan:
  ```python
  from google.colab import drive
  drive.mount('/content/drive')
  ```

---

## Langkah 2: Import Library dan Muat File CSV Lokal

Sesuaikan variabel `CSV_PATH` dengan lokasi file di komputer atau lingkungan kerjamu. Ubah `USE_3_SEC = True` **hanya** jika kamu memuat `features_3_sec.csv`.

```python
import os, joblib, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split, GroupShuffleSplit,
    StratifiedKFold, GroupKFold, GridSearchCV
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)

warnings.filterwarnings("ignore")

# Ganti path sesuai lokasi file hasil download
CSV_PATH = "dataset/features_30_sec.csv"
USE_3_SEC = False  # Ubah ke True jika memakai features_3_sec.csv

df = pd.read_csv(CSV_PATH)
print("Ukuran data:", df.shape)
df.head()
```

---

## Langkah 3: Cek Kebersihan Data dan Korelasi (EDA)

Pastikan tidak ada nilai kosong (*missing values*), baris duplikat, atau ketimpangan kelas sebelum masuk ke tahap *modeling*.

```python
print("Missing values:", df.isnull().sum().sum())
print("Duplikat      :", df.duplicated().sum())
print("\nDistribusi Genre:\n", df["label"].value_counts())

# Heatmap korelasi 15 fitur mean pertama
mean_cols = [c for c in df.columns if c.endswith("_mean")][:15]
plt.figure(figsize=(10, 8))
sns.heatmap(df[mean_cols].corr(), cmap="coolwarm", center=0)
plt.title("Korelasi Fitur Audio (Mean)")
plt.tight_layout()
plt.show()
```

---

## Langkah 4: Pisahkan Fitur, Buang Kolom Sampah, dan Encode Label

Ambil ID lagu dari kolom `filename` (penting untuk mencegah *data leakage* pada dataset 3 detik), buang kolom `filename` & `length`, lalu ubah teks genre menjadi angka `0–9`.

```python
groups = df["filename"].apply(lambda x: ".".join(x.split(".")[:2]))

X = df.drop(columns=["filename", "length", "label"])
feature_names = X.columns.tolist()

le = LabelEncoder()
y = le.fit_transform(df["label"])

print("Jumlah fitur:", X.shape[1])
print("Daftar kelas:", list(le.classes_))
```

---

## Langkah 5: Bagi Data Latih dan Data Uji (80:20)

* **Mode 30 detik (`features_30_sec.csv`):** Menggunakan `train_test_split(..., stratify=y)`.
* **Mode 3 detik (`features_3_sec.csv`):** Wajib menggunakan `GroupShuffleSplit` berdasarkan ID lagu agar potongan dari lagu yang sama tidak masuk ke *train* dan *test* sekaligus (*anti data leakage*).

```python
if USE_3_SEC:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups.iloc[train_idx]
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    groups_train = None

print(f"Train: {X_train.shape} | Test: {X_test.shape}")
```

---

## Langkah 6: Normalisasi Skala Fitur (*Feature Scaling*)

Jalankan `fit_transform()` **hanya pada `X_train`**, lalu terapkan `transform()` pada `X_test`. Langkah ini wajib untuk algoritma berbasis jarak seperti **KNN** dan **SVM**.

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## Langkah 7: Latih, Tuning, dan Bandingkan 3 Model

Bandingkan performa **KNN**, **SVM (RBF)**, dan **Random Forest** menggunakan `GridSearchCV` dengan skema *Cross-Validation* yang sesuai.

```python
cv = GroupKFold(n_splits=5) if USE_3_SEC else StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fit_params = {"groups": groups_train} if USE_3_SEC else {}

configs = {
    "KNN": (
        KNeighborsClassifier(),
        {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"], "metric": ["euclidean", "manhattan"]}
    ),
    "SVM": (
        SVC(kernel="rbf", random_state=42),
        {"C": [1, 5, 10, 20], "gamma": ["scale", 0.01, 0.05]}
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {"n_estimators": [100, 200], "max_depth": [None, 15, 25]}
    )
}

results, best_models = [], {}

for name, (model, params) in configs.items():
    grid = GridSearchCV(model, params, cv=cv, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train_scaled, y_train, **fit_params)

    best_models[name] = grid.best_estimator_
    y_pred = grid.best_estimator_.predict(X_test_scaled)

    results.append({
        "Model": name,
        "CV Accuracy": round(grid.best_score_, 4),
        "Test Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Macro F1": round(f1_score(y_test, y_pred, average="macro"), 4),
        "Best Params": grid.best_params_
    })

results_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
print(results_df.to_string(index=False))
```

---

## Langkah 8: Evaluasi Model Terbaik, Analisis Error, dan Simpan Artefak

Tampilkan laporan klasifikasi, *Confusion Matrix* untuk melihat genre yang sering tertukar, *Top 15 Feature Importance*, lalu simpan artefak model ke file `.pkl`.

```python
best_name = results_df.loc[0, "Model"]
best_model = best_models[best_name]
y_pred_best = best_model.predict(X_test_scaled)

print(f"=== Laporan Klasifikasi: {best_name} ===")
print(classification_report(y_test, y_pred_best, target_names=le.classes_))

# Plot Confusion Matrix
plt.figure(figsize=(9, 7))
sns.heatmap(
    confusion_matrix(y_test, y_pred_best),
    annot=True, fmt="d", cmap="Blues",
    xticklabels=le.classes_, yticklabels=le.classes_
)
plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.tight_layout()
plt.show()

# Plot Top 15 Feature Importance (dari Random Forest)
top15 = pd.Series(best_models["Random Forest"].feature_importances_, index=feature_names).nlargest(15)
plt.figure(figsize=(9, 5))
sns.barplot(x=top15.values, y=top15.index, palette="mako")
plt.title("Top 15 Fitur Audio Paling Berpengaruh")
plt.tight_layout()
plt.show()

# Simpan model, scaler, dan encoder
os.makedirs("saved_model", exist_ok=True)
joblib.dump(best_model, "saved_model/best_model.pkl")
joblib.dump(scaler, "saved_model/scaler.pkl")
joblib.dump(le, "saved_model/label_encoder.pkl")
print("Artefak model berhasil disimpan ke folder 'saved_model/'.")
```