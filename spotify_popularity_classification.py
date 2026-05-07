"""
Classifying Spotify Track Popularity Using Machine Learning
ITCS 3156 Final Project
"""

# ─────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix

# ─────────────────────────────────────────────
# 1. Load Data
# ─────────────────────────────────────────────
# Dataset: Spotify Tracks Dataset (Kaggle)
# https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
df = pd.read_csv("dataset.csv")

print("Shape:", df.shape)
print(df.head())
print(df.dtypes)
print(df.isnull().sum())

# ─────────────────────────────────────────────
# 2. Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────

# 2a. Class distribution – popular vs. not popular
df["popular"] = (df["popularity"] >= 50).astype(int)
class_counts = df["popular"].value_counts()
plt.figure(figsize=(6, 4))
class_counts.plot(kind="bar", color=["steelblue", "tomato"])
plt.xticks([0, 1], ["Not Popular (< 50)", "Popular (≥ 50)"], rotation=0)
plt.ylabel("Count")
plt.title("Class Distribution: Track Popularity")
plt.tight_layout()
plt.savefig("fig1_class_distribution.png", dpi=150)
plt.close()
print("Class distribution:\n", class_counts)

# 2b. Feature histograms
audio_features = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for ax, feat in zip(axes.flatten(), audio_features):
    ax.hist(df[feat].dropna(), bins=30, color="steelblue", edgecolor="white")
    ax.set_title(feat)
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
plt.suptitle("Audio Feature Distributions", fontsize=14)
plt.tight_layout()
plt.savefig("fig2_feature_histograms.png", dpi=150)
plt.close()

# 2c. Correlation heatmap
corr = df[audio_features + ["popularity"]].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap (Audio Features + Popularity)")
plt.tight_layout()
plt.savefig("fig3_correlation_heatmap.png", dpi=150)
plt.close()

# 2d. Genre distribution (top 10)
genre_counts = df["track_genre"].value_counts().head(10)
plt.figure(figsize=(8, 4))
genre_counts.plot(kind="bar", color="steelblue")
plt.ylabel("Count")
plt.title("Top 10 Genres in Dataset")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("fig4_genre_distribution.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────
# 3. Preprocessing
# ─────────────────────────────────────────────

# Drop columns that are not useful for prediction
df.drop(columns=["track_id", "artists", "album_name", "track_name", "popularity"], inplace=True)

# Encode 'explicit' boolean → int
df["explicit"] = df["explicit"].astype(int)

# Encode 'track_genre' with LabelEncoder (AI Acknowledgement)
le = LabelEncoder()
df["track_genre"] = le.fit_transform(df["track_genre"])

# Drop rows with missing values
df.dropna(inplace=True)
print("Rows after dropping NaN:", len(df))

# Separate features and target
X = df.drop(columns=["popular"]).values
y = df["popular"].values

# ─────────────────────────────────────────────
# 4. Train / Validation / Test Split
# ─────────────────────────────────────────────
def get_train_valid_test_data(X, y, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    n = len(X)
    train_end = int(0.64 * n)
    valid_end = int(0.80 * n)
    return (X[:train_end], y[:train_end],
            X[train_end:valid_end], y[train_end:valid_end],
            X[valid_end:], y[valid_end:])

X_trn, y_trn, X_vld, y_vld, X_tst, y_tst = get_train_valid_test_data(X, y)
print(f"Train: {X_trn.shape}, Valid: {X_vld.shape}, Test: {X_tst.shape}")

# Standardize using training statistics
scaler = StandardScaler()
X_trn = scaler.fit_transform(X_trn)
X_vld = scaler.transform(X_vld)
X_tst = scaler.transform(X_tst)

# ─────────────────────────────────────────────
# 5. k-Nearest Neighbors (from scratch)
# ─────────────────────────────────────────────
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2, axis=1))

class KNearestNeighbors:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = []
        for x in X:
            dists = euclidean_distance(self.X_train, x)
            nn_idx = np.argsort(dists)[:self.k]
            nn_labels = self.y_train[nn_idx]
            pred = np.bincount(nn_labels).argmax()
            predictions.append(pred)
        return np.array(predictions)

# Tune k on validation set
k_values = [1, 5, 15, 25, 50]
knn_vld_accs = []

for k in k_values:
    knn = KNearestNeighbors(k=k)
    knn.fit(X_trn, y_trn)
    acc = accuracy_score(y_vld, knn.predict(X_vld))
    knn_vld_accs.append(acc)
    print(f"KNN k={k:3d}  Validation Accuracy: {acc:.4f}")

best_k = k_values[np.argmax(knn_vld_accs)]
print(f"\nBest k: {best_k}")

# Evaluate best KNN on test set
knn_best = KNearestNeighbors(k=best_k)
knn_best.fit(X_trn, y_trn)
knn_tst_acc = accuracy_score(y_tst, knn_best.predict(X_tst))
print(f"KNN (k={best_k}) Test Accuracy: {knn_tst_acc:.4f}")

# Plot k vs. accuracy
plt.figure(figsize=(6, 4))
plt.plot(k_values, knn_vld_accs, marker="o", color="steelblue")
plt.xlabel("k")
plt.ylabel("Validation Accuracy")
plt.title("KNN: Validation Accuracy for Different k Values")
plt.tight_layout()
plt.savefig("fig5_knn_k_tuning.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────
# 6. Gaussian Naive Bayes (from scratch)
# ─────────────────────────────────────────────
class GaussianNaiveBayes:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.log_priors = {}
        self.means = {}
        self.stds = {}
        for c in self.classes:
            X_c = X[y == c]
            self.log_priors[c] = np.log(len(X_c) / len(X))
            self.means[c] = X_c.mean(axis=0)
            self.stds[c] = X_c.std(axis=0) + 1e-9  # avoid division by zero

    def _log_likelihood(self, X, c):
        mu, sigma = self.means[c], self.stds[c]
        return -0.5 * np.sum(np.log(2 * np.pi * sigma ** 2) +
                              ((X - mu) / sigma) ** 2, axis=1)

    def predict(self, X):
        log_posteriors = np.array([
            self.log_priors[c] + self._log_likelihood(X, c)
            for c in self.classes
        ]).T
        return self.classes[np.argmax(log_posteriors, axis=1)]

gnb = GaussianNaiveBayes()
gnb.fit(X_trn, y_trn)

gnb_trn_acc = accuracy_score(y_trn, gnb.predict(X_trn))
gnb_vld_acc = accuracy_score(y_vld, gnb.predict(X_vld))
gnb_tst_acc = accuracy_score(y_tst, gnb.predict(X_tst))

print(f"\nNaive Bayes  Train Acc: {gnb_trn_acc:.4f}")
print(f"Naive Bayes  Valid Acc: {gnb_vld_acc:.4f}")
print(f"Naive Bayes  Test  Acc: {gnb_tst_acc:.4f}")

# ─────────────────────────────────────────────
# 7. Comparative Bar Chart
# ─────────────────────────────────────────────
labels = ["Training", "Validation", "Testing"]
knn_accs = [
    accuracy_score(y_trn, knn_best.predict(X_trn)),
    knn_vld_accs[np.argmax(knn_vld_accs)],
    knn_tst_acc
]
gnb_accs = [gnb_trn_acc, gnb_vld_acc, gnb_tst_acc]

x = np.arange(len(labels))
width = 0.35
fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(x - width / 2, knn_accs, width, label=f"KNN (k={best_k})", color="steelblue")
ax.bar(x + width / 2, gnb_accs, width, label="Naive Bayes", color="tomato")
ax.set_ylabel("Accuracy")
ax.set_title("Comparative Model Evaluation")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.0)
ax.legend()
plt.tight_layout()
plt.savefig("fig6_model_comparison.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────
# 8. Confusion Matrices
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, model, preds, title in zip(
    axes,
    [knn_best, gnb],
    [knn_best.predict(X_tst), gnb.predict(X_tst)],
    [f"KNN (k={best_k})", "Naive Bayes"]
):
    cm = confusion_matrix(y_tst, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Not Popular", "Popular"],
                yticklabels=["Not Popular", "Popular"])
    ax.set_title(f"{title} – Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("fig7_confusion_matrices.png", dpi=150)
plt.close()

print("\nAll figures saved. Done.")
