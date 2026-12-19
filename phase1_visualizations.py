import os
import sys

import joblib
import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


RANDOM_STATE = 42
PLOTS_DIR = os.path.join("models", "phase1_plots")


nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


def lemmatize_inference_text(texts):
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    cleaned = []
    for text in texts:
        tokens = word_tokenize(str(text).lower())
        tokens = [token for token in tokens if token.isalpha() and token not in stop_words]
        cleaned.append(" ".join(lemmatizer.lemmatize(token) for token in tokens))
    return cleaned


sys.modules["__main__"].lemmatize_inference_text = lemmatize_inference_text


def ensure_plot_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["font.size"] = 9


def save_phase1_summary():
    summary = pd.read_csv(os.path.join("models", "phase1_validation_summary.csv")).iloc[0]
    labels = [
        "Stratified\nAccuracy",
        "Stratified\nMacro F1",
        "Temporal\nMacro F1",
        "5-fold CV\nMacro F1",
    ]
    values = [
        summary["stratified_test_accuracy"] * 100,
        summary["stratified_test_macro_f1"] * 100,
        summary["temporal_test_macro_f1"] * 100,
        summary["cv_macro_f1_mean"] * 100,
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=["#4C78A8", "#F58518", "#54A24B", "#B279A2"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Phase 1 validation scores")
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "01_validation_scores.png"), bbox_inches="tight")
    plt.close(fig)


def save_class_metrics():
    metrics = pd.read_csv(os.path.join("models", "phase1_class_metrics.csv"))
    metrics["f1"] = metrics["f1"] * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 9))
    for ax, subset, title in [
        (
            axes[0],
            metrics.sort_values("f1", ascending=True).head(12),
            "Lowest 12 classes by F1",
        ),
        (
            axes[1],
            metrics.sort_values("f1", ascending=False).head(12),
            "Highest 12 classes by F1",
        ),
    ]:
        ax.barh(subset["class"], subset["f1"], color="#4C78A8")
        ax.set_xlim(0, 100)
        ax.set_xlabel("F1 (%)")
        ax.set_title(title)
        for i, value in enumerate(subset["f1"]):
            ax.text(value + 1, i, f"{value:.1f}", va="center", fontsize=8)
    fig.suptitle("Per-class F1 in the Phase 1 test set", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "02_class_f1.png"), bbox_inches="tight")
    plt.close(fig)


def save_error_sample_summary():
    errors = pd.read_csv(os.path.join("models", "phase1_error_analysis.csv"))
    counts = errors.groupby("true_label").size().sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].barh(counts.index, counts.values, color="#F58518")
    axes[0].set_xlabel("Number of reviewed errors")
    axes[0].set_title("Low-F1 error sample size")

    rates = (
        errors.groupby("true_label")["predicted_is_other_event"]
        .mean()
        .reindex(counts.index)
        * 100
    )
    axes[1].barh(rates.index, rates.values, color="#54A24B")
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Predicted class also in case events (%)")
    axes[1].set_title("Error sample: valid alternative event")
    fig.suptitle(
        "Manual-ready summary of 90 Phase 1 error examples "
        f"(27 predictions also occurred in their case event sequences)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(PLOTS_DIR, "03_error_sample.png"),
        bbox_inches="tight",
    )
    plt.close(fig)


def save_model_comparison():
    matrix = pd.read_csv(os.path.join("models", "evaluation_matrix_results.csv"))
    top = matrix.sort_values("Macro_F1", ascending=False).head(10).copy()
    top["configuration"] = (
        top["Model_Name"] + " + " + top["Representation"]
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    y = range(len(top))
    ax.scatter(top["Macro_F1"] * 100, y, s=80, color="#4C78A8", label="Macro F1")
    ax.scatter(top["Accuracy"] * 100, y, s=80, color="#F58518", marker="D", label="Accuracy")
    ax.set_yticks(list(y), top["configuration"])
    ax.invert_yaxis()
    ax.set_xlim(30, 80)
    ax.set_xlabel("Score (%)")
    ax.set_title("Top 10 classical model configurations")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(
        os.path.join(PLOTS_DIR, "04_model_comparison.png"),
        bbox_inches="tight",
    )
    plt.close(fig)


def save_confusion_pairs():
    data_path = "clean_cases.json" if os.path.exists("clean_cases.json") else os.path.join("data", "clean_cases.json")
    df = pd.read_json(data_path)
    if "Unknown/Other" in set(df["label"].unique()):
        df = df[df["label"] != "Unknown/Other"].reset_index(drop=True)
    X_train, X_test, y_train, y_test = train_test_split(
        df[["analysisNarrative", "text_lemmatized"]],
        df["label"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    pipeline_path = os.path.join("models", "best_end_to_end_pipeline.joblib")
    if os.path.exists(pipeline_path):
        pipeline = joblib.load(pipeline_path)
        predictions = pipeline.predict(X_test["analysisNarrative"])
    else:
        vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_df=0.85, sublinear_tf=True, max_features=10000
        )
        X_tr_vec = vec.fit_transform(X_train["text_lemmatized"].fillna("").astype(str))
        X_te_vec = vec.transform(X_test["text_lemmatized"].fillna("").astype(str))
        clf = LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000)
        clf.fit(X_tr_vec, y_train)
        predictions = clf.predict(X_te_vec)
    labels = sorted(df["label"].unique())
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    pairs = []
    for true_index, true_label in enumerate(labels):
        for predicted_index, predicted_label in enumerate(labels):
            if true_index != predicted_index and matrix[true_index, predicted_index] > 0:
                pairs.append((
                    matrix[true_index, predicted_index],
                    true_label,
                    predicted_label,
                ))
    top_pairs = sorted(pairs, reverse=True)[:15]
    counts = [item[0] for item in top_pairs]
    names = [f"{item[1]} -> {item[2]}" for item in top_pairs]

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(names[::-1], counts[::-1], color="#E45756")
    ax.set_xlabel("Number of test cases")
    ax.set_title("Top 15 off-diagonal confusion pairs")
    fig.tight_layout()
    fig.savefig(
        os.path.join(PLOTS_DIR, "05_top_confusion_pairs.png"),
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    ensure_plot_style()
    save_phase1_summary()
    save_class_metrics()
    save_error_sample_summary()
    save_model_comparison()
    save_confusion_pairs()
    print(f"Saved 5 visualizations to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
