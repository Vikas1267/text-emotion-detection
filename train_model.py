"""Compare a Naive Bayes baseline with the final GoEmotions multilabel model."""
import csv
import json
from pathlib import Path

import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from preprocessing import clean_text
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             hamming_loss, multilabel_confusion_matrix)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)
THRESHOLD = 0.5
DATASET_ID = "google-research-datasets/go_emotions"


def score_model(y_true, scores, labels):
    predicted = (scores >= THRESHOLD).astype(int)
    return predicted, {
        "micro_f1": float(f1_score(y_true, predicted, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predicted, average="weighted", zero_division=0)),
        "subset_accuracy": float(accuracy_score(y_true, predicted)),
        "hamming_loss": float(hamming_loss(y_true, predicted)),
        "classification_report": classification_report(
            y_true, predicted, target_names=labels, output_dict=True, zero_division=0
        ),
    }


def main():
    print("Loading GoEmotions simplified dataset...")
    dataset = load_dataset(DATASET_ID, "simplified")
    label_names = dataset["train"].features["labels"].feature.names
    binarizer = MultiLabelBinarizer(classes=list(range(len(label_names))))
    train_rows, test_rows = dataset["train"], dataset["test"]
    train_text = [clean_text(text) for text in train_rows["text"]]
    test_text = [clean_text(text) for text in test_rows["text"]]
    y_train = binarizer.fit_transform(train_rows["labels"])
    y_test = binarizer.transform(test_rows["labels"])

    print(f"Training on {len(train_text):,} comments; evaluating on {len(test_text):,}.")
    # clean_text normalizes inputs before feature extraction. Fit the TF-IDF
    # vocabulary on training data only and reuse it unchanged for test data.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                 max_features=80000, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train_text)
    x_test = vectorizer.transform(test_text)

    print("Fitting baseline: One-vs-Rest Multinomial Naive Bayes...")
    baseline = OneVsRestClassifier(MultinomialNB(), n_jobs=1)
    baseline.fit(x_train, y_train)
    baseline_scores = baseline.predict_proba(x_test)
    _, baseline_metrics = score_model(y_test, baseline_scores, label_names)

    print("Fitting final model: class-weighted One-vs-Rest Logistic Regression...")
    classifier = OneVsRestClassifier(LogisticRegression(
        max_iter=1000, class_weight="balanced", solver="liblinear", random_state=42
    ), n_jobs=1)
    classifier.fit(x_train, y_train)
    final_scores = classifier.predict_proba(x_test)
    predictions, final_metrics = score_model(y_test, final_scores, label_names)
    confusion = multilabel_confusion_matrix(y_test, predictions)

    metrics = {
        "dataset": f"GoEmotions simplified ({DATASET_ID})",
        "dataset_source": "https://github.com/google-research/google-research/tree/master/goemotions",
        "source_columns": {"text": "English Reddit comment", "labels": "list of integer emotion IDs", "id": "comment identifier"},
        "train_examples": len(train_text),
        "validation_examples": len(dataset["validation"]),
        "test_examples": len(test_text),
        "num_labels": len(label_names), "labels": label_names,
        "threshold": THRESHOLD,
        "cleaning": "Lowercase; remove URLs, punctuation and repeated whitespace; retain stop words; no stemming or lemmatization; TF-IDF fits vocabulary on train only.",
        "features": "TF-IDF word unigrams and bigrams; min_df=2; max_features=80000; sublinear_tf=True",
        "baseline": {"model": "One-vs-Rest Multinomial Naive Bayes", "threshold": THRESHOLD, **baseline_metrics},
        "final_model": {"model": "Class-weighted One-vs-Rest Logistic Regression", "threshold": THRESHOLD, **final_metrics},
    }
    joblib.dump({"vectorizer": vectorizer, "classifier": classifier,
                 "labels": label_names, "threshold": THRESHOLD},
                ARTIFACT_DIR / "emotion_model.joblib", compress=3)
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ARTIFACT_DIR / "classification_report.txt").write_text(
        classification_report(y_test, predictions, target_names=label_names, zero_division=0),
        encoding="utf-8")
    with (ARTIFACT_DIR / "per_label_confusion.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "true_positive", "false_positive", "false_negative", "true_negative"])
        for label, matrix in zip(label_names, confusion):
            tn, fp, fn, tp = matrix.ravel()
            writer.writerow([label, int(tp), int(fp), int(fn), int(tn)])

    for name, result in (("Baseline", baseline_metrics), ("Final", final_metrics)):
        print(f"{name}: micro-F1={result['micro_f1']:.3f}, macro-F1={result['macro_f1']:.3f}, "
              f"subset accuracy={result['subset_accuracy']:.3f}, Hamming loss={result['hamming_loss']:.3f}")
    print(f"Saved model, metrics, report and per-label confusion counts under: {ARTIFACT_DIR}")

if __name__ == "__main__":
    main()





