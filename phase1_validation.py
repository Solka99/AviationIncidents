import json
import os
import sys

import ijson
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


RANDOM_STATE = 42
LOW_F1_CLASSES = [
    "Abrupt Maneuver",
    "CFIT",
    "Collision During Takeoff/Land",
    "Undershoot/Overshoot",
    "Windshear/Thunderstorm",
]


def find_clean_cases():
    for path in ("clean_cases.json", os.path.join("data", "clean_cases.json")):
        if os.path.exists(path):
            return path
    return None


def temporal_split(df, test_fraction=0.20):
    dated = df.dropna(subset=["eventDate"]).copy()
    dated["eventDate"] = pd.to_datetime(dated["eventDate"], errors="coerce", utc=True)
    dated = dated.dropna(subset=["eventDate"]).sort_values("eventDate")
    cutoff = int(len(dated) * (1 - test_fraction))
    return dated.iloc[:cutoff].copy(), dated.iloc[cutoff:].copy()


def load_event_sequences(raw_cases_path):
    event_sequences = {}
    if not os.path.exists(raw_cases_path):
        return event_sequences

    with open(raw_cases_path, "rb") as file:
        for case in ijson.items(file, "item"):
            m_key = case.get("mKey")
            events = []
            for aircraft in case.get("aircrafts") or []:
                for event in aircraft.get("events") or []:
                    label = event.get("cicttEventSOEGroup")
                    if not label:
                        continue
                    events.append({
                        "sequenceNumber": event.get("sequenceNumber"),
                        "label": label,
                        "isDefiningEvent": bool(event.get("isDefiningEvent")),
                    })

            events.sort(
                key=lambda item: (
                    item["sequenceNumber"] is None,
                    item["sequenceNumber"] if item["sequenceNumber"] is not None else 0,
                )
            )
            event_sequences[str(m_key)] = events
    return event_sequences


def main():
    data_path = find_clean_cases()
    if data_path is None:
        print("BLOCKED: clean_cases.json is not present in the repository.")
        print("Download the cleaned dataset or run data_cleaning.ipynb, then rerun this script.")
        return 0

    df = pd.read_json(data_path)
    required = {"analysisNarrative", "text_lemmatized", "label", "eventDate"}
    missing = sorted(required.difference(df.columns))
    if missing:
        print(f"BLOCKED: clean_cases.json is missing columns: {', '.join(missing)}")
        return 0

    if len(df) != 21651 or df["label"].nunique() != 25:
        print(
            f"BLOCKED: unexpected dataset version: {len(df)} rows / "
            f"{df['label'].nunique()} classes; expected 21651 / 25."
        )
        return 0

    os.makedirs("models", exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(
        df[["analysisNarrative", "text_lemmatized", "eventDate"]],
        df["label"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.85,
            sublinear_tf=True,
            max_features=10000,
        )),
        ("classifier", LinearSVC(
            C=0.5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=5000,
        )),
    ])
    pipeline.fit(X_train["text_lemmatized"], y_train)
    predictions = pipeline.predict(X_test["text_lemmatized"])

    stratified_accuracy = accuracy_score(y_test, predictions)
    stratified_macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
    temporal_train, temporal_test = temporal_split(df)
    temporal_predictions = None
    temporal_macro_f1 = None
    if len(temporal_train) > 0 and len(temporal_test) > 0:
        temporal_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=3,
                max_df=0.85,
                sublinear_tf=True,
                max_features=10000,
            )),
            ("classifier", LinearSVC(
                C=0.5,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000,
            )),
        ])
        temporal_pipeline.fit(
            temporal_train["text_lemmatized"],
            temporal_train["label"],
        )
        temporal_predictions = temporal_pipeline.predict(
            temporal_test["text_lemmatized"]
        )
        temporal_macro_f1 = f1_score(
            temporal_test["label"],
            temporal_predictions,
            average="macro",
            zero_division=0,
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.85,
            sublinear_tf=True,
            max_features=10000,
        )),
        ("classifier", LinearSVC(
            C=0.5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=5000,
        )),
    ])
    cv_scores = cross_val_score(
        cv_pipeline,
        df["text_lemmatized"],
        df["label"],
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )
    report_rows = [
        {
            "class": label,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1": values["f1-score"],
            "support": values["support"],
        }
        for label, values in report.items()
        if label not in {"accuracy", "macro avg", "weighted avg"}
    ]
    pd.DataFrame(report_rows).to_csv(
        os.path.join("models", "phase1_class_metrics.csv"),
        index=False,
    )

    event_sequences = load_event_sequences("ntsb_cases.json")
    error_rows = []
    for position, row_index in enumerate(X_test.index):
        row_index = int(row_index)
        true_label = y_test.loc[row_index]
        pred_label = predictions[position]
        if true_label != pred_label and true_label in LOW_F1_CLASSES:
            m_key = df.loc[row_index, "mKey"] if "mKey" in df else row_index
            events = event_sequences.get(str(m_key), [])
            defining_labels = [
                event["label"] for event in events if event["isDefiningEvent"]
            ]
            all_labels = [event["label"] for event in events]
            event_sequence = " -> ".join(
                f"{event['sequenceNumber']}: {event['label']}"
                f"{' [DEFINING]' if event['isDefiningEvent'] else ''}"
                for event in events
            )
            error_rows.append({
                "mKey": m_key,
                "true_label": true_label,
                "predicted_label": pred_label,
                "predicted_is_other_event": pred_label in all_labels,
                "predicted_is_defining_event": pred_label in defining_labels,
                "true_is_sequence_event": true_label in all_labels,
                "event_sequence": event_sequence,
                "analysisNarrative": df.loc[row_index, "analysisNarrative"],
            })
    pd.DataFrame(error_rows).groupby("true_label", sort=False).head(20).to_csv(
        os.path.join("models", "phase1_error_analysis.csv"),
        index=False,
    )

    summary = pd.DataFrame([{
        "stratified_test_accuracy": stratified_accuracy,
        "stratified_test_macro_f1": stratified_macro_f1,
        "temporal_test_macro_f1": temporal_macro_f1,
        "temporal_train_rows": len(temporal_train),
        "temporal_test_rows": len(temporal_test),
        "cv_macro_f1_mean": cv_scores.mean(),
        "cv_macro_f1_std": cv_scores.std(),
    }])
    summary.to_csv(
        os.path.join("models", "phase1_validation_summary.csv"),
        index=False,
    )
    print(summary.to_string(index=False))
    print("Saved phase1 validation and error-analysis files to models/.")


if __name__ == "__main__":
    sys.exit(main())
