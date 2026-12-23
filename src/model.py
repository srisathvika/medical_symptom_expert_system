from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from .data import stream_symptom_dataset, LABEL_MAP

def train_and_evaluate(limit=3000):
    df = stream_symptom_dataset(limit)
    X = df["text"].astype(str)
    y = df["label_id"].astype(int)

    # Stratified 70/15/15 split. Validation is retained separately for later tuning.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2),
                                  stop_words="english", min_df=2)),
        ("classifier", RandomForestClassifier(
            n_estimators=200, max_depth=None, min_samples_leaf=1,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    labels = sorted(y.unique())
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "labels": [LABEL_MAP.get(int(x), str(x)) for x in labels],
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "streamed_rows": int(len(df)),
        "class_distribution": {LABEL_MAP.get(int(k), str(k)): int(v) for k,v in y.value_counts().sort_index().items()},
        "classification_report": classification_report(y_test, pred, labels=labels,
            target_names=[LABEL_MAP.get(int(x), str(x)) for x in labels],
            output_dict=True, zero_division=0)
    }
    # Random Forest feature importances refer to TF-IDF terms.
    tfidf = model.named_steps["tfidf"]
    rf = model.named_steps["classifier"]
    terms = tfidf.get_feature_names_out()
    metrics["top_terms"] = sorted(
        [{"term": str(term), "importance": float(value)}
         for term, value in zip(terms, rf.feature_importances_)],
        key=lambda x: x["importance"], reverse=True
    )[:20]
    return model, metrics, df

def predict_symptom_text(model, text):
    pred = int(model.predict([text])[0])
    probs = model.predict_proba([text])[0]
    classes = model.named_steps["classifier"].classes_
    return LABEL_MAP.get(pred, str(pred)), {
        LABEL_MAP.get(int(c), str(c)): float(p) for c,p in zip(classes, probs)
    }
