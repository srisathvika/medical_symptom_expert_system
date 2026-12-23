from datasets import load_dataset
import pandas as pd

DATASET_ID = "notlath/eng_dataset"
DATASET_SPLIT = "train"
MAX_ROWS = 3000

# Class order documented on the dataset card and illustrated by its preview.
LABEL_MAP = {
    0: "Dengue",
    1: "Diarrhea",
    2: "Influenza",
    3: "Measles",
    4: "Pneumonia",
    5: "Typhoid",
}

def stream_symptom_dataset(limit: int = MAX_ROWS) -> pd.DataFrame:
    """Stream a bounded number of records; do not download a full local CSV."""
    ds = load_dataset(DATASET_ID, split=DATASET_SPLIT, streaming=True)
    rows = []
    for item in ds.take(limit):
        text = str(item.get("text", "")).strip()
        label = item.get("label")
        if text and label is not None:
            label = int(label)
            rows.append({"text": text, "label_id": label,
                         "condition_label": LABEL_MAP.get(label, f"Unknown_{label}")})
    if not rows:
        raise RuntimeError("No usable rows were streamed from Hugging Face.")
    frame = pd.DataFrame(rows).drop_duplicates(subset=["text", "label_id"])
    if frame["label_id"].nunique() < 2:
        raise RuntimeError("The streamed sample contains fewer than two classes.")
    return frame
