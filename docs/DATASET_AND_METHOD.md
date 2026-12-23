# Dataset and methodology

## Source
`notlath/eng_dataset` on Hugging Face, dataset card title “Clinical Symptom2Disease English Dataset”.
Dataset card reports 3,000 synthetic English symptom narratives, six labels with 500 samples per class, and CC BY 4.0. It identifies `text` and `label` as the fields and recommends stratified 70/15/15 train/validation/test partitions.

## Streaming
The application calls `load_dataset(..., split="train", streaming=True)` and uses `.take(3000)`. It does not intentionally download a full local CSV. The stream still requires network access and may use the Hugging Face datasets cache.

## Model
TF-IDF converts symptom narratives to numeric word/ngram features. A single RandomForestClassifier performs the multi-class classification. The TF-IDF vectorizer is preprocessing, not a second predictive model. The data is split stratified into 70% train, 15% validation and 15% test. Metrics are calculated on the held-out test split. The validation split is reserved for future model selection.

## Class mapping
The dataset card preview demonstrates the integer mapping used in `src/data.py`: 0 Dengue, 1 Diarrhea, 2 Influenza, 3 Measles, 4 Pneumonia, 5 Typhoid. Recheck the upstream dataset card before final submission if the dataset changes.

## Limitations
All records are synthetic; only six classes; text-only; English-only; labels and patterns are not clinically validated. Results are not evidence of diagnostic performance. The keyword warning screen is incomplete. The system is not safe for patient use.

## LangGraph orchestration
The application compiles a LangGraph `StateGraph` with four nodes: Planning, Safety Screening, Classification and Execution. A conditional edge routes directly from Safety Screening to Execution when a warning phrase is detected, suppressing the Random Forest prediction. Otherwise, the graph runs the Random Forest classification node before Execution. This is a fixed, transparent workflow; it does not use autonomous agent negotiation or external tools.
