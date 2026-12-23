# Medical Symptom Expert System — Hugging Face Edition

## Safety notice
Educational coursework prototype only. NOT a medical device, diagnosis, triage service or treatment tool. The selected Hugging Face dataset contains synthetic symptom descriptions, not real patient records or clinically validated diagnoses. Model outputs and scores have no clinical meaning. The warning-sign screen is a limited keyword checklist and cannot rule out an emergency. If a life-threatening emergency is suspected, do not use this app; in the UK call 999, otherwise use the local emergency number. No medication is prescribed and no referral or external action is actually sent.

## Dataset
- Hugging Face ID: `notlath/eng_dataset`
- Split: `train` (the dataset card describes one source file and recommends creating stratified train/validation/test splits)
- Fields: `text` (symptom narrative), `label` (six-class integer label)
- Dataset card: 3,000 records, six classes with 500 examples each; synthetic English symptom narratives; CC BY 4.0.
- The application uses Hugging Face streaming (`streaming=True`) and reads at most 3,000 rows. It does not intentionally download the full dataset as a local CSV. Streaming still uses network bandwidth and the Hugging Face library may maintain small cache files.
- The code maps labels using the dataset card's class order: 0 Dengue, 1 Diarrhea, 2 Influenza, 3 Measles, 4 Pneumonia, 5 Typhoid. Verify the mapping against the live dataset card if the upstream dataset changes.

Dataset page: https://huggingface.co/datasets/notlath/eng_dataset

## Architecture aligned with coursework
- Main ML component: one Random Forest classifier.
- Text preprocessing: TF-IDF vectorisation, used as preprocessing rather than a second classifier.
- Planning Agent: validates and structures the free-text symptom narrative.
- Independent safety screen: checks a limited set of emergency warning keywords and takes priority over ML output.
- Local knowledge base: short educational safety/scope notes.
- Execution Agent: generates cautious non-diagnostic text; no external referrals or actions are executed.
- LangGraph `StateGraph` orchestrates Planning → Safety Screening → (conditional) Classification → Execution.
- Streamlit user interface.

## Setup (macOS/Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- First startup requires internet access to stream up to 3,000 examples from Hugging Face.
- The first run may take a little time while the dataset streams and the model trains. Streamlit caches the prepared model for the current session.
- No API key, paid API or local LLM is required.
- Run `pytest -q` to execute the basic tests.

## Evaluation
The app creates stratified 70% training, 15% validation and 15% test partitions from the streamed sample, following the dataset card's suggested proportions. The validation partition is reserved for future tuning; the current reportable metrics are calculated on the held-out test partition. Metrics describe classification of synthetic dataset labels only, not clinical performance.

## Project structure
```text
app.py
src/
  data.py
  model.py
  agents.py
  safety.py
  knowledge.py
tests/
  test_safety.py
docs/
  DATASET_AND_METHOD.md
requirements.txt
```
