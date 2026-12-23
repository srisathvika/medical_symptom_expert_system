import streamlit as st
import pandas as pd
from src.model import train_and_evaluate
from src.workflow import build_medical_workflow, run_medical_workflow
from src.data import DATASET_ID, MAX_ROWS
from src.knowledge import NOTES

st.set_page_config(page_title="Medical Symptom Expert System", page_icon="🩺", layout="wide")
st.title("Medical Symptom Expert System")
st.error("EDUCATIONAL PROTOTYPE ONLY — NOT a medical device, diagnosis, triage service or treatment tool. The dataset contains synthetic narratives. Model outputs have no clinical validity.")
with st.expander("Emergency and privacy notice", expanded=True):
    st.write("If a life-threatening emergency is suspected, do not use this app. In the UK call 999; elsewhere use your local emergency number.")
    st.write("A negative result from the limited keyword screen does not rule out an emergency. Enter fictional or de-identified examples only.")

@st.cache_resource(show_spinner="Streaming Hugging Face data and training the Random Forest...")
def load_components():
    model, metrics, dataset_preview = train_and_evaluate(MAX_ROWS)
    workflow = build_medical_workflow()
    return model, metrics, dataset_preview, workflow

model, metrics, dataset_preview, workflow = load_components()

tab1, tab2, tab3 = st.tabs(["Symptom assessment", "Dataset & model evaluation", "Knowledge base & limitations"])
with tab1:
    st.subheader("Describe the symptoms")
    with st.form("symptom_assessment"):
        symptom_text = st.text_area("Symptom description", height=68, placeholder="Example for coursework testing only: I have had a fever, cough and muscle aches for two days...")
        c1,c2 = st.columns(2)
        age = c1.number_input("Age (optional context)", min_value=0, max_value=120, value=30)
        duration = c2.number_input("Duration in days (optional)", min_value=0, max_value=365, value=2)
        submit = st.form_submit_button("Run educational assessment", type="primary")
    if submit:
        if not symptom_text.strip():
            st.warning("Please enter a symptom description.")
        else:
            result = run_medical_workflow(workflow, symptom_text, age, duration, model)
            st.markdown("### LangGraph workflow execution")
            st.write("Executed nodes: Planning → Safety Screening → " +
                     ("Execution (safety override)" if result["safety"]["urgent"] else "Random Forest Classification → Execution"))
            st.markdown("### Agent 1 — Planning Agent")
            st.json(result["planned"])
            st.markdown("### Independent safety screening")
            if result["safety"]["urgent"]:
                st.error(result["safety"]["message"])
                st.write("Matched warning phrases:", ", ".join(result["safety"]["triggered"]))
            else:
                st.info(result["safety"]["message"])
            if result.get("prediction"):
                st.markdown("### Main ML component — Random Forest")
                st.write("Illustrative dataset label:", result["prediction"][0])
                st.caption("The displayed model scores are not clinical probabilities and must not be used to diagnose or rule out any condition.")
                st.json(result["prediction"][1])
            else:
                st.warning("The model output was suppressed because a possible warning phrase was detected.")
            st.markdown("### Agent 2 — Execution Agent")
            st.json(result["execution"])
            st.caption("No referral, notification, prescription or external action has been executed.")

with tab2:
    st.subheader("Hugging Face dataset overview")
    a,b,c = st.columns(3)
    a.metric("Streamed records", f"{metrics['streamed_rows']:,}")
    b.metric("Training records", f"{metrics['train_rows']:,}")
    c.metric("Test records", f"{metrics['test_rows']:,}")
    st.write("Class distribution in streamed sample")
    st.dataframe(pd.DataFrame([{"class":k,"records":v} for k,v in metrics["class_distribution"].items()]), use_container_width=True)
    st.write("Sample records (synthetic symptom narratives)")
    st.dataframe(dataset_preview.head(8), use_container_width=True)
    st.subheader("Random Forest test evaluation")
    a,b,c,d = st.columns(4)
    a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    b.metric("Macro precision", f"{metrics['precision_macro']:.3f}")
    c.metric("Macro recall", f"{metrics['recall_macro']:.3f}")
    d.metric("Macro F1", f"{metrics['f1_macro']:.3f}")
    st.caption(f"Validation records: {metrics['validation_rows']:,}. Metrics are calculated on the held-out test set and describe only classification of synthetic dataset labels.")
    st.write("Confusion matrix (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(metrics["confusion_matrix"], index=metrics["labels"], columns=metrics["labels"]), use_container_width=True)
    st.write("Top TF-IDF terms by Random Forest feature importance")
    st.dataframe(pd.DataFrame(metrics["top_terms"]), use_container_width=True)

with tab3:
    st.subheader("Local knowledge base")
    for note in NOTES:
        st.markdown("- " + note)
    st.markdown("**Not implemented:** EHR integration, clinical protocol validation, authentication, persistent patient records, real referrals, clinician notifications, or clinical deployment.")
