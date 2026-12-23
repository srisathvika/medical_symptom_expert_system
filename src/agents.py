from .safety import safety_screen

def planning_agent(symptom_text, age=None, duration=None):
    text = (symptom_text or "").strip()
    missing = []
    if not text:
        missing.append("symptom description")
    if age is None:
        missing.append("age (optional contextual field)")
    return {
        "valid": bool(text),
        "missing_fields": missing,
        "structured_input": {
            "symptom_text": text,
            "age": age,
            "duration_days": duration
        },
        "note": "Planning Agent validates and structures the narrative; it does not diagnose."
    }

def safety_agent(planned):
    return safety_screen(planned["structured_input"]["symptom_text"])

def execution_agent(safety, prediction=None):
    if safety["urgent"]:
        return {
            "status": "Possible emergency warning phrase detected",
            "predicted_label": None,
            "guidance": safety["message"],
            "human_review_required": True,
            "external_action_executed": False
        }
    return {
        "status": "Educational classification only — not a diagnosis",
        "predicted_label": prediction[0] if prediction else None,
        "guidance": "The classifier identifies a pattern in a synthetic research dataset. It cannot confirm or exclude a disease. Contact a qualified healthcare professional for assessment, especially if symptoms are worsening, severe, persistent or concerning. Do not start, stop or change medication based on this prototype.",
        "human_review_required": True,
        "external_action_executed": False
    }
