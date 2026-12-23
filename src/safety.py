# Limited educational keyword screen only. Not a clinical triage protocol.
WARNING_TERMS = {
    "severe difficulty breathing": "Severe difficulty breathing",
    "can't breathe": "Severe difficulty breathing",
    "cannot breathe": "Severe difficulty breathing",
    "chest pain": "Chest pain",
    "unconscious": "Unconsciousness",
    "hard to wake": "Difficulty waking",
    "new confusion": "New confusion",
    "blue lips": "Blue/grey lips",
    "severe bleeding": "Severe bleeding",
    "face drooping": "Possible stroke sign",
    "slurred speech": "Possible stroke sign",
    "one-sided weakness": "Possible stroke sign",
}
def safety_screen(text):
    lower = (text or "").lower()
    hits = [label for term,label in WARNING_TERMS.items() if term in lower]
    if hits:
        return {"urgent": True, "triggered": sorted(set(hits)),
                "message": "A possible warning phrase was detected. Do not wait for this model output. Seek emergency medical help now. In the UK call 999; elsewhere use your local emergency number."}
    return {"urgent": False, "triggered": [],
            "message": "No phrase from this limited keyword list was detected. This does NOT mean the person is safe or rule out an emergency. Seek professional advice if symptoms are severe, worsening, persistent, worrying or uncertain."}
