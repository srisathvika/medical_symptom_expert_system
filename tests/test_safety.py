from src.safety import safety_screen
def test_chest_pain_flag():
    assert safety_screen("I have chest pain")["urgent"] is True
def test_no_keyword_is_not_clearance():
    result = safety_screen("I have a mild headache")
    assert result["urgent"] is False
    assert "does NOT mean" in result["message"]
