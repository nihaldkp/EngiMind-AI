import json
import re

from src.utils.validators import validate_text


def generate_flashcards(engine, topic: str, document_context: str = "") -> dict:
    topic = validate_text(topic, "Flashcard topic", 3, 4000)
    prompt = (
        "You are an engineering professor creating revision flashcards.\n"
        f"Create 5 accurate question-and-answer cards about: {topic}\n"
        'Return only valid JSON: {"cards":[{"question":"...","answer":"..."}]}.\n'
        "Keep each answer concise. Do not invent unsupported formulas or facts."
    )
    if document_context:
        prompt += (
            "\nUse the following uploaded study material as the source for cards. "
            "Do not invent unsupported facts.\n"
            f"Uploaded study material:\n{document_context}"
        )
    result = engine.generate(prompt, "flashcards")

    text = result["text"].strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    start, end = text.find("{"), text.rfind("}")
    try:
        payload = json.loads(text[start:end + 1]) if start >= 0 and end >= start else {}
    except json.JSONDecodeError as exc:
        raise ValueError("The AI flashcard response could not be parsed. Please try again.") from exc

    cards = payload.get("cards") if isinstance(payload, dict) else None
    if not isinstance(cards, list) or not cards:
        raise ValueError("The AI did not return valid flashcards. Please try again.")
    parsed = []
    for card in cards:
        if not isinstance(card, dict):
            raise ValueError("The AI returned a malformed flashcard.")
        question = str(card.get("question", "")).strip()
        answer = str(card.get("answer", "")).strip()
        if not question or not answer:
            raise ValueError("A generated flashcard is missing its question or answer.")
        parsed.append({"question": question, "answer": answer})
    return {"cards": parsed, "mode": result["mode"]}
