import json
import re

from src.prompt_engineering.structured_prompts import QUIZ_TEMPLATE
from src.utils.validators import validate_text


def generate_quiz(engine, subject, topic, question_type, difficulty, count, document_context=""):
    topic = validate_text(topic, "Quiz topic", 3, 4000)
    count = max(1, min(int(count), 20))
    prompt = QUIZ_TEMPLATE.format(
        count=count,
        question_type=question_type,
        topic=topic,
        subject=subject,
        difficulty=difficulty,
    )
    if document_context:
        prompt += (
            "\nUse the following uploaded study material as the source for questions "
            "and answers. Do not invent unsupported information.\n"
            f"Uploaded study material:\n{document_context}"
        )
    response = engine.generate(prompt, "quiz")
    return {
        "questions": parse_quiz_questions(response["text"], count),
        "mode": response["mode"],
    }


def parse_quiz_questions(text: str, expected_count: int) -> list[dict]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE
        )
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The AI quiz response was not valid JSON. Please try again.")
    try:
        payload = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError("The AI quiz response could not be parsed. Please try again.") from exc

    raw_questions = payload.get("questions") if isinstance(payload, dict) else None
    if not isinstance(raw_questions, list) or len(raw_questions) != expected_count:
        raise ValueError("The AI quiz response did not contain the requested number of questions.")

    questions = []
    for raw in raw_questions:
        if not isinstance(raw, dict):
            raise ValueError("The AI returned a malformed quiz question.")
        question = str(raw.get("question", "")).strip()
        answer = str(raw.get("answer", "")).strip()
        explanation = str(raw.get("explanation", "")).strip()
        if not question or not answer:
            raise ValueError("The AI returned a quiz question without an answer.")
        kind = str(
            raw.get("type", "multiple_choice" if raw.get("options") else "short_answer")
        ).lower()
        raw_options = raw.get("options", {})
        if isinstance(raw_options, dict):
            options = {str(key): str(value).strip() for key, value in raw_options.items()}
        elif isinstance(raw_options, list):
            options = {chr(65 + i): str(value).strip() for i, value in enumerate(raw_options)}
        else:
            raise ValueError("The AI returned malformed quiz options.")

        if options:
            expected_options = 2 if kind == "true_false" else 4
            if len(options) != expected_options or any(not value for value in options.values()):
                raise ValueError(f"{kind.replace('_', ' ').title()} questions have invalid options.")
        if options and answer.upper() in options:
            answer = f"{answer.upper()}. {options[answer.upper()]}"
        elif options and kind == "true_false" and answer.casefold() in {"true", "false"}:
            answer_key = next(
                (key for key, value in options.items() if value.casefold() == answer.casefold()),
                None,
            )
            if answer_key is None:
                raise ValueError("The AI returned a true/false answer that does not match an option.")
            answer = f"{answer_key}. {options[answer_key]}"
        elif options and answer not in {f"{key}. {value}" for key, value in options.items()}:
            raise ValueError("The AI returned an answer that does not match any option.")

        questions.append({
            "question": question,
            "type": kind,
            "options": options,
            "answer": answer,
            "explanation": explanation,
            "objective": kind in {"multiple_choice", "true_false", "numerical"},
        })
    return questions


def calculate_score(answers: dict, correct_answers: dict) -> tuple[int, int]:
    def normalize(value):
        return " ".join(str(value).strip().casefold().split())

    score = sum(
        1 for key, value in answers.items()
        if key in correct_answers and normalize(correct_answers[key]) == normalize(value)
    )
    return score, len(correct_answers)
