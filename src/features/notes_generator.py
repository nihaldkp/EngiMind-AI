from src.prompt_engineering.structured_prompts import NOTES_TEMPLATE
from src.utils.validators import validate_text

def generate_notes(engine, subject, topic, detail_level, document_context=""):
    topic = validate_text(topic, "Topic or source material", 3, 12000)
    prompt = NOTES_TEMPLATE.format(subject=subject, topic=topic, detail_level=detail_level)
    if document_context:
        prompt += (
            "\nUse the following uploaded study material as grounding when relevant. "
            "Do not invent information missing from the material.\n"
            f"Uploaded study material:\n{document_context}"
        )
    return engine.generate(prompt, "notes")
