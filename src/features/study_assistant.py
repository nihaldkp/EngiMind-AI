from src.ai.prompt_templates import study_prompt
from src.utils.validators import validate_text

def generate_study_answer(engine, subject, difficulty, style, question, history, document_context=""):
    question = validate_text(question, "Question", 3, 5000)
    prompt = study_prompt(subject, difficulty, style, question, history, document_context)
    return engine.generate(prompt, "study")
