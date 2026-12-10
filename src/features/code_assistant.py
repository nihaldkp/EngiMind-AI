from src.utils.validators import validate_text

def generate_code_help(engine, language, task, code):
    code = validate_text(code, "Code or request", 3, 15000)
    prompt = (
        "You are an experienced engineering programming instructor.\n"
        f"Programming language: {language}\n"
        f"Task: {task}\n"
        "Requirements:\n"
        "- Keep code understandable to engineering students.\n"
        "- Explain line by line.\n"
        "- Identify assumptions and possible edge cases.\n"
        "- Do not claim code was executed unless it was actually executed.\n\n"
        f"Student code or request:\n{code}"
    )
    return engine.generate(prompt, "code")
