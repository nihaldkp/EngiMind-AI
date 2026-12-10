from src.prompt_engineering.structured_prompts import NUMERICAL_TEMPLATE
from src.utils.validators import validate_text

def generate_numerical_solution(engine, subject, problem):
    problem = validate_text(problem, "Numerical problem", 3, 8000)
    prompt = NUMERICAL_TEMPLATE.format(problem=problem, subject=subject)
    return engine.generate(prompt, "numerical")
