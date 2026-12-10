from src.prompt_engineering.prompt_builder import build_prompt
from src.prompt_engineering.zero_shot import zero_shot_prompt
from src.prompt_engineering.few_shot import few_shot_prompt

def test_prompt_builder_contains_selected_constraints():
    prompt = build_prompt(
        "Mathematics Tutor", "Engineering Mathematics", "Laplace transform",
        "Solve", "Intermediate", "Detailed explanation", "Step-by-step solution",
        "Include units",
    )
    assert "Mathematics Tutor" in prompt
    assert "Engineering Mathematics" in prompt
    assert "Include units" in prompt

def test_zero_and_few_shot_prompts_are_distinct():
    zero = zero_shot_prompt("Control Systems", "PID", "Explain tuning")
    few = few_shot_prompt("Control Systems", "PID", "Explain tuning")
    assert "Example" not in zero
    assert "Example" in few
