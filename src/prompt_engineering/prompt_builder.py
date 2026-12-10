def build_prompt(role: str, subject: str, topic: str, task: str,
                 academic_level: str, style: str, output_format: str,
                 constraints: str = "") -> str:
    return (
        "You are an experienced engineering professor and subject-matter expert.\n"
        f"Role: {role}\n"
        f"Subject: {subject}\n"
        f"Topic: {topic}\n"
        f"Academic level: {academic_level}\n"
        f"Explanation style: {style}\n"
        f"Task: {task}\n"
        f"Required output format: {output_format}\n"
        f"Constraints: {constraints or 'Use clear technical language, state assumptions, and do not invent unavailable data.'}\n"
        "Structure your answer into clearly labelled sections and identify where a result needs verification."
    )
