def zero_shot_prompt(subject: str, topic: str, question: str) -> str:
    return (
        f"As an engineering professor, explain {topic} in {subject}.\n"
        f"Question: {question}\n"
        "Do not assume information that was not provided."
    )
