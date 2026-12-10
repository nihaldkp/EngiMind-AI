def few_shot_prompt(subject: str, topic: str, question: str) -> str:
    examples = (
        "Example 1:\nInput: What is a first-order RC response?\n"
        "Output: Definition, differential equation, step-response equation, and a practical interpretation.\n\n"
        "Example 2:\nInput: Why is a capacitor an open circuit at steady DC?\n"
        "Output: State the physical principle, derive the DC result, and connect it to a circuit application.\n\n"
    )
    return (
        f"{examples}Now answer in the same structured educational style.\n"
        f"Subject: {subject}\nTopic: {topic}\nQuestion: {question}"
    )
