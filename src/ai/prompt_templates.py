def study_prompt(subject, difficulty, style, question, history, document_context=""):
    context = "\n".join(
        f"{item['role'].title()}: {item['content']}" for item in history[-8:]
    )
    grounding = ""
    if document_context:
        grounding = (
            "\nWhen the uploaded study materials are relevant, ground the answer in "
            "the supplied material below. If the material does not contain the answer, "
            "say that the uploaded documents do not contain enough information.\n"
            f"Uploaded study material:\n{document_context}\n"
        )
    return (
        "You are an experienced engineering professor. Be technically accurate, "
        "structured, and helpful.\n"
        f"Subject: {subject}\nDifficulty: {difficulty}\n"
        f"Explanation style: {style}\n"
        "Use headings, concise examples, equations in readable plain text, "
        "applications, and an examination takeaway where useful.\n"
        f"Conversation context:\n{context}\n\n"
        f"{grounding}\n"
        f"Student question: {question}"
    )

def document_prompt(document_text, task, question=""):
    excerpt = document_text[:12000]
    return (
        "Answer only from the supplied document when the task requires grounding.\n"
        "Clearly label document-grounded information separately from general explanations.\n"
        f"Task: {task}\n"
        f"Question: {question}\n"
        f"Document text:\n{excerpt}"
    )
