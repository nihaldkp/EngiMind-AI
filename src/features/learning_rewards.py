from typing import Any, Dict

from src.database.db import Database
from src.database.history import HistoryStore
from src.features.progress_tracker import get_learning_summary


_BASE_XP = {
    "study_question": 10,
    "notes_generated": 5,
    "numerical_solver": 5,
    "code_assistant": 5,
    "pdf_analysis": 5,
    "document_question": 10,
    "prompt_comparison": 5,
    "flashcard_review": 3,
    "topic_completed": 15,
    "focused_study": 5,
}


def reward_completed_activity(
    history_store: HistoryStore,
    database: Database,
    event_key: str,
    activity_type: str,
    description: str,
    score: int = 0,
    total: int = 0,
) -> Dict[str, Any]:
    if activity_type == "quiz_attempt":
        if total <= 0:
            return {"xp_awarded": 0, "new_achievements": []}
        amount = 10 + 2 * max(0, min(int(score), int(total)))
    else:
        amount = _BASE_XP.get(activity_type, 0)
    if amount <= 0:
        return {"xp_awarded": 0, "new_achievements": []}

    awarded = history_store.award_xp(event_key, amount, description)
    if not awarded:
        return {"xp_awarded": 0, "new_achievements": []}

    summary = get_learning_summary(database)
    xp_total = history_store.get_xp_total()
    candidates = []
    if xp_total > 0:
        candidates.append(
            ("first-steps", "First Steps", "Completed a genuine learning activity.")
        )
    if summary["quizzes_attempted"] >= 1:
        candidates.append(
            ("first-quiz", "First Quiz", "Completed your first quiz attempt.")
        )
    if summary["topics_completed"] >= 5:
        candidates.append(
            ("topic-builder", "Topic Builder", "Completed five tracked topics.")
        )
    if summary["current_streak"] >= 3:
        candidates.append(
            ("three-day-streak", "Three-Day Streak", "Studied on three consecutive days.")
        )
    if summary["quizzes_attempted"] >= 5 and summary["average_quiz_score"] >= 80:
        candidates.append(
            ("quiz-mastery", "Quiz Mastery", "Averaged at least 80% across five quizzes.")
        )
    for milestone in (100, 500):
        if xp_total >= milestone:
            candidates.append(
                (
                    f"xp-{milestone}",
                    f"{milestone} XP",
                    f"Earned {milestone} experience points.",
                )
            )

    new_achievements = [
        {"key": key, "name": name, "description": detail}
        for key, name, detail in candidates
        if history_store.unlock_achievement(key, name, detail)
    ]
    return {"xp_awarded": amount, "new_achievements": new_achievements}
