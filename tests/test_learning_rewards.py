from src.database.db import Database
from src.database.history import HistoryStore
from src.features.learning_rewards import reward_completed_activity


def test_quiz_rewards_are_idempotent_and_persist_per_profile(tmp_path):
    database_path = tmp_path / "rewards.db"
    database = Database(database_path)
    student = database.create_student_profile("Avery")
    scoped_database = database.for_student(student["id"])
    store = HistoryStore(scoped_database)
    store.save_quiz_attempt("Circuits", "Ohm's law", 4, 5)

    first = reward_completed_activity(
        store,
        scoped_database,
        "quiz:attempt-1",
        "quiz_attempt",
        "Completed a quiz",
        score=4,
        total=5,
    )
    duplicate = reward_completed_activity(
        store,
        scoped_database,
        "quiz:attempt-1",
        "quiz_attempt",
        "Completed a quiz",
        score=4,
        total=5,
    )

    assert first["xp_awarded"] == 18
    assert {item["key"] for item in first["new_achievements"]} == {
        "first-steps",
        "first-quiz",
    }
    assert duplicate == {"xp_awarded": 0, "new_achievements": []}

    reopened = Database(database_path).for_student(student["id"])
    reopened_store = HistoryStore(reopened)
    assert reopened_store.get_xp_total() == 18
    assert [item["achievement_key"] for item in reopened_store.get_achievements()] == [
        "first-steps",
        "first-quiz",
    ]


def test_topic_rewards_are_once_per_topic_and_other_profiles_are_isolated(tmp_path):
    database = Database(tmp_path / "topic-rewards.db")
    first = database.create_student_profile("First")
    second = database.create_student_profile("Second")
    first_db = database.for_student(first["id"])
    first_store = HistoryStore(first_db)
    second_store = HistoryStore(database.for_student(second["id"]))

    first_store.set_topic_completed("Signals", "Sampling", True)
    first_reward = reward_completed_activity(
        first_store,
        first_db,
        "topic:signals:sampling",
        "topic_completed",
        "Completed Sampling",
    )
    repeated_reward = reward_completed_activity(
        first_store,
        first_db,
        "topic:signals:sampling",
        "topic_completed",
        "Completed Sampling",
    )

    assert first_reward["xp_awarded"] == 15
    assert repeated_reward["xp_awarded"] == 0
    assert first_store.get_xp_total() == 15
    assert second_store.get_xp_total() == 0


def test_unrewarded_or_unscored_activity_does_not_create_xp(tmp_path):
    database = Database(tmp_path / "no-reward.db")
    student = database.create_student_profile("Student")
    scoped_database = database.for_student(student["id"])
    store = HistoryStore(scoped_database)

    no_score = reward_completed_activity(
        store,
        scoped_database,
        "quiz:no-score",
        "quiz_attempt",
        "Incomplete quiz",
        score=0,
        total=0,
    )
    unknown_activity = reward_completed_activity(
        store,
        scoped_database,
        "activity:failed",
        "failed_ai_request",
        "Failed AI request",
    )

    assert no_score["xp_awarded"] == 0
    assert unknown_activity["xp_awarded"] == 0
    assert store.get_xp_total() == 0
