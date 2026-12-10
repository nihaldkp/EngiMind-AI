from datetime import date

from src.database.db import Database
from src.database.history import HistoryStore
from src.features.progress_tracker import (
    calculate_goal_progress,
    get_completed_topics,
    get_daily_activity,
    get_daily_study_time,
    get_goals,
    get_learning_summary,
    get_quiz_trend,
    get_revision_suggestions,
    get_subject_progress,
    get_study_time_distribution,
)


def test_activity_quiz_and_topic_persistence(tmp_path):
    database = Database(tmp_path / "progress.db")
    store = HistoryStore(database)

    store.record_learning_activity("study_question", "Control Systems", "PID")
    store.record_study_session(
        "Control Systems",
        "PID",
        900,
        "2026-01-01T10:00:00",
        "2026-01-01T10:15:00",
    )
    store.save_quiz_attempt("Control Systems", "PID", 4, 5)
    store.set_topic_completed("Control Systems", "PID", True)
    store.set_study_goal("daily_minutes", 30, "Control Systems")

    summary = get_learning_summary(database)
    assert summary["study_sessions"] == 1
    assert summary["study_minutes"] == 15.0
    assert summary["quizzes_attempted"] == 1
    assert summary["topics_completed"] == 1
    assert summary["quiz_accuracy"] == 80.0

    trend = get_quiz_trend(database)
    assert len(trend) == 1
    assert trend.iloc[0]["accuracy"] == 80.0

    subjects = get_subject_progress(database)
    assert subjects.iloc[0]["subject"] == "Control Systems"
    assert subjects.iloc[0]["topics_completed"] == 1
    assert subjects.iloc[0]["topics_remaining"] == 0
    assert subjects.iloc[0]["topic_completion_percent"] == 100

    completed = get_completed_topics(database)
    assert completed.iloc[0]["topic"] == "PID"


def test_empty_database_has_meaningful_zero_data(tmp_path):
    database = Database(tmp_path / "empty-progress.db")

    summary = get_learning_summary(database)
    assert summary["study_sessions"] == 0
    assert summary["study_minutes"] == 0
    assert summary["quizzes_attempted"] == 0
    assert summary["topics_completed"] == 0
    assert summary["current_streak"] == 0

    assert get_quiz_trend(database).empty
    assert get_subject_progress(database).empty
    assert get_completed_topics(database).empty
    assert get_daily_activity(database, 7)["activity"].sum() == 0
    assert get_daily_study_time(database, 7)["minutes"].sum() == 0


def test_average_quiz_score_and_overall_accuracy(tmp_path):
    database = Database(tmp_path / "quiz-progress.db")
    store = HistoryStore(database)
    store.save_quiz_attempt("Circuits", "Ohm's law", 4, 5)
    store.save_quiz_attempt("Circuits", "Kirchhoff", 1, 5)

    summary = get_learning_summary(database)
    assert summary["average_quiz_score"] == 50.0
    assert summary["quiz_accuracy"] == 50.0


def test_goal_tracking_persists(tmp_path):
    database = Database(tmp_path / "goal.db")
    store = HistoryStore(database)
    store.set_study_goal("daily_minutes", 30, "Circuits", date.today().isoformat())
    store.record_study_session(
        "Circuits",
        "DC analysis",
        600,
        f"{date.today().isoformat()}T09:00:00",
        f"{date.today().isoformat()}T09:10:00",
    )

    goal = {
        "goal_type": "daily_minutes",
        "subject": "Circuits",
        "target_value": 30,
    }
    current, target = calculate_goal_progress(database, goal)
    assert current == 10
    assert target == 30


def test_topic_completion_can_be_reopened(tmp_path):
    database = Database(tmp_path / "topics.db")
    store = HistoryStore(database)
    store.set_topic_completed("DSP", "Sampling", True)
    assert get_completed_topics(database).iloc[0]["topic"] == "Sampling"
    store.set_topic_completed("DSP", "Sampling", False)
    assert get_completed_topics(database).empty


def test_history_and_progress_are_isolated_between_student_profiles(tmp_path):
    database = Database(tmp_path / "multi-student.db")
    alice = database.create_student_profile("Alice")
    bob = database.create_student_profile("Bob")
    alice_db = database.for_student(alice["id"])
    bob_db = database.for_student(bob["id"])
    alice_store = HistoryStore(alice_db)
    bob_store = HistoryStore(bob_db)

    alice_store.add_chat("Circuits", "user", "Alice chat")
    alice_store.save_note("Alice note", "Circuits", "private note")
    alice_store.log_activity("note", "Alice activity")
    alice_store.record_learning_activity("study", "Circuits", "Ohm")
    alice_store.record_study_session(
        "Circuits", "Ohm", 600, "2026-01-01T10:00:00", "2026-01-01T10:10:00"
    )
    alice_store.save_quiz_attempt("Circuits", "Ohm", 5, 5)
    alice_store.set_topic_completed("Circuits", "Ohm", True)
    alice_store.set_study_goal("daily_minutes", 30, "Circuits")

    bob_store.add_chat("Circuits", "user", "Bob chat")
    bob_store.save_note("Bob note", "Circuits", "another private note")
    bob_store.log_activity("note", "Bob activity")
    bob_store.record_learning_activity("study", "Circuits", "Ohm")
    bob_store.record_study_session(
        "Circuits", "Ohm", 1200, "2026-01-01T11:00:00", "2026-01-01T11:20:00"
    )
    bob_store.save_quiz_attempt("Circuits", "Ohm", 0, 5)
    bob_store.set_topic_completed("Circuits", "Ohm", False)
    bob_store.set_study_goal("daily_minutes", 60, "Circuits")

    assert [row["content"] for row in alice_store.get_chat()] == ["Alice chat"]
    assert [row["content"] for row in bob_store.get_chat()] == ["Bob chat"]
    assert [row["title"] for row in alice_store.get_notes()] == ["Alice note"]
    assert [row["title"] for row in bob_store.get_notes()] == ["Bob note"]
    assert alice_store.get_activity()[0]["description"] == "Alice activity"
    assert bob_store.get_activity()[0]["description"] == "Bob activity"

    alice_summary = get_learning_summary(alice_db)
    bob_summary = get_learning_summary(bob_db)
    assert alice_summary["study_minutes"] == 10
    assert alice_summary["quizzes_attempted"] == 1
    assert alice_summary["topics_completed"] == 1
    assert bob_summary["study_minutes"] == 20
    assert bob_summary["quizzes_attempted"] == 1
    assert bob_summary["topics_completed"] == 0

    assert get_quiz_trend(alice_db).iloc[0]["accuracy"] == 100
    assert get_quiz_trend(bob_db).iloc[0]["accuracy"] == 0
    assert get_subject_progress(alice_db).iloc[0]["topics_completed"] == 1
    assert get_subject_progress(bob_db).iloc[0]["topics_tracked"] == 1
    assert get_study_time_distribution(alice_db).iloc[0]["minutes"] == 10
    assert get_study_time_distribution(bob_db).iloc[0]["minutes"] == 20
    assert get_completed_topics(alice_db).iloc[0]["topic"] == "Ohm"
    assert get_completed_topics(bob_db).empty
    assert len(get_goals(alice_db)) == len(get_goals(bob_db)) == 1
    assert calculate_goal_progress(
        alice_db, {"goal_type": "daily_minutes", "subject": "Circuits", "target_value": 30}
    ) == (10, 30)
    assert calculate_goal_progress(
        bob_db, {"goal_type": "daily_minutes", "subject": "Circuits", "target_value": 60}
    ) == (20, 60)
    assert get_daily_activity(alice_db, 7)["activity"].sum() == 1
    assert get_daily_activity(bob_db, 7)["activity"].sum() == 1
    assert get_daily_study_time(alice_db, 7)["minutes"].sum() == 10
    assert get_daily_study_time(bob_db, 7)["minutes"].sum() == 20
    assert get_revision_suggestions(alice_db) == []
    assert len(get_revision_suggestions(bob_db)) == 1

    alice_store.clear_chat()
    assert alice_store.get_chat() == []
    assert [row["content"] for row in bob_store.get_chat()] == ["Bob chat"]


def test_same_topic_can_have_independent_completion_per_student(tmp_path):
    database = Database(tmp_path / "independent-topics.db")
    first = database.create_student_profile("First")
    second = database.create_student_profile("Second")
    first_store = HistoryStore(database.for_student(first["id"]))
    second_store = HistoryStore(database.for_student(second["id"]))

    first_store.set_topic_completed("Signals", "Sampling", True)
    second_store.set_topic_completed("Signals", "Sampling", False)
    first_store.set_topic_completed("Signals", "Sampling", False)
    second_store.set_topic_completed("Signals", "Sampling", True)

    assert get_completed_topics(database.for_student(first["id"])).empty
    assert get_completed_topics(database.for_student(second["id"])).iloc[0]["topic"] == "Sampling"


def test_progress_survives_database_reopen_for_each_profile(tmp_path):
    database_path = tmp_path / "restart-progress.db"
    database = Database(database_path)
    student = database.create_student_profile("Persistent Student")
    store = HistoryStore(database.for_student(student["id"]))
    store.record_learning_activity("study_question", "Circuits", "Ohm's law")
    store.record_study_session(
        "Circuits",
        "Ohm's law",
        600,
        f"{date.today().isoformat()}T10:00:00",
        f"{date.today().isoformat()}T10:10:00",
    )
    store.save_quiz_attempt("Circuits", "Ohm's law", 3, 4)
    store.set_topic_completed("Circuits", "Ohm's law", True)

    reopened = Database(database_path).for_student(student["id"])
    summary = get_learning_summary(reopened)

    assert summary["quizzes_attempted"] == 1
    assert summary["average_quiz_score"] == 75.0
    assert get_daily_study_time(reopened, 7)["minutes"].sum() == 10
    assert summary["topics_completed"] == 1
    assert get_daily_activity(reopened, 7)["activity"].sum() == 1
