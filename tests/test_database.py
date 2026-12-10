import sqlite3

from src.database.db import Database
from src.database.history import HistoryStore

def test_database_insert_read_delete(tmp_path):
    db = Database(tmp_path / "test.db")
    store = HistoryStore(db)
    store.add_chat("Physics", "user", "What is Ohm's law?")
    rows = store.get_chat()
    assert rows[0]["content"] == "What is Ohm's law?"
    store.clear_chat()
    assert store.get_chat() == []

def test_quiz_attempt_is_stored(tmp_path):
    db = Database(tmp_path / "test.db")
    store = HistoryStore(db)
    store.save_quiz_attempt("Physics", "Circuits", 4, 5)
    with db.connect() as conn:
        row = conn.execute("SELECT score, total FROM quiz_attempts").fetchone()
    assert (row["score"], row["total"]) == (4, 5)

def test_flashcard_status_is_persisted(tmp_path):
    db = Database(tmp_path / "test.db")
    store = HistoryStore(db)
    card = {"question": "Define a signal", "answer": "A function of an independent variable."}
    store.save_flashcards("Signals", [card])
    store.update_flashcard_status("Signals", card["question"], "understood")
    with db.connect() as conn:
        row = conn.execute("SELECT status FROM flashcards").fetchone()
    assert row["status"] == "understood"


def test_latest_flashcard_set_persists_and_is_profile_scoped(tmp_path):
    database_path = tmp_path / "flashcard-profiles.db"
    database = Database(database_path)
    first = database.create_student_profile("First")
    second = database.create_student_profile("Second")
    first_store = HistoryStore(database.for_student(first["id"]))
    second_store = HistoryStore(database.for_student(second["id"]))
    cards = [
        {"question": "Define sampling", "answer": "Converting continuous values."},
        {"question": "State Nyquist", "answer": "Sampling above twice the bandwidth."},
    ]

    first_store.save_flashcards("Signal Processing", cards)
    second_store.save_flashcards(
        "Circuits",
        [{"question": "Define voltage", "answer": "Potential difference."}],
    )

    reopened = HistoryStore(Database(database_path).for_student(first["id"]))
    saved = reopened.get_latest_flashcard_set()
    assert saved["topic"] == "Signal Processing"
    assert [card["question"] for card in saved["cards"]] == [
        "Define sampling",
        "State Nyquist",
    ]
    assert second_store.get_latest_flashcard_set()["topic"] == "Circuits"


def test_profiles_reuse_normalized_names_and_keep_stable_ids(tmp_path):
    db = Database(tmp_path / "profiles.db")

    original = db.create_student_profile("  Avery   Chen ")
    reused = db.create_student_profile("avery\tchen")

    assert reused["id"] == original["id"]
    assert reused["name"] == "Avery Chen"
    assert len(db.list_student_profiles()) == 1
    assert db.for_student(original["id"]).student_id == original["id"]


def test_legacy_rows_are_preserved_and_assigned_once_to_first_profile(tmp_path):
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT, role TEXT,
                content TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, subject TEXT,
                content TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE quiz_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT, topic TEXT,
                score INTEGER, total INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE topic_progress (
                id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT NOT NULL,
                topic TEXT NOT NULL, completed INTEGER NOT NULL DEFAULT 0,
                completed_at TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(subject, topic)
            );
            CREATE TABLE study_goals (
                id INTEGER PRIMARY KEY AUTOINCREMENT, goal_type TEXT NOT NULL,
                subject TEXT, target_value INTEGER NOT NULL, period_start TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO chat_history (id, subject, role, content)
            VALUES (17, 'Physics', 'user', 'legacy chat');
            INSERT INTO notes (id, title, subject, content)
            VALUES (23, 'Legacy note', 'Physics', 'note body');
            INSERT INTO quiz_attempts (id, subject, topic, score, total)
            VALUES (31, 'Physics', 'Waves', 3, 5);
            INSERT INTO topic_progress
                (id, subject, topic, completed, completed_at)
            VALUES (41, 'Physics', 'Waves', 1, '2026-01-02 10:00:00');
            INSERT INTO study_goals (id, goal_type, subject, target_value)
            VALUES (51, 'daily_minutes', 'Physics', 30);
            """
        )

    db = Database(db_path)
    with db.connect() as conn:
        assert conn.execute(
            "SELECT id, content, student_id FROM chat_history"
        ).fetchone()[:] == (17, "legacy chat", None)
        assert conn.execute(
            "SELECT id, content FROM notes"
        ).fetchone()[:] == (23, "note body")
        assert conn.execute(
            "SELECT id, score, total FROM quiz_attempts"
        ).fetchone()[:] == (31, 3, 5)
        topic = conn.execute(
            "SELECT id, subject, topic, completed FROM topic_progress"
        ).fetchone()
        assert tuple(topic) == (41, "Physics", "Waves", 1)

    first = db.create_student_profile("First Student")
    legacy_chat = HistoryStore(db.for_student(first["id"])).get_chat()
    assert legacy_chat[0]["content"] == "legacy chat"
    with db.connect() as conn:
        assert conn.execute(
            "SELECT student_id FROM topic_progress WHERE id = 41"
        ).fetchone()["student_id"] == first["id"]

    HistoryStore(db).add_chat("Physics", "user", "new unscoped admin row")
    db.create_student_profile("Second Student")
    with db.connect() as conn:
        unassigned = conn.execute(
            "SELECT student_id FROM chat_history WHERE content = ?",
            ("new unscoped admin row",),
        ).fetchone()
    assert unassigned["student_id"] is None


def test_study_materials_are_profile_scoped_and_persistent(tmp_path):
    db = Database(tmp_path / "materials.db")
    alice = db.create_student_profile("Alice")
    bob = db.create_student_profile("Bob")
    alice_db = db.for_student(alice["id"])
    bob_db = db.for_student(bob["id"])

    stored = alice_db.upsert_study_material(
        "doc-1",
        "circuits.pdf",
        "application/pdf",
        2048,
        "Ohm's law extracted text",
        {"pages": 3, "source": "upload"},
    )
    assert stored["metadata"] == {"pages": 3, "source": "upload"}
    assert stored["extracted_text"] == "Ohm's law extracted text"

    reopened = Database(tmp_path / "materials.db").for_student(alice["id"])
    persisted = reopened.get_study_material("doc-1")
    assert persisted["filename"] == "circuits.pdf"
    assert persisted["metadata"]["pages"] == 3
    assert bob_db.get_study_material("doc-1") is None
    assert bob_db.list_study_materials() == []

    bob_db.upsert_study_material("doc-1", "other.txt", "text/plain", 5, "other")
    assert bob_db.delete_study_material("doc-1")
    assert reopened.get_study_material("doc-1") is not None
    assert not bob_db.delete_study_material("doc-1")


def test_unscoped_material_operations_are_rejected(tmp_path):
    db = Database(tmp_path / "unscoped-materials.db")
    try:
        db.list_study_materials()
    except ValueError as exc:
        assert "student-scoped" in str(exc)
    else:
        raise AssertionError("Unscoped material listing must be rejected.")


def test_xp_and_achievements_are_idempotent_and_profile_scoped(tmp_path):
    db = Database(tmp_path / "rewards.db")
    alice = db.create_student_profile("Alice")
    bob = db.create_student_profile("Bob")
    alice_store = HistoryStore(db.for_student(alice["id"]))
    bob_store = HistoryStore(db.for_student(bob["id"]))

    assert alice_store.award_xp("quiz:attempt-1", 25, "Passed a quiz")
    assert not alice_store.award_xp("quiz:attempt-1", 25, "duplicate")
    assert bob_store.award_xp("quiz:attempt-1", 25, "Passed a quiz")
    assert alice_store.unlock_achievement("first-quiz", "First Quiz")
    assert not alice_store.unlock_achievement("first-quiz", "Duplicate title")
    assert bob_store.unlock_achievement("first-quiz", "First Quiz")

    assert [item["achievement_key"] for item in alice_store.get_achievements()] == [
        "first-quiz"
    ]
    assert [item["achievement_key"] for item in bob_store.get_achievements()] == [
        "first-quiz"
    ]
    with db.connect() as conn:
        xp_rows = conn.execute(
            "SELECT student_id, event_key, amount FROM xp_events ORDER BY student_id"
        ).fetchall()
        achievement_rows = conn.execute(
            "SELECT student_id, achievement_key FROM student_achievements "
            "ORDER BY student_id"
        ).fetchall()
    assert {
        (row["student_id"], row["event_key"], row["amount"]) for row in xp_rows
    } == {
        (alice["id"], "quiz:attempt-1", 25),
        (bob["id"], "quiz:attempt-1", 25),
    }
    assert {
        (row["student_id"], row["achievement_key"]) for row in achievement_rows
    } == {
        (alice["id"], "first-quiz"),
        (bob["id"], "first-quiz"),
    }
