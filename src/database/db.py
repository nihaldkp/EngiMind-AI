import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


_USER_TABLES = (
    "chat_history",
    "notes",
    "quiz_attempts",
    "flashcards",
    "prompt_templates",
    "activity",
    "learning_activity",
    "study_sessions",
    "topic_progress",
    "study_goals",
    "study_materials",
    "xp_events",
    "student_achievements",
)

_SCHEMA_VERSION = "2"


class Database:
    """SQLite database and optional profile-scoped view over the same file."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.student_id: Optional[str] = None
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS student_profiles (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    subject TEXT,
                    role TEXT,
                    content TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    title TEXT,
                    subject TEXT,
                    content TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    subject TEXT,
                    topic TEXT,
                    score INTEGER,
                    total INTEGER,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS flashcards (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    topic TEXT,
                    question TEXT,
                    answer TEXT,
                    status TEXT DEFAULT 'needs_revision',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS prompt_templates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    name TEXT,
                    prompt TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS activity (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    activity_type TEXT,
                    description TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS learning_activity (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    activity_type TEXT NOT NULL,
                    subject TEXT,
                    topic TEXT,
                    minutes INTEGER NOT NULL DEFAULT 0,
                    metadata TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS study_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    subject TEXT,
                    topic TEXT,
                    started_at TEXT,
                    ended_at TEXT,
                    duration_seconds INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS topic_progress (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    subject TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0,
                    completed_at TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(student_id, subject, topic)
                );
                CREATE TABLE IF NOT EXISTS study_goals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    goal_type TEXT NOT NULL,
                    subject TEXT,
                    target_value INTEGER NOT NULL,
                    period_start TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS study_materials (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    material_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL DEFAULT '',
                    file_size INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    extracted_text TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(student_id, material_id)
                );
                CREATE TABLE IF NOT EXISTS xp_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    event_key TEXT NOT NULL,
                    amount INTEGER NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(student_id, event_key)
                );
                CREATE TABLE IF NOT EXISTS student_achievements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT,
                    achievement_key TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    unlocked_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(student_id, achievement_key)
                );
                """
            )
            conn.execute("BEGIN IMMEDIATE")
            for table in _USER_TABLES:
                self._add_student_id_column(conn, table)
            self._migrate_topic_progress(conn)
            conn.execute(
                "INSERT INTO schema_metadata (key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (_SCHEMA_VERSION,),
            )
            conn.commit()

    @staticmethod
    def _add_student_id_column(conn: sqlite3.Connection, table: str) -> None:
        columns = {
            row["name"] for row in conn.execute(f'PRAGMA table_info("{table}")')
        }
        if "student_id" not in columns:
            conn.execute(f'ALTER TABLE "{table}" ADD COLUMN student_id TEXT')

    @staticmethod
    def _migrate_topic_progress(conn: sqlite3.Connection) -> None:
        columns = {
            row["name"] for row in conn.execute('PRAGMA table_info("topic_progress")')
        }
        has_scoped_unique = False
        for index in conn.execute('PRAGMA index_list("topic_progress")'):
            if not index["unique"]:
                continue
            index_columns = [
                row["name"]
                for row in conn.execute(f'PRAGMA index_info("{index["name"]}")')
            ]
            if index_columns == ["student_id", "subject", "topic"]:
                has_scoped_unique = True
                break

        if "student_id" in columns and has_scoped_unique:
            return

        conn.execute(
            """
            CREATE TABLE topic_progress_migrating (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                completed INTEGER NOT NULL DEFAULT 0,
                completed_at TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(student_id, subject, topic)
            )
            """
        )
        student_column = "student_id" if "student_id" in columns else "NULL"
        conn.execute(
            f"""
            INSERT INTO topic_progress_migrating
                (id, student_id, subject, topic, completed, completed_at, created_at)
            SELECT id, {student_column}, subject, topic, completed, completed_at, created_at
            FROM topic_progress
            """
        )
        conn.execute("DROP TABLE topic_progress")
        conn.execute(
            "ALTER TABLE topic_progress_migrating RENAME TO topic_progress"
        )

    def list_student_profiles(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, name, created_at FROM student_profiles "
                "ORDER BY created_at, name COLLATE NOCASE"
            ).fetchall()
        return [dict(row) for row in rows]

    def create_student_profile(self, name: str) -> Dict[str, Any]:
        display_name = " ".join(name.split())
        normalized_name = " ".join(display_name.casefold().split())
        if not normalized_name:
            raise ValueError("A student profile name is required.")

        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT id, name, created_at FROM student_profiles "
                "WHERE normalized_name = ?",
                (normalized_name,),
            ).fetchone()
            if existing is not None:
                return dict(existing)

            is_first_profile = conn.execute(
                "SELECT COUNT(*) FROM student_profiles"
            ).fetchone()[0] == 0
            student_id = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO student_profiles (id, name, normalized_name) "
                "VALUES (?, ?, ?)",
                (student_id, display_name, normalized_name),
            )
            if is_first_profile:
                for table in _USER_TABLES:
                    conn.execute(
                        f'UPDATE "{table}" SET student_id = ? WHERE student_id IS NULL',
                        (student_id,),
                    )
            row = conn.execute(
                "SELECT id, name, created_at FROM student_profiles WHERE id = ?",
                (student_id,),
            ).fetchone()
            return dict(row)

    def for_student(self, student_id: str) -> "Database":
        with self.connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM student_profiles WHERE id = ?", (student_id,)
            ).fetchone()
        if exists is None:
            raise ValueError("Unknown student profile.")

        scoped_database = object.__new__(Database)
        scoped_database.db_path = self.db_path
        scoped_database.student_id = student_id
        return scoped_database

    def upsert_study_material(
        self,
        material_id: str,
        filename: str,
        content_type: str,
        file_size: int,
        extracted_text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        student_id = self._require_student_scope()
        if not material_id.strip():
            raise ValueError("A material ID is required.")
        if file_size < 0:
            raise ValueError("File size cannot be negative.")
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO study_materials
                    (student_id, material_id, filename, content_type, file_size,
                     metadata_json, extracted_text)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id, material_id) DO UPDATE SET
                    filename = excluded.filename,
                    content_type = excluded.content_type,
                    file_size = excluded.file_size,
                    metadata_json = excluded.metadata_json,
                    extracted_text = excluded.extracted_text,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    student_id,
                    material_id,
                    filename,
                    content_type,
                    file_size,
                    metadata_json,
                    extracted_text,
                ),
            )
            row = conn.execute(
                "SELECT * FROM study_materials "
                "WHERE student_id = ? AND material_id = ?",
                (student_id, material_id),
            ).fetchone()
        return self._material_dict(row)

    def get_study_material(self, material_id: str) -> Optional[Dict[str, Any]]:
        student_id = self._require_student_scope()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM study_materials "
                "WHERE student_id = ? AND material_id = ?",
                (student_id, material_id),
            ).fetchone()
        return self._material_dict(row) if row is not None else None

    def list_study_materials(self) -> List[Dict[str, Any]]:
        student_id = self._require_student_scope()
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM study_materials WHERE student_id = ? "
                "ORDER BY created_at DESC, id DESC",
                (student_id,),
            ).fetchall()
        return [self._material_dict(row) for row in rows]

    def delete_study_material(self, material_id: str) -> bool:
        student_id = self._require_student_scope()
        with self.connect() as conn:
            cursor = conn.execute(
                "DELETE FROM study_materials "
                "WHERE student_id = ? AND material_id = ?",
                (student_id, material_id),
            )
        return cursor.rowcount > 0

    def _require_student_scope(self) -> str:
        if self.student_id is None:
            raise ValueError("Study material operations require a student-scoped database.")
        return self.student_id

    @staticmethod
    def _material_dict(row: sqlite3.Row) -> Dict[str, Any]:
        material = dict(row)
        material["metadata"] = json.loads(material.pop("metadata_json"))
        return material
