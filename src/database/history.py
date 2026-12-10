from typing import Any, Dict, List, Optional, Tuple


class HistoryStore:
    def __init__(self, database):
        self.db = database

    def _scope(self) -> Tuple[str, List[Any]]:
        student_id = getattr(self.db, "student_id", None)
        if student_id is None:
            return "", []
        return " WHERE student_id = ?", [student_id]

    def _student_value(self):
        return getattr(self.db, "student_id", None)

    def add_chat(self, subject: str, role: str, content: str) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO chat_history (student_id, subject, role, content) "
                "VALUES (?, ?, ?, ?)",
                (self._student_value(), subject, role, content),
            )

    def get_chat(self, limit: int = 50) -> List[Dict[str, Any]]:
        where, params = self._scope()
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT subject, role, content, created_at FROM chat_history"
                + where
                + " ORDER BY id DESC LIMIT ?",
                params + [limit],
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def clear_chat(self) -> None:
        where, params = self._scope()
        with self.db.connect() as conn:
            conn.execute("DELETE FROM chat_history" + where, params)

    def save_note(self, title: str, subject: str, content: str) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO notes (student_id, title, subject, content) "
                "VALUES (?, ?, ?, ?)",
                (self._student_value(), title, subject, content),
            )

    def get_notes(self, limit: int = 20) -> List[Dict[str, Any]]:
        where, params = self._scope()
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM notes"
                + where
                + " ORDER BY id DESC LIMIT ?",
                params + [limit],
            ).fetchall()
        return [dict(row) for row in rows]

    def save_quiz_attempt(
        self, subject: str, topic: str, score: int, total: int
    ) -> int:
        with self.db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO quiz_attempts "
                "(student_id, subject, topic, score, total) VALUES (?, ?, ?, ?, ?)",
                (self._student_value(), subject, topic, score, total),
            )
            return int(cursor.lastrowid)

    def get_activity(self, limit: int = 10) -> List[Dict[str, Any]]:
        where, params = self._scope()
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM activity"
                + where
                + " ORDER BY id DESC LIMIT ?",
                params + [limit],
            ).fetchall()
        return [dict(row) for row in rows]

    def log_activity(self, activity_type: str, description: str) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO activity "
                "(student_id, activity_type, description) VALUES (?, ?, ?)",
                (self._student_value(), activity_type, description),
            )

    def save_flashcards(self, topic: str, cards: List[Dict[str, str]]) -> None:
        with self.db.connect() as conn:
            conn.executemany(
                "INSERT INTO flashcards (student_id, topic, question, answer) "
                "VALUES (?, ?, ?, ?)",
                [
                    (self._student_value(), topic, card["question"], card["answer"])
                    for card in cards
                ],
            )

    def get_latest_flashcard_set(self, limit: int = 50) -> Dict[str, Any]:
        where, params = self._scope()
        student_id = self._student_value()
        with self.db.connect() as conn:
            latest = conn.execute(
                "SELECT topic FROM flashcards" + where + " ORDER BY id DESC LIMIT 1",
                params,
            ).fetchone()
            if latest is None:
                return {"topic": "", "cards": []}

            query = (
                "SELECT id, question, answer, status FROM flashcards WHERE topic = ?"
            )
            query_params: List[Any] = [latest["topic"]]
            if student_id is not None:
                query += " AND student_id = ?"
                query_params.append(student_id)
            rows = conn.execute(
                query + " ORDER BY id DESC LIMIT ?",
                query_params + [max(1, int(limit))],
            ).fetchall()
        return {
            "topic": latest["topic"] or "",
            "cards": [dict(row) for row in reversed(rows)],
        }

    def update_flashcard_status(
        self, topic: str, question: str, status: str
    ) -> Optional[int]:
        if status not in {"understood", "needs_revision"}:
            raise ValueError("Unsupported flashcard status.")
        student_id = self._student_value()
        with self.db.connect() as conn:
            query = (
                "SELECT id FROM flashcards WHERE topic = ? AND question = ?"
            )
            params: List[Any] = [topic, question]
            if student_id is not None:
                query += " AND student_id = ?"
                params.append(student_id)
            row = conn.execute(query + " ORDER BY id DESC LIMIT 1", params).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE flashcards SET status = ? WHERE id = ?",
                (status, row["id"]),
            )
            return int(row["id"])

    def record_learning_activity(
        self,
        activity_type: str,
        subject: str = "",
        topic: str = "",
        minutes: int = 0,
        metadata: str = "",
    ) -> int:
        with self.db.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO learning_activity "
                "(student_id, activity_type, subject, topic, minutes, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    self._student_value(),
                    activity_type,
                    subject,
                    topic,
                    max(0, int(minutes)),
                    metadata,
                ),
            )
            return int(cursor.lastrowid)

    def record_study_session(
        self,
        subject: str,
        topic: str,
        duration_seconds: int,
        started_at: str,
        ended_at: str,
    ) -> None:
        duration_seconds = max(0, int(duration_seconds))
        if duration_seconds <= 0:
            return
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO study_sessions "
                "(student_id, subject, topic, started_at, ended_at, duration_seconds) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    self._student_value(),
                    subject,
                    topic,
                    started_at,
                    ended_at,
                    duration_seconds,
                ),
            )

    def set_topic_completed(
        self, subject: str, topic: str, completed: bool
    ) -> None:
        subject = subject.strip()
        topic = topic.strip()
        if not subject or not topic:
            raise ValueError("Subject and topic are required.")
        student_id = self._student_value()
        is_completed = 1 if completed else 0
        with self.db.connect() as conn:
            if student_id is None:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT id FROM topic_progress "
                    "WHERE student_id IS NULL AND subject = ? AND topic = ?",
                    (subject, topic),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        "INSERT INTO topic_progress "
                        "(student_id, subject, topic, completed, completed_at) "
                        "VALUES (NULL, ?, ?, ?, CASE WHEN ? = 1 "
                        "THEN CURRENT_TIMESTAMP ELSE NULL END)",
                        (subject, topic, is_completed, is_completed),
                    )
                else:
                    conn.execute(
                        "UPDATE topic_progress SET completed = ?, "
                        "completed_at = CASE WHEN ? = 1 "
                        "THEN COALESCE(completed_at, CURRENT_TIMESTAMP) ELSE NULL END "
                        "WHERE id = ?",
                        (is_completed, is_completed, existing["id"]),
                    )
                return

            conn.execute(
                "INSERT INTO topic_progress "
                "(student_id, subject, topic, completed, completed_at) "
                "VALUES (?, ?, ?, ?, CASE WHEN ? = 1 THEN CURRENT_TIMESTAMP ELSE NULL END) "
                "ON CONFLICT(student_id, subject, topic) DO UPDATE SET "
                "completed = excluded.completed, "
                "completed_at = CASE WHEN excluded.completed = 1 "
                "THEN COALESCE(topic_progress.completed_at, CURRENT_TIMESTAMP) ELSE NULL END",
                (student_id, subject, topic, is_completed, is_completed),
            )

    def set_study_goal(
        self,
        goal_type: str,
        target_value: int,
        subject: str = "",
        period_start: str = "",
    ) -> None:
        if goal_type not in {"daily_minutes", "weekly_minutes", "subject_topics"}:
            raise ValueError("Unsupported study goal.")
        target_value = max(1, int(target_value))
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO study_goals "
                "(student_id, goal_type, subject, target_value, period_start) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    self._student_value(),
                    goal_type,
                    subject,
                    target_value,
                    period_start,
                ),
            )

    def award_xp(
        self, event_key: str, amount: int, description: str = ""
    ) -> bool:
        event_key = event_key.strip()
        amount = int(amount)
        if not event_key:
            raise ValueError("An XP event key is required.")
        if amount <= 0:
            raise ValueError("XP amount must be positive.")
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT 1 FROM xp_events "
                "WHERE student_id IS ? AND event_key = ?",
                (self._student_value(), event_key),
            ).fetchone()
            if existing is not None:
                return False
            conn.execute(
                "INSERT INTO xp_events "
                "(student_id, event_key, amount, description) VALUES (?, ?, ?, ?)",
                (self._student_value(), event_key, amount, description),
            )
            return True

    def unlock_achievement(
        self,
        achievement_key: str,
        name: str,
        description: str = "",
    ) -> bool:
        achievement_key = achievement_key.strip()
        if not achievement_key:
            raise ValueError("An achievement key is required.")
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT 1 FROM student_achievements "
                "WHERE student_id IS ? AND achievement_key = ?",
                (self._student_value(), achievement_key),
            ).fetchone()
            if existing is not None:
                return False
            conn.execute(
                "INSERT INTO student_achievements "
                "(student_id, achievement_key, name, description) "
                "VALUES (?, ?, ?, ?)",
                (
                    self._student_value(),
                    achievement_key,
                    name,
                    description,
                ),
            )
            return True

    def get_achievements(self) -> List[Dict[str, Any]]:
        where, params = self._scope()
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT achievement_key, name, description, unlocked_at "
                "FROM student_achievements"
                + where
                + " ORDER BY unlocked_at, id",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def get_xp_total(self) -> int:
        where, params = self._scope()
        with self.db.connect() as conn:
            total = conn.execute(
                "SELECT COALESCE(SUM(amount), 0) FROM xp_events" + where,
                params,
            ).fetchone()[0]
        return int(total)
