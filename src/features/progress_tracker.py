from datetime import date, timedelta
from typing import Any, List, Tuple

import pandas as pd


def _scoped_where(
    database: Any, condition: str = "", params: Tuple[Any, ...] = ()
) -> Tuple[str, List[Any]]:
    query = " WHERE " + condition if condition else ""
    query_params = list(params)
    student_id = getattr(database, "student_id", None)
    if student_id is not None:
        query += (" AND " if condition else " WHERE ") + "student_id = ?"
        query_params.append(student_id)
    return query, query_params


def get_learning_summary(database) -> dict:
    sessions_where, sessions_params = _scoped_where(database)
    quiz_where, quiz_params = _scoped_where(database)
    topics_where, topics_params = _scoped_where(database, "completed = 1")
    student_id = getattr(database, "student_id", None)
    if student_id is None:
        activity_where = quiz_activity_where = sessions_activity_where = ""
        topic_where = " WHERE completed = 1 AND completed_at IS NOT NULL"
        dates_params: List[Any] = []
    else:
        activity_where = " WHERE student_id = ?"
        quiz_activity_where = " WHERE student_id = ?"
        sessions_activity_where = " WHERE student_id = ?"
        topic_where = " WHERE completed = 1 AND student_id = ? AND completed_at IS NOT NULL"
        dates_params = [student_id, student_id, student_id, student_id]

    with database.connect() as conn:
        sessions = conn.execute(
            "SELECT COUNT(*) AS count, COALESCE(SUM(duration_seconds), 0) AS seconds "
            "FROM study_sessions" + sessions_where,
            sessions_params,
        ).fetchone()
        quiz = conn.execute(
            "SELECT COUNT(*) AS count, "
            "COALESCE(SUM(score), 0) AS score, "
            "COALESCE(SUM(total), 0) AS total, "
            "COALESCE(AVG(CASE WHEN total > 0 THEN CAST(score AS REAL) / total ELSE 0 END), 0) AS average "
            "FROM quiz_attempts" + quiz_where,
            quiz_params,
        ).fetchone()
        completed_topics = conn.execute(
            "SELECT COUNT(*) AS count FROM topic_progress" + topics_where,
            topics_params,
        ).fetchone()
        activity_dates = conn.execute(
            """
            SELECT substr(created_at, 1, 10) AS day FROM learning_activity{activity_where}
            UNION
            SELECT substr(created_at, 1, 10) AS day FROM quiz_attempts{quiz_activity_where}
            UNION
            SELECT substr(created_at, 1, 10) AS day FROM study_sessions{sessions_activity_where}
            UNION
            SELECT substr(completed_at, 1, 10) AS day
            FROM topic_progress{topic_where}
            """.format(
                activity_where=activity_where,
                quiz_activity_where=quiz_activity_where,
                sessions_activity_where=sessions_activity_where,
                topic_where=topic_where,
            ),
            dates_params,
        ).fetchall()

    quiz_count = quiz["count"]
    quiz_total = quiz["total"]
    average = quiz["average"] if quiz_count else 0.0
    accuracy = (quiz["score"] / quiz_total * 100) if quiz_total else 0.0
    active_days = {
        row["day"] for row in activity_dates
        if row["day"] and row["day"] != "None"
    }
    streak = 0
    cursor = date.today()
    if cursor.isoformat() not in active_days:
        cursor -= timedelta(days=1)
    while cursor.isoformat() in active_days:
        streak += 1
        cursor -= timedelta(days=1)

    return {
        "study_sessions": sessions["count"],
        "study_seconds": sessions["seconds"],
        "study_minutes": round(sessions["seconds"] / 60, 1),
        "quizzes_attempted": quiz_count,
        "average_quiz_score": round(average * 100, 1) if quiz_count else 0.0,
        "quiz_accuracy": round(accuracy, 1),
        "topics_completed": completed_topics["count"],
        "current_streak": streak,
    }


def get_daily_activity(database, days: int = 14) -> pd.DataFrame:
    end = date.today()
    start = end - timedelta(days=days - 1)
    where, params = _scoped_where(
        database, "substr(created_at, 1, 10) >= ?", (start.isoformat(),)
    )
    with database.connect() as conn:
        rows = conn.execute(
            """
            SELECT substr(created_at, 1, 10) AS day,
                   COUNT(*) AS events
            FROM learning_activity
            """ + where + """
            GROUP BY substr(created_at, 1, 10)
            """,
            params,
        ).fetchall()
    counts = {row["day"]: row["events"] for row in rows}
    data = []
    cursor = start
    while cursor <= end:
        data.append({"date": cursor.isoformat(), "activity": counts.get(cursor.isoformat(), 0)})
        cursor += timedelta(days=1)
    return pd.DataFrame(data)


def get_daily_study_time(database, days: int = 14) -> pd.DataFrame:
    end = date.today()
    start = end - timedelta(days=days - 1)
    where, params = _scoped_where(
        database, "substr(created_at, 1, 10) >= ?", (start.isoformat(),)
    )
    with database.connect() as conn:
        rows = conn.execute(
            """
            SELECT substr(created_at, 1, 10) AS day,
                   COALESCE(SUM(duration_seconds), 0) AS seconds
            FROM study_sessions
            """ + where + """
            GROUP BY substr(created_at, 1, 10)
            """,
            params,
        ).fetchall()
    seconds_by_day = {row["day"]: row["seconds"] for row in rows}
    data = []
    cursor = start
    while cursor <= end:
        data.append(
            {
                "date": cursor.isoformat(),
                "minutes": round(seconds_by_day.get(cursor.isoformat(), 0) / 60, 1),
            }
        )
        cursor += timedelta(days=1)
    return pd.DataFrame(data)


def get_quiz_trend(database) -> pd.DataFrame:
    where, params = _scoped_where(database)
    with database.connect() as conn:
        rows = conn.execute(
            """
            SELECT id, subject, topic, score, total, created_at
            FROM quiz_attempts
            """ + where + """
            ORDER BY created_at ASC, id ASC
            """,
            params,
        ).fetchall()
    data = []
    for row in rows:
        total = row["total"]
        data.append({
            "attempt": len(data) + 1,
            "date": str(row["created_at"])[:10],
            "subject": row["subject"] or "General",
            "topic": row["topic"] or "General",
            "accuracy": round(row["score"] / total * 100, 1) if total else 0.0,
        })
    return pd.DataFrame(data)


def get_subject_progress(database) -> pd.DataFrame:
    where, params = _scoped_where(database)
    with database.connect() as conn:
        quiz_rows = conn.execute(
            """
            SELECT subject,
                   COUNT(*) AS attempts,
                   COALESCE(SUM(score), 0) AS score,
                   COALESCE(SUM(total), 0) AS total
            FROM quiz_attempts
            """ + where + """
            GROUP BY subject
            """,
            params,
        ).fetchall()
        topic_rows = conn.execute(
            """
            SELECT subject,
                   SUM(CASE WHEN completed = 1 THEN 1 ELSE 0 END) AS completed,
                   COUNT(*) AS tracked
            FROM topic_progress
            """ + where + """
            GROUP BY subject
            """,
            params,
        ).fetchall()
        session_rows = conn.execute(
            """
            SELECT subject, COALESCE(SUM(duration_seconds), 0) AS seconds
            FROM study_sessions
            """ + where + """
            GROUP BY subject
            """,
            params,
        ).fetchall()

    quiz_by_subject = {(row["subject"] or "General"): row for row in quiz_rows}
    topics_by_subject = {(row["subject"] or "General"): row for row in topic_rows}
    seconds_by_subject = {(row["subject"] or "General"): row["seconds"] for row in session_rows}
    subjects = sorted(set(quiz_by_subject) | set(topics_by_subject) | set(seconds_by_subject))
    data = []
    for subject in subjects:
        subject = subject or "General"
        quiz = quiz_by_subject.get(subject)
        topics = topics_by_subject.get(subject)
        score = quiz["score"] if quiz else 0
        total = quiz["total"] if quiz else 0
        completed = topics["completed"] if topics else 0
        tracked = topics["tracked"] if topics else 0
        data.append({
            "subject": subject,
            "quiz_attempts": quiz["attempts"] if quiz else 0,
            "quiz_accuracy": round(score / total * 100, 1) if total else 0.0,
            "topics_completed": completed,
            "topics_tracked": tracked,
            "topics_remaining": max(0, tracked - completed),
            "topic_completion_percent": (
                round(completed / tracked * 100, 1) if tracked else 0.0
            ),
            "study_minutes": round(seconds_by_subject.get(subject, 0) / 60, 1),
        })
    return pd.DataFrame(data)


def get_study_time_distribution(database) -> pd.DataFrame:
    where, params = _scoped_where(database)
    with database.connect() as conn:
        rows = conn.execute(
            """
            SELECT COALESCE(subject, 'General') AS subject,
                   COALESCE(SUM(duration_seconds), 0) AS seconds
            FROM study_sessions
            """ + where + """
            GROUP BY COALESCE(subject, 'General')
            ORDER BY seconds DESC
            """,
            params,
        ).fetchall()
    return pd.DataFrame([
        {"subject": row["subject"], "minutes": round(row["seconds"] / 60, 1)}
        for row in rows
    ])


def get_completed_topics(database) -> pd.DataFrame:
    where, params = _scoped_where(database, "completed = 1")
    with database.connect() as conn:
        rows = conn.execute(
            """
            SELECT subject, topic, completed_at
            FROM topic_progress
            """ + where + """
            ORDER BY completed_at DESC, id DESC
            """,
            params,
        ).fetchall()
    return pd.DataFrame([
        {"subject": row["subject"], "topic": row["topic"], "completed_at": row["completed_at"]}
        for row in rows
    ])


def get_goals(database) -> pd.DataFrame:
    where, params = _scoped_where(database)
    with database.connect() as conn:
        rows = conn.execute(
            "SELECT id, goal_type, subject, target_value, period_start "
            "FROM study_goals" + where + " ORDER BY id DESC",
            params,
        ).fetchall()
    data = []
    for row in rows:
        data.append({
            "id": row["id"],
            "goal_type": row["goal_type"],
            "subject": row["subject"] or "All subjects",
            "target_value": row["target_value"],
            "period_start": row["period_start"] or "",
        })
    return pd.DataFrame(data)


def calculate_goal_progress(database, goal: dict) -> tuple[int, int]:
    goal_type = goal["goal_type"]
    target = goal["target_value"]
    subject = goal["subject"]
    with database.connect() as conn:
        if goal_type == "daily_minutes":
            today = date.today().isoformat()
            condition = "substr(created_at, 1, 10) = ?"
            params: List[Any] = [today]
            if subject != "All subjects":
                condition += " AND subject = ?"
                params.append(subject)
            where, query_params = _scoped_where(database, condition, tuple(params))
            seconds = conn.execute(
                "SELECT COALESCE(SUM(duration_seconds), 0) FROM study_sessions" + where,
                query_params,
            ).fetchone()[0]
            return round(seconds / 60), target
        if goal_type == "weekly_minutes":
            start = (date.today() - timedelta(days=6)).isoformat()
            condition = "substr(created_at, 1, 10) >= ?"
            params = [start]
            if subject != "All subjects":
                condition += " AND subject = ?"
                params.append(subject)
            where, query_params = _scoped_where(database, condition, tuple(params))
            seconds = conn.execute(
                "SELECT COALESCE(SUM(duration_seconds), 0) FROM study_sessions" + where,
                query_params,
            ).fetchone()[0]
            return round(seconds / 60), target
        condition = "completed = 1"
        params = []
        if subject != "All subjects":
            condition += " AND subject = ?"
            params.append(subject)
        where, query_params = _scoped_where(database, condition, tuple(params))
        completed = conn.execute(
            "SELECT COUNT(*) FROM topic_progress" + where,
            query_params,
        ).fetchone()[0]
        return completed, target


def get_revision_suggestions(database) -> List[str]:
    subject_frame = get_subject_progress(database)
    if subject_frame.empty:
        return []
    suggestions = []
    for row in subject_frame.itertuples(index=False):
        if int(row.quiz_attempts) > 0 and float(row.quiz_accuracy) < 70.0:
            suggestions.append(
                f"Review {row.subject}: recorded quiz accuracy is {row.quiz_accuracy:.1f}%."
            )
    if not suggestions:
        where, params = _scoped_where(database, "total > 0")
        with database.connect() as conn:
            weak_topics = conn.execute(
                """
                SELECT subject, topic, AVG(CAST(score AS REAL) / CAST(total AS REAL)) * 100 AS accuracy
                FROM quiz_attempts
                """ + where + """
                GROUP BY subject, topic
                HAVING AVG(CAST(score AS REAL) / CAST(total AS REAL)) * 100 < 70
                ORDER BY accuracy ASC
                LIMIT 5
                """,
                params,
            ).fetchall()
        for row in weak_topics:
            suggestions.append(
                f"Review {row['subject']} — {row['topic']}: "
                f"{row['accuracy']:.1f}% average accuracy."
            )
    return suggestions
