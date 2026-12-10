import hashlib
import math
import sqlite3
import time
from pathlib import Path
from typing import MutableMapping, Protocol


class GeminiRequestLimiter(Protocol):
    def acquire(self) -> None: ...

    def set_cooldown(self, wait_seconds: float) -> None: ...


class GeminiRequestLimitError(RuntimeError):
    def __init__(self, message: str, wait_seconds: float = 0.0):
        super().__init__(message)
        self.wait_seconds = (
            max(0.0, float(wait_seconds))
            if math.isfinite(float(wait_seconds))
            else 0.0
        )


def countdown_seconds(deadline: float, now: float | None = None) -> int:
    current_time = time.time() if now is None else now
    return max(0, math.ceil(deadline - current_time))


def request_fingerprint(*parts: object) -> str:
    digest = hashlib.sha256()
    for part in parts:
        value = part if isinstance(part, bytes) else repr(part).encode("utf-8")
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    return digest.hexdigest()


def claim_duplicate_request(
    recent_requests: MutableMapping[str, tuple[str, float]],
    action_key: str,
    fingerprint: str,
    now: float,
    duplicate_window_seconds: float,
) -> float | None:
    previous = recent_requests.get(action_key)
    if previous is not None:
        previous_fingerprint, submitted_at = previous
        remaining = duplicate_window_seconds - (now - submitted_at)
        if previous_fingerprint == fingerprint and remaining > 0:
            return remaining

    recent_requests[action_key] = (fingerprint, now)
    return None


class SQLiteGeminiRequestLimiter:
    REQUESTS_PER_MINUTE = 4
    WINDOW_SECONDS = 60.0

    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS gemini_request_rate_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    requested_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_gemini_request_rate_log_time
                    ON gemini_request_rate_log(requested_at);
                CREATE TABLE IF NOT EXISTS gemini_request_cooldown (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    cooldown_until REAL NOT NULL DEFAULT 0
                );
                INSERT OR IGNORE INTO gemini_request_cooldown (id, cooldown_until)
                    VALUES (1, 0);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path, timeout=5.0)
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def acquire(self, now: float | None = None) -> None:
        current_time = time.time() if now is None else float(now)
        conn = self._connect()
        try:
            # Lock before reading the count so concurrent processes reserve serially.
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM gemini_request_rate_log WHERE requested_at <= ?",
                (current_time - self.WINDOW_SECONDS,),
            )
            cooldown = conn.execute(
                "SELECT cooldown_until FROM gemini_request_cooldown WHERE id = 1"
            ).fetchone()[0]
            if cooldown > current_time:
                raise GeminiRequestLimitError(
                    "Gemini has asked this application to pause requests. "
                    "Please wait for the countdown before trying again.",
                    cooldown - current_time,
                )

            count, oldest_request = conn.execute(
                "SELECT COUNT(*), MIN(requested_at) FROM gemini_request_rate_log"
            ).fetchone()
            if count >= self.REQUESTS_PER_MINUTE:
                wait_seconds = max(
                    0.0,
                    self.WINDOW_SECONDS - (current_time - oldest_request),
                )
                raise GeminiRequestLimitError(
                    "The application-wide Gemini limit of 4 requests per minute "
                    "has been reached. Please wait for the countdown before "
                    "trying again.",
                    wait_seconds,
                )

            conn.execute(
                "INSERT INTO gemini_request_rate_log (requested_at) VALUES (?)",
                (current_time,),
            )
            conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def set_cooldown(self, wait_seconds: float, now: float | None = None) -> None:
        wait_seconds = float(wait_seconds)
        if not math.isfinite(wait_seconds) or wait_seconds <= 0:
            return

        current_time = time.time() if now is None else float(now)
        cooldown_until = current_time + wait_seconds
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE gemini_request_cooldown
                SET cooldown_until = MAX(cooldown_until, ?)
                WHERE id = 1
                """,
                (cooldown_until,),
            )
            conn.commit()
