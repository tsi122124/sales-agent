"""SQLite store for one run: what makes repeats safe and lets the agent resume after a crash.

- sessions, events and stops keep the first answer to each start_session, deliver and stop,
  so a retry with the same key gets the same answer and does nothing new.
- the outbox records every world write before it is made (a transactional outbox), so a
  retry replays the stored write with the same idempotency key instead of making a new one.
- run_state is the agent's checkpoint, saved after each step.
- traces record every step: trigger, agent, action and reason.
"""

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    run_id      TEXT PRIMARY KEY,
    args        TEXT NOT NULL,
    answer      TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    event_id    TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    state       TEXT NOT NULL,
    claimed_by  TEXT NOT NULL,
    answer      TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stops (
    stop_id     TEXT PRIMARY KEY,
    reason      TEXT NOT NULL,
    answer      TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outbox (
    key         TEXT PRIMARY KEY,
    event_id    TEXT NOT NULL,
    step        INTEGER NOT NULL,
    tool        TEXT NOT NULL,
    args        TEXT NOT NULL,
    state       TEXT NOT NULL,
    result      TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS run_state (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    state       TEXT NOT NULL,
    version     INTEGER NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pending_events (
    event_id    TEXT PRIMARY KEY,
    args        TEXT NOT NULL,
    attempts    INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id    TEXT NOT NULL,
    kind        TEXT NOT NULL,
    data        TEXT NOT NULL,
    at          TEXT NOT NULL
);
"""

IN_PROGRESS = "in_progress"
DONE = "done"
PENDING = "pending"
FAILED = "failed"
# A deferred event that fails this many retries is left for the owner instead of looping forever.
MAX_PENDING_ATTEMPTS = 3

# Each process gets its own id. An event left "in progress" by a process that crashed carries
# another id, so this process knows nobody is working on it and may take it over.
PROCESS_ID = uuid.uuid4().hex


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class Claim:
    """outcome: new (the caller must do the work), done (answer holds the first answer)
    or busy (another task in this process is working on it now)."""

    outcome: str
    answer: dict[str, Any] | None = None


@dataclass(frozen=True)
class OutboxEntry:
    key: str
    tool: str
    args: dict[str, Any]
    state: str
    result: dict[str, Any] | None


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    # --- start_session -------------------------------------------------------------------

    def record_session(self, run_id: str, args: dict[str, Any], answer: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Store the first answer for run_id. Returns (the stored answer, whether this call created it)."""
        with self._lock:
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO sessions (run_id, args, answer, created_at) VALUES (?, ?, ?, ?)",
                (run_id, json.dumps(args), json.dumps(answer), _now()),
            )
            row = self._db.execute("SELECT answer FROM sessions WHERE run_id = ?", (run_id,)).fetchone()
        return json.loads(row["answer"]), cursor.rowcount == 1

    def get_session_args(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT args FROM sessions WHERE run_id = ?", (run_id,)).fetchone()
        return json.loads(row["args"]) if row else None

    # --- deliver ---------------------------------------------------------------------------

    def claim_event(self, event_id: str, kind: str) -> Claim:
        with self._lock:
            row = self._db.execute(
                "SELECT state, claimed_by, answer FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO events (event_id, kind, state, claimed_by, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (event_id, kind, IN_PROGRESS, PROCESS_ID, _now(), _now()),
                )
                return Claim("new")
            if row["state"] == DONE:
                answer = json.loads(row["answer"])
                if answer.get("status") != "deferred" or not self._take_pending(event_id):
                    return Claim("done", answer)
                # Sim Hours delivers a deferred event again, later in virtual time. Final Run attempt 2 met a
                # 503 window on MW-12's order and answered the redelivery with the stored "deferred", so the
                # order never went in. The work resumes from its checkpoint, and the outbox key, which holds
                # the event id, keeps each write it already made from being made twice.
                self._db.execute(
                    "UPDATE events SET state = ?, claimed_by = ?, updated_at = ? WHERE event_id = ?",
                    (IN_PROGRESS, PROCESS_ID, _now(), event_id),
                )
                return Claim("new")
            if row["claimed_by"] == PROCESS_ID:
                return Claim("busy")
            # Left in progress by a crashed process: take it over. The outbox keeps its writes safe.
            self._db.execute(
                "UPDATE events SET claimed_by = ?, updated_at = ? WHERE event_id = ?", (PROCESS_ID, _now(), event_id)
            )
            return Claim("new")

    def finish_event(self, event_id: str, answer: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE events SET state = ?, answer = ?, updated_at = ? WHERE event_id = ?",
                (DONE, json.dumps(answer), _now(), event_id),
            )

    def release_event(self, event_id: str) -> None:
        """Forget an unfinished claim, so Sim Hours' retry can do the work."""
        with self._lock:
            self._db.execute("DELETE FROM events WHERE event_id = ? AND state = ?", (event_id, IN_PROGRESS))

    def in_flight_events(self) -> list[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT event_id FROM events WHERE state = ? ORDER BY created_at", (IN_PROGRESS,)
            ).fetchall()
        return [row["event_id"] for row in rows]

    # --- deferred events -------------------------------------------------------------------

    def defer_event(self, args: dict[str, Any]) -> None:
        """Keep an event that was answered "deferred", so a later event can finish it."""
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO pending_events (event_id, args, created_at) VALUES (?, ?, ?)",
                (args["event_id"], json.dumps(args), _now()),
            )

    def pending_events(self, max_attempts: int = MAX_PENDING_ATTEMPTS) -> list[dict[str, Any]]:
        """Deferred events still worth retrying, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT args FROM pending_events WHERE attempts < ? ORDER BY created_at", (max_attempts,)
            ).fetchall()
        return [json.loads(row["args"]) for row in rows]

    def _take_pending(self, event_id: str) -> bool:
        """Count one more try of a deferred event that is still kept. The caller holds the lock.
        False when it is finished, closed as stale, or out of tries: then the stored answer stands."""
        cursor = self._db.execute(
            "UPDATE pending_events SET attempts = attempts + 1 WHERE event_id = ? AND attempts < ?",
            (event_id, MAX_PENDING_ATTEMPTS),
        )
        return cursor.rowcount == 1

    def pending_done(self, event_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM pending_events WHERE event_id = ?", (event_id,))

    def pending_failed(self, event_id: str) -> None:
        with self._lock:
            self._db.execute("UPDATE pending_events SET attempts = attempts + 1 WHERE event_id = ?", (event_id,))

    # --- stop ------------------------------------------------------------------------------

    def record_stop(self, stop_id: str, reason: str, answer: dict[str, Any]) -> dict[str, Any]:
        """Store the first answer for stop_id and return the stored answer."""
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO stops (stop_id, reason, answer, created_at) VALUES (?, ?, ?, ?)",
                (stop_id, reason, json.dumps(answer), _now()),
            )
            row = self._db.execute("SELECT answer FROM stops WHERE stop_id = ?", (stop_id,)).fetchone()
        return json.loads(row["answer"])

    def is_stopped(self) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM stops LIMIT 1").fetchone() is not None

    # --- outbox ----------------------------------------------------------------------------

    def outbox_get(self, key: str) -> OutboxEntry | None:
        with self._lock:
            row = self._db.execute("SELECT key, tool, args, state, result FROM outbox WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return OutboxEntry(
            row["key"],
            row["tool"],
            json.loads(row["args"]),
            row["state"],
            json.loads(row["result"]) if row["result"] else None,
        )

    def outbox_add(self, key: str, event_id: str, step: int, tool: str, args: dict[str, Any]) -> OutboxEntry:
        """Record a write before it is made. A key already recorded keeps its first tool and args."""
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO outbox (key, event_id, step, tool, args, state, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (key, event_id, step, tool, json.dumps(args), PENDING, _now(), _now()),
            )
        entry = self.outbox_get(key)
        assert entry is not None
        return entry

    def outbox_retry(self, key: str, args: dict[str, Any]) -> None:
        """Reopen a write the world refused, with corrected arguments. A finished write is never reopened."""
        with self._lock:
            self._db.execute(
                "UPDATE outbox SET args = ?, state = ?, result = NULL, updated_at = ? WHERE key = ? AND state = ?",
                (json.dumps(args), PENDING, _now(), key, FAILED),
            )

    def outbox_finish(self, key: str, state: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE outbox SET state = ?, result = ?, updated_at = ? WHERE key = ?",
                (state, json.dumps(result), _now(), key),
            )

    def open_actions(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM outbox WHERE state = ?", (PENDING,)).fetchone()[0]

    # --- checkpoint ------------------------------------------------------------------------

    def load_state(self) -> tuple[dict[str, Any], int]:
        with self._lock:
            row = self._db.execute("SELECT state, version FROM run_state WHERE id = 1").fetchone()
        return (json.loads(row["state"]), row["version"]) if row else ({}, 0)

    def save_state(self, state: dict[str, Any]) -> int:
        """Save the checkpoint and return its new version number."""
        with self._lock:
            row = self._db.execute("SELECT version FROM run_state WHERE id = 1").fetchone()
            version = (row["version"] if row else 0) + 1
            self._db.execute(
                "INSERT INTO run_state (id, state, version, updated_at) VALUES (1, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET state = excluded.state, version = excluded.version, "
                "updated_at = excluded.updated_at",
                (json.dumps(state), version, _now()),
            )
        return version

    # --- traces ----------------------------------------------------------------------------

    def trace(self, event_id: str, kind: str, **data: Any) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO traces (event_id, kind, data, at) VALUES (?, ?, ?, ?)",
                (event_id, kind, json.dumps(data, default=str), _now()),
            )

    def traces(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT event_id, kind, data, at FROM traces ORDER BY id").fetchall()
        return [{"event_id": r["event_id"], "kind": r["kind"], "at": r["at"], **json.loads(r["data"])} for r in rows]
