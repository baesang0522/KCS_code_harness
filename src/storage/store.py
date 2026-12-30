"""대화 하나를 한 프로세스가 사용하고, 상태 전환마다 짧게 커밋한다."""

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from time import monotonic_ns, time_ns
from uuid import UUID

from src.harness import Session, StepState, TurnState
from src.harness.step import FINISHED
from src.local import local_directory
from src.models.actions import ModelFormatError

from . import files
from .errors import StorageError, check
from .restore import restore_session


class Store:
    def __init__(self, directory: Path, project: Path, environment: str, model: str | None):
        self.path = local_directory(directory) / "kcsh" / "sessions.db"
        self.project = project
        self.scope = (os.path.normcase(str(project)), environment)
        self.model = model
        self.db = None
        self.lock = None
        self.failed = False

    def close(self):
        if self.db:
            self.db.close()
            self.db = None
        self.release()

    def release(self):
        if self.lock:
            self.lock.close()
            self.lock = None

    def _claim(self, sid):
        check(isinstance(sid, str) and UUID(sid).hex == sid and self.lock is None)
        self.lock = files.lock_session(self.path.with_name(f"{sid}.lock"))

    def _open(self):
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        files.check_folder(self.path)
        new = not self.path.exists()
        # 목록·선택은 메인 스레드, 이후 쓰기는 단일 이벤트 루프에서만 한다.
        db = sqlite3.connect(self.path, timeout=2, check_same_thread=False)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if new and version == 0 and not db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                for sql in Path(__file__).with_name("schema.sql").read_text(encoding="utf-8").split(";"):
                    if sql.strip():
                        db.execute(sql)
            elif version != 1:
                raise StorageError(f"지원하지 않는 세션 DB 버전입니다. {version}")
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if tables != {"sessions", "turns", "steps", "inputs", "events"}:
                raise StorageError(f"KCS 세션 DB가 아닙니다. {self.path}")
            db.commit()
            try:
                files.hide_storage_folder(self.path.parent)
            except OSError as error:
                logging.getLogger(__name__).warning("저장 폴더 숨김 설정 실패. 저장은 계속합니다. %s (%s)",
                                                    self.path.parent, error)
        except Exception:
            db.close()
            raise
        self.db = db

    @contextmanager
    def _transaction(self):
        if self.failed:
            raise StorageError(f"저장소 오류로 중단했습니다. {self.path}")
        try:
            if self.db is None:
                self._open()
            with self.db:
                yield self.db
        except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError, RecursionError, ModelFormatError) as error:
            raise StorageError(f"세션 DB 처리 실패 ({self.path}): {error}") from error

    def sessions(self):
        files.check_folder(self.path)
        if not self.path.exists():
            return []
        with self._transaction() as db:
            return db.execute("""
                SELECT s.id, s.updated, substr(t.request, 1, 120) AS request, last.number AS turns,
                       (SELECT state FROM steps WHERE turn_id=last.id ORDER BY number DESC LIMIT 1) AS state
                FROM sessions s JOIN turns t ON t.session_id=s.id AND t.number=1
                JOIN turns last ON last.session_id=s.id
                    AND last.number=(SELECT max(number) FROM turns WHERE session_id=s.id)
                WHERE s.project=? AND s.environment=?
                ORDER BY s.updated DESC
            """, self.scope).fetchall()

    def new(self):
        self.release()
        return Session(self.project, self)

    def delete(self, sid):
        with self._transaction() as db:
            self._claim(sid)
            try:
                with db:
                    check(db.execute("DELETE FROM sessions WHERE id=? AND project=? AND environment=?",
                                     (sid, *self.scope)).rowcount == 1)
            finally:
                self.release()

    def save(self, turn, event, step, **details):
        try:
            with self._transaction() as db:
                self._write(db, turn, event, step, details)
        except StorageError:
            # 커밋되지 않은 메모리 상태로 다음 행동을 진행하지 않는다.
            self.failed = True
            raise

    def _write(self, db, turn, event, step, details):
        session = turn.session
        now = time_ns()
        sid = session.id
        if event == "turn_started" and len(session.turns) == 1:
            self._claim(sid)
            db.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (sid, *self.scope, now, now))
        check(self.lock and Path(self.lock.name).stem == sid)
        check(db.execute("UPDATE sessions SET updated=? WHERE id=?", (now, sid)).rowcount == 1)
        end = event == "turn_finished"
        if event == "turn_started":
            db.execute("INSERT INTO turns VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (turn.id, sid, len(session.turns), turn.request, self.model, turn.state,
                        False, None, turn.started, None))
        else:
            check(db.execute("""
                UPDATE turns SET state=?, cancel_requested=?, error=?, ended=?
                WHERE id=? AND session_id=? AND ended IS NULL
            """, (turn.state, turn.cancel_requested, turn.error, now if end else None, turn.id, sid)).rowcount == 1)

        step_id = step.id if step else None
        finished = step and step.state in FINISHED
        encoded = None
        if step:
            encoded = _write_step(db, turn.id, step, now if finished else None)
        if event == "input_received":
            number = db.execute("SELECT coalesce(max(number),0)+1 FROM inputs WHERE turn_id=?", (turn.id,)).fetchone()[0]
            db.execute("INSERT INTO inputs VALUES (?,?,?,?,?,?)",
                       (turn.id, number, step_id, details["kind"], details.pop("text"), now))
            details["number"] = number
        elif event == "model_started":
            details["model"] = self.model
        elif event == "tool_finished":
            check(step and encoded is not None)
            details.update(success=step.state == StepState.COMPLETED, size_bytes=len(encoded.encode()))

        def emit(kind, /, duration_ns=None, **fields):
            db.execute("""
                INSERT INTO events SELECT ?, coalesce(max(number),0)+1, ?, ?, ?, ?, ?, ?
                FROM events WHERE session_id=?
            """, (sid, turn.id, step_id, kind, now, duration_ns, json.dumps(fields, ensure_ascii=False), sid))

        if event not in ("step_finished", "turn_finished"):
            emit(event, **details)
        if end and turn.state == TurnState.CANCELLED and step and step.model_started_ns is not None:
            emit("model_cancelled", monotonic_ns() - step.model_started_ns,
                 attempt=1 + step.format_retries + step.connection_retries)
        if finished:
            reason = "new_input" if step.state == StepState.SUPERSEDED else step.state
            emit("step_finished", max(0, now - step.started), state=step.state, reason=reason)
        if end:
            emit("turn_finished", max(0, now - turn.started), state=turn.state)

    def load(self, sid, *, confirm_cancel=None):
        claimed = False
        try:
            with self._transaction() as db:
                self._claim(sid)
                claimed = True
                session, saved_model = restore_session(db, self, sid)
                if turn := session.active_turn:
                    turn._remember()
                    if turn.cancel_requested:
                        turn.cancel()
                    elif not turn.waiting:
                        turn.fail("도구 결과 미확인" if turn.active_step and turn.active_step.state == StepState.EXECUTING
                                  else "실행 중 프로그램 종료")
                    elif saved_model != self.model:
                        message = (f"대기 요청의 모델({saved_model or '기본 모델'})과 "
                                   f"현재 모델({self.model or '기본 모델'})이 다릅니다.")
                        if not confirm_cancel or not confirm_cancel(message):
                            raise StorageError(f"{message} 요청을 유지했습니다. 기존 모델로 다시 열어 주세요.")
                        turn.cancel()
                    if not session.active_turn:
                        return session
                check(db.execute("UPDATE sessions SET updated=? WHERE id=?", (time_ns(), sid)).rowcount == 1)
                return session
        except BaseException:
            # 커밋 실패나 입력 중단 시에도 이번 복원에서 얻은 잠금만 해제한다.
            if claimed:
                self.release()
            raise


def _write_step(db, turn_id, step, ended):
    name, arguments = step.action or (None, None)
    result = None if name == "ask_user" and step.state == StepState.COMPLETED else step.result
    encoded = json.dumps(result, ensure_ascii=False) if result is not None else None
    check(db.execute("""
        INSERT INTO steps VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(id) DO UPDATE SET state=excluded.state, name=excluded.name,
            arguments=excluded.arguments, result=excluded.result, tool_call_id=excluded.tool_call_id,
            input_count=excluded.input_count, format_retries=excluded.format_retries,
            connection_retries=excluded.connection_retries, feedback=excluded.feedback, ended=excluded.ended
        WHERE steps.ended IS NULL AND steps.turn_id=excluded.turn_id
    """, (step.id, turn_id, step.number, step.state, name, arguments, encoded, step.tool_call_id,
          step.input_count, step.format_retries, step.connection_retries, step.feedback, step.started,
          ended)).rowcount == 1)
    return encoded
