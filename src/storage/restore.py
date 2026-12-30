"""SQLite 기록의 무결성을 검증하고 하네스의 대화 상태를 복원한다."""

import json

from src.config import CONNECTION_DELAYS
from src.harness import Session, Step, StepState, Turn, TurnState
from src.harness.step import FINISHED
from src.models.actions import parse_question

from .errors import check


def _uint(value):
    return type(value) is int and value >= 0


def restore_session(db, store, sid):
    header = db.execute("SELECT created, updated FROM sessions WHERE id=? AND project=? AND environment=?",
                        (sid, *store.scope)).fetchone()
    check(header and all(map(_uint, header)))
    session = Session(store.project, store)
    session.id = sid
    saved_model = None
    for row in db.execute("SELECT * FROM turns WHERE session_id=? ORDER BY number", (sid,)):
        check(not session.active_turn and row["number"] == len(session.turns) + 1)
        turn = _restore_turn(db, session, row)
        session._turns.append(turn)
        saved_model = row["model"]
    check(session.turns)
    _check_events(db, session)
    return session, saved_model


def _check_events(db, session):
    events = db.execute("""
        SELECT e.number, e.event, e.recorded, e.duration_ns, e.turn_id, e.step_id, t.session_id, s.turn_id AS owner
        FROM events e LEFT JOIN turns t ON t.id=e.turn_id LEFT JOIN steps s ON s.id=e.step_id
        WHERE e.session_id=? ORDER BY e.number
    """, (session.id,))
    last = None
    for index, last in enumerate(events, 1):
        check(last["number"] == index and last["session_id"] == session.id)
        check(last["step_id"] is None or last["owner"] == last["turn_id"])
        check(_uint(last["recorded"]) and (last["duration_ns"] is None or _uint(last["duration_ns"])))
    turn = session.turns[-1]
    check(last and last["turn_id"] == turn.id)
    if not session.active_turn:
        check(last["event"] == "turn_finished")
    elif turn.cancel_requested:
        check(last["event"] == "cancel_requested")
    elif turn.waiting:
        check(last["event"] == turn.waiting and last["step_id"] == turn.active_step.id)
    else:
        check(last["event"] not in ("waiting_user", "waiting_connection", "cancel_requested", "turn_finished"))


def _restore_turn(db, session, row):
    turn = Turn(row["request"], session)
    turn.id, turn.started = row["id"], row["started"]
    turn._state = TurnState(row["state"])
    check(row["cancel_requested"] in (0, 1))
    turn._cancel_requested = bool(row["cancel_requested"])
    turn._error = row["error"]
    check(isinstance(turn.request, str) and turn.request.strip())
    check(_uint(turn.started) and (row["ended"] is None or _uint(row["ended"])))
    check(row["model"] is None or isinstance(row["model"], str))
    active = turn.state in (TurnState.PENDING, TurnState.RUNNING)
    check(active == (row["ended"] is None))
    answers = _restore_inputs(db, turn)
    applied = 0
    final = False
    for data in db.execute("SELECT * FROM steps WHERE turn_id=? ORDER BY number", (turn.id,)):
        check(not final and not turn.active_step and data["number"] == len(turn.steps) + 1)
        step = _restore_step(turn, data, answers, applied)
        applied = step.input_count
        final = step.state == StepState.COMPLETED and data["name"] == "final_answer"
        turn._steps.append(step)
    check(not answers and (active or not turn.active_step))
    if turn.waiting:
        check(applied == len(turn._inputs) and turn.state == TurnState.RUNNING)
    check(final == (turn.state == TurnState.COMPLETED))
    check(turn.state != TurnState.PENDING or not turn.steps)
    check(not turn.cancel_requested or active or turn.state == TurnState.CANCELLED)
    return turn


def _restore_inputs(db, turn):
    answers = {}
    inputs = db.execute("""
        SELECT i.*, s.turn_id AS owner FROM inputs i LEFT JOIN steps s ON i.step_id=s.id
        WHERE i.turn_id=? ORDER BY i.number
    """, (turn.id,))
    for index, item in enumerate(inputs, 1):
        check(_uint(item["received"]))
        check(item["number"] == index and isinstance(item["text"], str) and item["text"].strip())
        check(item["step_id"] is None or item["owner"] == turn.id)
        if item["kind"] == "answer":
            check(item["step_id"] and item["step_id"] not in answers)
            answers[item["step_id"]] = item["text"]
        else:
            check(item["kind"] == "instruction")
            turn._inputs.append(item["text"])
    return answers


def _restore_step(turn, data, answers, applied):
    step = Step(turn, data["number"])
    step.id, step.started = data["id"], data["started"]
    check(_uint(step.started) and (data["ended"] is None or _uint(data["ended"])))
    step._state = StepState(data["state"])
    check((step.state in FINISHED) == (data["ended"] is not None))
    check(step.state != StepState.WAITING_APPROVAL)
    step.input_count = data["input_count"]
    check(_uint(step.input_count) and applied <= step.input_count <= len(turn._inputs))
    step.format_retries, step.connection_retries = data["format_retries"], data["connection_retries"]
    check(_uint(step.format_retries) and step.format_retries <= 2 and _uint(step.connection_retries))
    step.feedback = data["feedback"]
    step.tool_call_id = data["tool_call_id"]
    if data["name"]:
        check(isinstance(data["arguments"], str))
        step._action = (data["name"], data["arguments"])
    if data["result"] is not None:
        step._result = json.loads(data["result"])
    if isinstance(step._result, dict):
        check(step.action and step.state in (StepState.COMPLETED, StepState.FAILED))
        check(data["name"] not in ("ask_user", "final_answer"))
        environment = turn.session.store.scope[1]
        if environment.startswith(("http://", "https://")) or environment == "local-gemma":
            check(isinstance(step.tool_call_id, str) and step.tool_call_id.strip())
    if data["name"] == "ask_user":
        parse_question(data["arguments"])
        if step.state == StepState.COMPLETED:
            check(step.id in answers)
            step._result = answers.pop(step.id)
    if step.state == StepState.WAITING_USER:
        check(data["name"] == "ask_user")
    if step.state == StepState.WAITING_CONNECTION:
        check(step.connection_retries >= len(CONNECTION_DELAYS))
        check(not step.action and (step.feedback is None or isinstance(step.feedback, str)))
    if step.state == StepState.COMPLETED:
        expected = str if data["name"] in ("final_answer", "ask_user") else dict
        check(step.action and isinstance(step._result, expected))
    if step.state not in FINISHED:
        check(step._result is None)
    return step
