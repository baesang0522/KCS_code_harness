import json

from src.harness import StepState
from src.models.actions import parse_question
from src.prompts import REPEAT_WARNING, SYSTEM


def _tool_messages(name, arguments, result, tool_call_id):
    call = {"role": "assistant", "name": name, "arguments": arguments}
    response = {"role": "tool", "name": name, "content": result}
    if tool_call_id is not None:
        call["tool_call_id"] = response["tool_call_id"] = tool_call_id
    return call, response


def question_messages(question, reply):
    return (
        {"role": "assistant", "content": question},
        {"role": "user", "content": reply},
    )


def instructions(inputs):
    return [{"role": "user", "content": text} for text in inputs]


def history(session):
    messages = [{"role": "system", "content": SYSTEM}]
    if session.active_turn:
        session.active_turn.reset_repetition()
    for turn in session.turns:
        messages.append({"role": "user", "content": turn.request})
        inputs = turn.inputs
        applied = 0
        for step in turn.steps:
            messages.extend(instructions(inputs[applied:step.input_count]))
            applied = step.input_count
            result = step.result
            if step.action and isinstance(result, dict):
                if turn is session.active_turn:
                    record_tool(messages, turn, *step.action, result, step.tool_call_id)
                else:
                    messages.extend(_tool_messages(*step.action, result, step.tool_call_id))
            elif step.action and step.action[0] == "ask_user" and step.state == StepState.COMPLETED:
                messages.extend(question_messages(parse_question(step.action[1]), result))
        messages.extend(instructions(inputs[applied:]))
        if turn.final_answer is not None:
            messages.append({"role": "assistant", "content": turn.final_answer})
    return messages


def record_tool(messages, turn, name, arguments, result, tool_call_id=None):
    call, response = _tool_messages(name, arguments, result, tool_call_id)
    try:
        args = json.loads(arguments)
    except (ValueError, RecursionError):
        args = arguments
    key = json.dumps([name, args, result], sort_keys=True, ensure_ascii=False)
    if turn.repeated(key):
        response["warning"] = REPEAT_WARNING
    messages.extend([call, response])
