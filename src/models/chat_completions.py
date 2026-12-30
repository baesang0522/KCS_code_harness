"""OpenAI 호환 Chat Completions 메시지와 KCS 행동 간의 변환."""

import json

from src.models.actions import ModelFormatError, parse_question


ASK_USER = {
    "name": "ask_user",
    "description": "사용자의 추가 정보 없이는 진행할 수 없을 때 질문한다.",
    "parameters": {
        "type": "object",
        "properties": {"question": {"type": "string"}},
        "required": ["question"],
        "additionalProperties": False,
    },
}


def chat_messages(messages):
    history = []
    for message in messages:
        role = message["role"]
        if role == "assistant" and "arguments" in message:
            call = {
                "type": "function", "id": message["tool_call_id"],
                "function": {"name": message["name"], "arguments": message["arguments"]},
            }
            history.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif role == "tool":
            result = message["content"]
            if "warning" in message:
                result = {**result, "warning": message["warning"]}
            history.append({"role": "tool", "tool_call_id": message["tool_call_id"],
                            "content": json.dumps(result, ensure_ascii=False)})
        elif role == "system" and history and history[0]["role"] == "system":
            # 첫 위치에서만 system을 허용하는 템플릿에서도 형식 재시도 지침을 전달한다.
            history[0]["content"] += "\n" + message["content"]
        else:
            history.append(message.copy())
    return history


def parse_action(result, tools):
    try:
        choice = result["choices"][0]
        message = choice["message"]
        if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
            raise ValueError
        finish = choice.get("finish_reason")
        calls = message.get("tool_calls")
        if calls is None or calls == []:
            answer = message.get("content")
            if (finish not in (None, "stop") or not isinstance(answer, str) or not answer.strip()
                    or "<|tool_call>" in answer or message.get("function_call")):
                raise ValueError
            return {"name": "final_answer", "arguments": "{}", "answer": answer}

        if finish not in (None, "tool_calls") or not isinstance(calls, list) or len(calls) != 1:
            raise ModelFormatError("한 번에 도구 하나만 호출하세요.")
        call = calls[0]
        call_id = call["id"]
        name = call["function"]["name"]
        arguments = call["function"]["arguments"]
        if (call["type"] != "function" or not isinstance(call_id, str) or not call_id.strip()
                or name not in [tool["function"]["name"] for tool in tools]
                or not isinstance(arguments, str) or not isinstance(json.loads(arguments), dict)):
            raise ValueError
    except (KeyError, TypeError, IndexError, ValueError, RecursionError) as error:
        raise ModelFormatError("등록된 도구와 JSON 객체 인자를 사용하거나 최종 답변을 작성하세요.") from error
    if name == "ask_user":
        parse_question(arguments)
    return {"name": name, "arguments": arguments, "answer": "", "tool_call_id": call_id}
