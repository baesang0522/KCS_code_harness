"""내부 OpenAI 호환 서버에만 연결하는 읽기 전용 모델 어댑터."""

import asyncio
import errno
import json
import os
import socket
import ssl
from concurrent.futures import Future
from contextlib import suppress
from http.client import HTTPConnection, HTTPException, HTTPSConnection, IncompleteRead
from urllib.parse import urlsplit

from src.models.actions import ActionModel, ModelConnectionError, ModelFormatError, parse_question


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


def api_base(address: str) -> str:
    address = address.strip()
    if "://" not in address:
        address = "http://" + address
    parts = urlsplit(address)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
            or parts.query or parts.fragment or "\\" in address or any(c.isspace() for c in address)
            or parts.port == 0):
        raise ValueError("서버 주소를 확인해 줘. 예시 http://llm.intra:8000")
    address = address.rstrip("/")
    return address if address.endswith("/v1") else address + "/v1"


def _request(base, endpoint, payload=None, *, connected=None):
    # 리다이렉트나 환경 프록시를 거치지 않고 지정한 서버에만 보낸다.
    url = urlsplit(base)
    connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
    client = connection(url.hostname, url.port, timeout=10 if payload is None else 120)
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("KCS_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    try:
        client.request("GET" if body is None else "POST", url.path + endpoint, body, headers)
        if connected is not None:
            connected.set_result(client.sock)
        response = client.getresponse()
        if response.status == 429:
            try:
                error = json.loads(response.read())["error"]
            except (ValueError, TypeError, KeyError, RecursionError):
                error = None
            if isinstance(error, dict) and "insufficient_quota" in (error.get("code"), error.get("type")):
                raise RuntimeError("LLM 서버 사용 한도를 초과했어. 사용량과 재개 가능 시간을 확인해 줘.")
        if response.status in (408, 429, 500, 502, 503, 504):
            raise ModelConnectionError(f"LLM 서버 {endpoint} 일시적 요청 실패 (HTTP {response.status}).")
        if response.status != 200:
            raise RuntimeError(f"LLM 서버 {endpoint} 요청 실패 (HTTP {response.status}). 주소와 인증 설정을 확인해 줘.")
        body = response.read()
    except (OSError, HTTPException) as error:
        message = f"LLM 서버에 연결하지 못했어. 주소와 네트워크를 확인해 줘. ({type(error).__name__})"
        if (isinstance(error, (ConnectionError, TimeoutError, IncompleteRead, ssl.SSLEOFError))
                or isinstance(error, socket.gaierror) and error.errno == socket.EAI_AGAIN
                or isinstance(error, OSError) and error.errno in (errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH)):
            raise ModelConnectionError(message) from error
        raise RuntimeError(message) from error
    finally:
        client.close()
    try:
        return json.loads(body)
    except (ValueError, RecursionError) as error:
        raise ModelFormatError("서버 응답이 비었거나 JSON 형식이 올바르지 않습니다.") from error


def list_models(base):
    result = _request(base, "/models")
    try:
        names = [item["id"] for item in result["data"]]
    except (KeyError, TypeError) as error:
        raise RuntimeError("서버의 /v1/models 응답 형식을 확인해 줘.") from error
    if not names or not all(isinstance(name, str) and name.strip() for name in names):
        raise RuntimeError("서버에서 사용할 모델을 찾지 못했어.")
    return names


def _stop_waiting(connected):
    with suppress(OSError):
        connected.result().shutdown(socket.SHUT_RDWR)


def _chat_messages(messages):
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


def _parse_action(result, tools):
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


class ServerModel(ActionModel):
    def __init__(self, base, model):
        self.base = api_base(base)
        self.model = model

    async def ainvoke(self, messages, tools):
        functions = [{"type": "function", "function": tool} for tool in [*tools, ASK_USER]]
        return await self._execute(_chat_messages(messages), functions)

    async def _execute(self, messages, tools):
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
        }
        connected = Future()
        try:
            result = await asyncio.to_thread(_request, self.base, "/chat/completions", payload, connected=connected)
        except asyncio.CancelledError:
            # 전송 직전에 취소돼도 워커가 응답 대기에 남지 않게 한다.
            connected.add_done_callback(_stop_waiting)
            raise
        return _parse_action(result, tools)
