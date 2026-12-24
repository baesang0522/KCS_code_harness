"""내부 OpenAI 호환 서버에만 연결하는 읽기 전용 모델 어댑터."""

import asyncio
import json
import os
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlsplit

from src.actions import ActionModel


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


def _request(base, endpoint, payload=None):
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
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"LLM 서버 {endpoint} 요청 실패 (HTTP {response.status}). 주소와 인증 설정을 확인해 줘.")
        return json.loads(response.read())
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"LLM 서버에 연결하지 못했어. 주소와 네트워크를 확인해 줘. ({type(error).__name__})") from error
    except ValueError as error:
        raise RuntimeError("서버 응답이 JSON 형식인지 확인해 줘.") from error
    finally:
        client.close()


def list_models(base):
    result = _request(base, "/models")
    try:
        names = [item["id"] for item in result["data"]]
    except (KeyError, TypeError) as error:
        raise RuntimeError("서버의 /v1/models 응답 형식을 확인해 줘.") from error
    if not names or not all(isinstance(name, str) and name.strip() for name in names):
        raise RuntimeError("서버에서 사용할 모델을 찾지 못했어.")
    return names


class ServerModel(ActionModel):
    def __init__(self, base, model):
        self.base = api_base(base)
        self.model = model

    async def _execute(self, prompt, schema):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "kcs_action", "strict": True, "schema": schema},
            },
        }
        result = await asyncio.to_thread(_request, self.base, "/chat/completions", payload)
        try:
            return json.loads(result["choices"][0]["message"]["content"])
        except (KeyError, TypeError, IndexError, ValueError) as error:
            raise RuntimeError("모델 응답을 읽지 못했어. 서버의 JSON Schema 지원을 확인해 줘.") from error
