"""Excel Harness의 CodexModel을 읽기 전용 도구 선택과 최종 답변에 맞게 이식했다."""

import asyncio
import json
import re
import tempfile
from pathlib import Path

from src.models.actions import ActionModel, ModelConnectionError, ModelFormatError
from src.prompts import CODEX_PREFIX


def cli_failure(stderr):
    # CLI 원문에는 인증정보·입력 데이터가 섞일 수 있어 고정된 분류와 안내만 남긴다.
    diagnostic = stderr.decode("utf-8", errors="replace").lower()
    for reason, pattern, message in (
        ("authentication", r"\b(?:401|403)\b|authentication|unauthorized|unauthenticated|not logged in"
                           r"|invalid[_ ]api[_ ]key|forbidden|permission denied",
         "AI 실행기 인증에 실패했어. 로그인 상태와 사용 권한을 확인해 줘."),
        ("usage_limit", r"quota|usage[_ ]limit",
         "AI 실행기 사용 한도를 초과했어. 사용량과 재개 가능 시간을 확인해 줘."),
        ("configuration", r"\b(?:400|404)\b|invalid (?:url|model)|model_not_found|certificate|unsupported model"
                          r"|nxdomain|name or service not known",
         "AI 실행기 서버 주소·모델·인증서 설정을 확인해 줘."),
        ("connection", r"connection (?:refused|reset|closed)|could not resolve|failed to connect|dns error"
                       r"|temporary failure in name resolution"
                       r"|error sending request|timed? ?out|stream disconnected|rate[_ -]?limit"
                       r"|\b(?:408|429|500|502|503|504)\b",
         "AI 실행기 연결에 실패했어. 네트워크와 서비스 연결 상태를 확인해 줘."),
    ):
        if re.search(pattern, diagnostic):
            return reason, message
    return "execution", "AI 실행기가 요청을 처리하지 못했어. 실행기의 연결·인증·사용 한도를 확인해 줘."


class CodexModel(ActionModel):
    prefix = CODEX_PREFIX

    def __init__(self, model=None, timeout_seconds=120, reasoning_effort=None):
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.reasoning_effort = reasoning_effort

    async def _execute(self, prompt, schema):
        # 요청마다 독립된 임시 폴더를 사용합니다.
        with tempfile.TemporaryDirectory(prefix="kcs-codex-") as directory:
            workdir = Path(directory)
            schema_path = workdir / "schema.json"
            output_path = workdir / "answer.json"

            schema_path.write_text(
                json.dumps(schema),
                encoding="utf-8",
            )

            process = await asyncio.create_subprocess_exec(
                "codex",
                "exec",
                *(["--model", self.model] if self.model else []),
                *(["-c", f'model_reasoning_effort="{self.reasoning_effort}"']
                  if self.reasoning_effort is not None else []),
                "--ignore-user-config",
                "--disable", "shell_tool",
                "--disable", "apps",
                "--disable", "plugins",
                "--disable", "hooks",
                "--disable", "multi_agent",
                "--disable", "browser_use",
                "--disable", "computer_use",
                "-c", 'web_search="disabled"',
                "-c", 'approval_policy="never"',
                "--json",
                "--skip-git-repo-check",
                "--ephemeral",
                "--sandbox", "read-only",
                "--output-schema", str(schema_path),
                "--output-last-message", str(output_path),
                "-",
                cwd=workdir,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                events, stderr = await asyncio.wait_for(
                    process.communicate(prompt.encode("utf-8")),
                    timeout=self.timeout_seconds,
                )
            except (asyncio.TimeoutError, asyncio.CancelledError):
                if process.returncode is None:
                    process.kill()
                await process.communicate()
                raise

            try:
                completed = False
                failure = b""
                for line in events.splitlines():
                    event = json.loads(line)
                    if event["type"] == "turn.completed":
                        completed = True
                        self.usage = event.get("usage")
                    elif event["type"] in ("error", "turn.failed"):
                        failure = line
                    elif event["type"].startswith("item."):
                        kind = event["item"]["type"]
                        if kind not in {"agent_message", "reasoning"}:
                            raise RuntimeError("Codex 자체 도구 사용이 감지되어 응답을 거부했습니다.")
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
                raise RuntimeError("Codex의 실행 기록 형식이 올바르지 않습니다.") from error

            if process.returncode != 0:
                reason, message = cli_failure(stderr + b"\n" + failure)
                if reason == "connection":
                    raise ModelConnectionError(message)
                raise RuntimeError(message)
            if not completed:
                raise RuntimeError("Codex 실행 완료를 확인할 수 없습니다.")

            try:
                return json.loads(output_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError, RecursionError) as error:
                raise ModelFormatError("Codex 응답이 비었거나 JSON 형식이 올바르지 않습니다.") from error
