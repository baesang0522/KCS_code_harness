import json


def parse_question(arguments: str) -> str:
    try:
        args = json.loads(arguments)
    except (ValueError, RecursionError) as error:
        raise RuntimeError("모델 질문 형식이 올바르지 않습니다.") from error
    if (not isinstance(args, dict) or set(args) != {"question"}
            or not isinstance(args["question"], str) or not args["question"].strip()):
        raise RuntimeError("모델 질문 형식이 올바르지 않습니다.")
    return args["question"]


class ActionModel:
    """모델별 전송 방식과 무관하게 동일한 도구 호출 규격을 사용한다."""

    prefix = ""

    async def ainvoke(self, messages, tools):
        names = [tool["name"] for tool in tools]
        names.extend(["ask_user", "final_answer"])
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": names},
                "arguments": {"type": "string"},
                "answer": {"type": "string"},
            },
            "required": ["name", "arguments", "answer"],
            "additionalProperties": False,
        }
        instruction = (
            self.prefix + "conversation의 system 지시를 따른다. "
            "조회가 필요하면 tools 중 하나를 선택하고 name과 인자 객체를 JSON 문자열로 직렬화한 arguments를 반환한다. "
            "이때 answer는 빈 문자열이다. 일반 질문이나 기존 근거로 충분한 후속 질문은 첫 행동부터 바로 답할 수 있다. "
            "프로젝트 구현은 최신 근거를 확인하고 변경되었거나 근거가 부족하면 다시 조회한다. "
            '사용자 확인이 필요하면 첫 행동부터 ask_user를 선택할 수 있다. arguments는 {"question":"질문 내용"}을 '
            "JSON 문자열로 직렬화하고 answer는 빈 문자열로 둔다. "
            "답변할 때는 name을 final_answer로, "
            "arguments를 '{}'로 설정하고 answer에 최종 답변을 작성한다.\n"
        )
        payload = {"conversation": messages, "tools": tools}
        result = await self._execute(instruction + json.dumps(payload, ensure_ascii=False), schema)
        if (not isinstance(result, dict) or set(result) != set(schema["required"])
                or not all(isinstance(value, str) for value in result.values())
                or result["name"] not in names):
            raise RuntimeError("모델이 잘못된 응답이나 허용되지 않은 도구를 반환했습니다.")
        if result["name"] == "final_answer":
            if not result["answer"].strip() or result["arguments"].strip() != "{}":
                raise RuntimeError("모델 최종 답변 형식이 올바르지 않습니다.")
        elif result["answer"]:
            raise RuntimeError("도구 호출과 최종 답변을 동시에 처리할 수 없습니다.")
        elif result["name"] == "ask_user":
            parse_question(result["arguments"])
        return result

    async def _execute(self, prompt, schema):
        raise NotImplementedError
