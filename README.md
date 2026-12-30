# KCS Code Harness

Java·Python 프로젝트를 읽고 오류 원인 후보를 파일 경로, 함수, 줄 번호와 함께 설명하는 터미널 프로토타입이다.

질문과 도구가 읽은 코드는 선택한 모델 서버로 전송된다. 비밀값을 자동으로 제거하지 않으므로 전송이 허용된 프로젝트만 사용한다.

## macOS 개발·테스트

저장소 루트에서 `./Start.command`를 실행하거나 Finder에서 더블클릭한다. uv와 `llama-server`가 필요하다. 첫 실행 시 uv가 Python 3.12와 의존성을 준비하므로 인터넷 연결이 필요할 수 있다.

```sh
./Start.command          # 바탕화면의 Gemma 4 12B 자동 실행
./Start.command --check  # 모델을 띄우지 않고 실행 환경 점검
./Start.command --setup  # 별도 OpenAI 호환 서버 주소와 모델 저장
./Start.command --server # 저장한 서버로 대화
```

기본 실행은 `~/Desktop/Gemma4-12B-local/`의 `gemma-4-12b-it-qat-q4_0.gguf` 또는 그 폴더 아래 Hugging Face 캐시의 같은 모델을 사용한다. 모델을 자동 다운로드하지 않는다. 로컬 전용 임시 포트에서 컨텍스트 32,768토큰, 동시 요청 1개로 실행한다.

준비 완료 후 프로젝트 폴더를 끌어놓고 Enter를 눌러 [대화](#대화-방법)를 시작한다. `/exit` 또는 Ctrl+C로 종료하면 이번에 시작한 서버도 종료된다. `--server`로 연결한 서버는 종료하지 않는다. 이 모드의 주소와 모델은 `scripts/server.json`에 저장되며 기본 실행은 이 파일을 읽거나 변경하지 않는다.

## 내부망 Windows x64

### 배포본 선택

| `dist/` 안의 ZIP | 사용자 PC 준비 사항 | 첫 실행 |
|---|---|---|
| **`KCS-win-x64-embedded.zip` (권장)** | **Python 설치와 가상환경 불필요** | 동봉한 `runtime\python.exe`로 실행 |
| `KCS-win-x64-existing-python.zip` | 64비트 Python 3.12와 `venv` 모듈 필요 | `KCS\.venv` 자동 생성 |

두 버전 모두 `.cmd`와 `.pyd`가 들어 있다. 동봉판에는 `.exe`와 `.dll`도 들어 있다. 두 버전을 비교할 때는 **각각 다른 빈 폴더**에 푼다. 덮어쓰면 기존 Python용도 남아 있는 `runtime`을 사용할 수 있다.

### 실행

1. 선택한 ZIP을 쓰기 가능한 폴더에 전부 풀고 `KCS\Start.cmd`를 더블클릭한다. 인터넷, pip, Codex 로그인은 필요 없다.
2. 주소를 물어보면 내부 서버 주소를 입력한다. 예를 들어 `https://llm.intra` 또는 `http://llm.intra:8000/v1`을 사용한다. 프로토콜을 생략하면 HTTP로 연결된다. 모델이 여러 개면 번호를 고른다.
3. 표시된 서버를 확인한 뒤 프로젝트 폴더를 창에 끌어놓고 Enter를 누른다. 같은 창에서 [대화](#대화-방법)를 이어간다. 서버와 모델을 변경할 때는 `Setup.cmd`를 실행한다.

### 내부망 테스트

Embedded부터 확인한 뒤 Existing Python에서도 같은 서버·모델·테스트 프로젝트로 점검한다.

- [ ] `Check.cmd`에서 서버 연결 없이 Python·SQLite 버전과 `Java 파서 OK`가 표시된다.
- [ ] `Setup.cmd`에서 서버 주소를 입력하고 모델을 고른다. 모델이 하나면 자동 선택된다.
- [ ] `Start.cmd`에서 저장한 서버와 모델이 표시된다. 테스트 프로젝트를 선택한다.
- [ ] 알고 있는 메서드의 선언 위치를 물어본다. `[KCS]` 도구 호출이 보이고 답변의 파일명·줄 번호가 실제 코드와 일치한다.
- [ ] 같은 창에서 “그 메서드의 인자는?”이라고 물어 앞선 메서드를 가리키는지 확인한다.
- [ ] 다음 요청 실행 중 `/cancel`을 입력한다. 취소 안내 뒤 새 질문에 답하고 취소한 작업의 답변은 출력되지 않는다.
- [ ] `/new`로 이전 문맥을 비우고 `/exit`로 종료한다. 다시 실행하면 `server.json`의 서버와 모델로 연결된다.

서버와 모델은 OpenAI 호환 `GET /v1/models`, `POST /v1/chat/completions`와 네이티브 도구 호출(`tools`, `tool_choice="auto"`, `tool_calls`, `tool_call_id`)을 지원해야 한다. 한 번에 도구 하나를 호출하며 결과는 `tool` 메시지로 전달한다. 인증이 필요하면 HTTPS를 사용하고 실행 환경에 `KCS_API_KEY`를 지정한다. 배포본에는 Codex 어댑터가 없다.

### 외부 빌드 PC

Python 3.12로 `python scripts/build_windows.py`를 실행하면 두 ZIP이 생성된다. `--server https://llm.intra`를 붙이면 주소 입력도 생략한다. 빌드 시 공식 Python 3.12.10 Windows 내장판과 `uv.lock`의 실행 의존성을 받아 SHA-256 검증 후 `dist/.cache`에 보관한다.

빌드 스크립트가 공통 실행기 `scripts/launch.py`와 `scripts/windows/`의 Windows 실행 스크립트 및 안내문을 ZIP에 넣는다. 내부망에는 ZIP만 가져간다.

## 외부 개발용 Codex 실행

아래 명령은 질문, 오류 로그와 조회한 코드를 외부 Codex로 보낸다. 내부망에서는 위 Windows 배포본을 사용한다.

Python 3.12, uv, 로그인된 Codex CLI가 필요하다. 저장소 루트에서 실행한다.

```sh
uv sync --locked
codex login status
uv run kcs-code-harness . "오류 로그에서 관련 함수의 범위를 찾는 과정을 설명해줘"
```

첫 인자는 분석할 프로젝트 폴더다. 터미널에서 질문을 생략하면 대화를 시작한다.

```sh
uv run kcs-code-harness ../my-project
```

질문 인자를 주거나 표준 입력을 연결하면 한 번만 처리한다. 모델이 질문하면 필요한 정보를 포함해 다시 실행한다. 통신 재시도를 소진하면 오류로 종료한다.

```sh
uv run kcs-code-harness ../my-project < error.log
```

PowerShell에서는 `Get-Content -Raw -Encoding UTF8 error.log | uv run kcs-code-harness ..\my-project`로 실행한다. 환경이 준비돼 있으면 `python -m src.main`으로도 같은 인자를 전달할 수 있다.

## 대화 방법

macOS `Start.command`, Windows `Start.cmd`, 외부 Codex CLI의 대화 모드에서 한 줄씩 입력한다. 최종 답변 뒤에는 같은 프로젝트와 대화 이력으로 후속 질문을 받는다. 실행 중 입력은 추가 지시로, 모델이 질문한 뒤의 입력은 그 질문에 대한 답변으로 처리한다.

- `/cancel`로 현재 요청을 취소한다. 취소나 실패 뒤에도 새 요청을 입력할 수 있다.
- 통신 오류로 자동 재시도 5회를 소진하면 `/retry`로 같은 단계에서 다시 시도하거나 `/cancel`로 취소한다. 새 지시를 입력하면 그 내용을 반영해 다시 판단한다.
- `/new`는 현재 요청을 취소하고 같은 프로젝트에서 빈 세션을 시작한다. `/exit`는 대화를 종료한다. 이력은 메모리에만 남는다.

## 동작과 제한

- KCS가 조회 도구 8개만 실행한다. 숨김 경로, 제외 폴더, 링크와 프로젝트 외부 경로는 차단한다. 도구 이름은 표준 오류로, 최종 답변은 표준 출력으로 보낸다.
- 외부 Codex CLI는 모델 호출마다 임시 폴더에서 `codex exec`를 실행한다. 사용자 설정을 불러오지 않으며 모델은 `--model`로 지정할 수 있다. 개발 검증에 사용한 CLI 버전은 0.177.4다.
- 한 번에 요청 하나를 처리한다. 호출별 제한 시간은 120초이며 반복 시 경고만 한다. 취소 후에도 이미 전송된 요청은 서버에서 계속 처리될 수 있다.

## 검증

아래 검사는 외부 모델을 호출하지 않는다.

```sh
uv run python -m unittest discover -s tests -v
uv run python -m src.test
```

[설계와 다음 작업](docs/v0.1-design.md)
