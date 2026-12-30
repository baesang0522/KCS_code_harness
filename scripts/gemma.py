"""macOS 개발용 Gemma 서버. 하네스 프로세스마다 전용 포트를 사용한다."""

import os
import secrets
import shutil
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from src.models.actions import ModelConnectionError
from src.models.server import ServerModel, list_models

MODEL = "gemma-4-12b"
FILENAME = "gemma-4-12b-it-qat-q4_0.gguf"


def model_path():
    folder = Path.home() / "Desktop" / "Gemma4-12B-local"
    if (folder / FILENAME).is_file():
        return folder / FILENAME
    cache = folder / "cache" / "models--google--gemma-4-12B-it-qat-q4_0-gguf"
    ref = cache / "refs" / "main"
    if ref.is_file():
        path = cache / "snapshots" / ref.read_text().strip() / FILENAME
        if path.is_file():
            return path
    raise FileNotFoundError(f"{folder}에서 {FILENAME}을 찾지 못했어.")


def _wait_for_model(process, base):
    deadline = time.monotonic() + 120
    while process.poll() is None:
        if time.monotonic() >= deadline:
            raise TimeoutError("Gemma 서버가 120초 안에 준비되지 않았어.")
        try:
            models = list_models(base)
        except ModelConnectionError:
            time.sleep(0.3)
            continue
        if models != [MODEL]:
            raise RuntimeError("실행한 Gemma 모델을 확인할 수 없어.")
        return
    raise RuntimeError(f"Gemma 로딩 중 llama-server가 종료됐어 (코드 {process.returncode}).")


def _exit(signum, frame):
    raise SystemExit(128 + signum)


@contextmanager
def local_gemma():
    binary = shutil.which("llama-server")
    if not binary:
        raise RuntimeError("llama-server가 필요해. brew install llama.cpp로 설치해 줘.")
    path = model_path()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"
    command = [
        binary, "-m", str(path), "-a", MODEL, "--host", "127.0.0.1", "--port", str(port),
        "--offline", "--no-webui", "--no-mmproj", "-np", "1", "-c", "32768",
        "--reasoning", "off", "--verbosity", "1",
    ]
    # 저장된 외부 서버 인증 키와 llama.cpp의 사용자별 실행 옵션을 물려주지 않는다.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "HF_", "KCS_API_KEY"))}
    env["LLAMA_API_KEY"] = secrets.token_hex(24)
    old_key = os.environ.get("KCS_API_KEY")
    handlers = {sig: signal.signal(sig, _exit) for sig in (signal.SIGTERM, signal.SIGHUP)}
    process = None
    try:
        os.environ["KCS_API_KEY"] = env["LLAMA_API_KEY"]
        print(f"Gemma 12B 로딩 중  {base}", flush=True)
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, env=env)
        _wait_for_model(process, base)
        print("Gemma 12B 준비 완료", flush=True)
        model = ServerModel(base, MODEL)
        model.environment = "local-gemma"
        yield model
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if old_key is None:
            os.environ.pop("KCS_API_KEY", None)
        else:
            os.environ["KCS_API_KEY"] = old_key
