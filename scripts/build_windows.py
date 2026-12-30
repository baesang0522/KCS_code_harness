"""외부 빌드 PC에서 Windows x64용 오프라인 배포본 두 가지를 만든다."""

import argparse
import hashlib
import json
import shutil
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
EMBED = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip"
EMBED_HASH = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"
SOURCES = (
    "__init__.py", "agent.py", "config.py", "local.py", "terminal.py",
    "graph/__init__.py", "graph/builder.py", "graph/messages.py", "graph/routes.py", "graph/state.py",
    "graph/nodes/__init__.py", "graph/nodes/turn.py",
    "harness/__init__.py", "harness/session.py", "harness/step.py",
    "models/__init__.py", "models/actions.py", "models/chat_completions.py", "models/server.py",
    "prompts/__init__.py", "prompts/system.yml", "prompts/actions.yml", "prompts/codex.yml",
    "storage/__init__.py", "storage/errors.py", "storage/files.py", "storage/restore.py",
    "storage/schema.sql", "storage/store.py",
    "tools/__init__.py", "tools/analysis.py", "tools/files.py", "tools/languages.py", "tools/logs.py",
    "tools/paths.py", "tools/registry.py", "tools/structure.py", "tools/symbols.py",
)


def download(url, digest):
    cache = DIST / ".cache"
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        print("다운로드", path.name, flush=True)
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 불일치 {path.name}")
        path.write_bytes(data)
    return path


def windows_wheels():
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    by_name = {pkg["name"]: pkg for pkg in packages}
    needed = {"langgraph", "pydantic", "pyyaml", "tree-sitter", "tree-sitter-java"}
    done = set()
    while needed:
        name = min(needed)
        needed.remove(name)
        pkg = by_name[name]
        for suffix in ("-cp312-cp312-win_amd64.whl", "-cp39-abi3-win_amd64.whl",
                       "-py3-none-any.whl", "-py2.py3-none-any.whl"):
            wheels = [w for w in pkg["wheels"] if w["url"].endswith(suffix)]
            if len(wheels) == 1:
                yield wheels[0]
                break
        else:
            raise ValueError(f"Windows x64 Python 3.12용 wheel을 확인해 줘. {name}")
        done.add(name)
        needed.update(dep["name"] for dep in pkg.get("dependencies", [])
                      if dep["name"] not in done and dep.get("marker") != "sys_platform == 'emscripten'")


def build(server=None):
    DIST.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        app = Path(tmp) / "KCS"
        for name in SOURCES:
            target = app / "src" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "src" / name, target)
        templates = ROOT / "scripts" / "windows"
        shutil.copyfile(ROOT / "scripts" / "launch.py", app / "launch.py")
        guide = (templates / "README.txt").read_text(encoding="utf-8")
        (app / "Start.cmd").write_text((templates / "Start.cmd").read_text(encoding="ascii"),
                                       encoding="ascii", newline="\r\n")
        for name in ("Setup", "Check"):
            (app / f"{name}.cmd").write_text(
                f'@echo off\ncall "%~dp0Start.cmd" --{name.lower()}\nif not errorlevel 1 pause\n',
                encoding="ascii", newline="\r\n",
            )
        if server:
            sys.path.insert(0, str(ROOT))
            from src.models.server import api_base
            (app / "server.json").write_text(json.dumps({"server": api_base(server)}), encoding="utf-8")
        for wheel in windows_wheels():
            path = download(wheel["url"], wheel["hash"].removeprefix("sha256:"))
            with ZipFile(path) as archive:
                # jsonpointer 등의 독립 CLI는 vendor에서 사용하지 않는다.
                members = [name for name in archive.namelist() if ".data/scripts/" not in name]
                if any(".data/" in name for name in members):
                    raise ValueError(f"별도 설치 경로가 필요한 wheel {path.name}")
                archive.extractall(app / "vendor", members)

        for variant in ("existing-python", "embedded"):
            if variant == "embedded":
                with ZipFile(download(EMBED, EMBED_HASH)) as archive:
                    archive.extractall(app / "runtime")
                requirements = (
                    "Python 동봉판 (Embedded)\n"
                    "Python 설치와 가상환경 설정이 필요 없습니다. 동봉한 runtime\\python.exe로 실행합니다."
                )
            else:
                requirements = (
                    "기존 Python용 (Existing Python)\n"
                    "PC에 64비트 Python 3.12와 venv 모듈이 필요합니다. 첫 실행 때 .venv를 자동 생성합니다."
                )
            (app / "README.txt").write_text(
                f"KCS Code Harness · Windows x64 · {requirements}\n\n{guide}",
                encoding="utf-8-sig", newline="\r\n",
            )
            output = shutil.make_archive(str(DIST / f"KCS-win-x64-{variant}"), "zip", tmp, "KCS")
            print("생성 완료", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", help="배포본에 미리 지정할 내부 서버 주소")
    build(parser.parse_args().server)
