# 모델 연결 자동 재시도 간격(초)
CONNECTION_DELAYS = (1, 2, 4, 8, 16)

# 파일 읽기
MAX_READ_LINES = 200
MAX_RESULT_CHARS = 12_000

# 프로젝트 탐색
EXCLUDED_DIRS = {
    "venv",
    "node_modules",
    "__pycache__",
    "target",
    "build",
}

TEXT_EXTENSIONS = {
    ".java",
    ".py",
    ".xml",
    ".jsp",
    ".sql",
    ".properties",
    ".yaml",
    ".yml",
    ".json",
    ".js",
    ".ts",
    ".html",
    ".css",
    ".toml",
    ".txt",
    ".md",
    ".log",
}

MAX_PAGE_ITEMS = 100
MAX_PREVIEW_CHARS = 240

# 로그 파싱
MAX_LOG_CHARS = 200_000

# 오류 관련 소스 수집
CONTEXT_RADIUS = 20
MAX_CANDIDATES = 5
MAX_SOURCE_CHARS = 24_000
MAX_STRUCTURE_BYTES = 5_000_000

# 파일 확장자별 언어
LANGUAGE_BY_SUFFIX = {
    ".java": "java",
    ".py": "python",
    ".xml": "xml",
    ".jsp": "jsp",
    ".sql": "sql",
    ".properties": "properties",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".js": "javascript",
    ".ts": "typescript",
}
