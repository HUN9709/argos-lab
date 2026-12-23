"""Parse a small, declarative requirements format without pip or project imports."""
from __future__ import annotations

import keyword
import re
import sys


MAX_BYTES = 16 * 1024
MAX_PACKAGES = 64

# Distribution names use Python package index normalization. Never accept pip
# options, URLs, markers, extra sources, line continuations, ranges, or globs.
_PIN = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)[ \t]*==[ \t]*"
    r"(?P<version>(?:[1-9][0-9]*!)?[0-9]+(?:\.[0-9]+)*"
    r"(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?"
    r"(?:\+[a-z0-9]+(?:\.[a-z0-9]+)*)?)"
    r"(?:[ \t]+#.*)?", re.IGNORECASE | re.ASCII,
)
_ALIASES = {
    "beautifulsoup4": "bs4",
    "opencv-python": "cv2",
    "opencv-python-headless": "cv2",
    "pillow": "PIL",
    "python-dateutil": "dateutil",
    "python-dotenv": "dotenv",
    "pyyaml": "yaml",
    "scikit-image": "skimage",
    "scikit-learn": "sklearn",
    "ta-lib": "talib",
    "umap-learn": "umap",
}
_RESERVED = {name.lower() for name in sys.stdlib_module_names} | {
    "algorithm", "app", "modules", "argos", "argos_research_lab",
    "torch", "pip", "setuptools", "wheel", "pkg_resources", "distutils",
    "sitecustomize", "usercustomize",
}


def import_name(distribution: str) -> str:
    return _ALIASES.get(distribution, distribution.replace("-", "_"))


def parse(raw: bytes) -> list[str]:
    """Return direct pins, retaining their order. The original bytes are hashed separately."""
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("requirements.txt는 16 KiB 이하의 UTF-8 파일이어야 합니다.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("requirements.txt를 UTF-8로 저장하세요.") from None
    if any((ord(c) < 32 and c not in "\r\n\t") or "\u202a" <= c <= "\u202e"
           or "\u2066" <= c <= "\u2069" for c in text):
        raise ValueError("requirements.txt에 사용할 수 없는 제어 문자가 있습니다.")
    result = []
    imports = set()
    for number, line in enumerate(text.replace("\r\n", "\n").split("\n"), 1):
        line = line.strip(" \t")
        if not line or line.startswith("#"):
            continue
        pin = _PIN.fullmatch(line)
        if not pin or len(pin["name"]) > 128 or len(pin["version"]) > 128:
            raise ValueError(f"requirements.txt {number}행에 패키지명==버전 형식으로 입력하세요.")
        name = re.sub(r"[-_.]+", "-", pin["name"]).lower()
        module = import_name(name)
        if (not module.isidentifier() or keyword.iskeyword(module)
                or module.lower() in _RESERVED or name.startswith("argos-")):
            raise ValueError(f"requirements.txt {number}행의 패키지 이름은 사용할 수 없습니다.")
        if module.lower() in imports:
            raise ValueError(f"requirements.txt {number}행에 중복된 패키지나 모듈이 있습니다.")
        if len(result) >= MAX_PACKAGES:
            raise ValueError(f"requirements.txt에는 최대 {MAX_PACKAGES}개 패키지를 지정하세요.")
        imports.add(module.lower())
        result.append(f"{name}=={pin['version'].lower()}")
    return result
