"""Bounded, non-executable policy and checkpoint storage owned by the controller."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from .projects import _check_path

MAX_BYTES = 32 * 1024 * 1024


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def digest(value):
    return sha256(encode(value)).hexdigest()


class Artifacts:
    def __init__(self, workspace):
        self.root = workspace / "artifacts"

    def _path(self, run, kind):
        rid = run["id"]
        if not re.fullmatch("[0-9a-f]{32}", rid) or kind not in ("checkpoint", "policy"):
            raise ValueError("잘못된 저장 경로입니다.")
        _check_path(self.root, directory=True, create=True)
        return self.root / f"{rid}.{kind}.json"

    def save(self, run, kind, payload):
        path = self._path(run, kind)
        data = encode(dict(schema=1, id=run["id"], kind=kind, spec=digest(run["spec"]), payload=payload))
        if len(data) > MAX_BYTES:
            raise ValueError("저장 한도를 초과했습니다.")
        with NamedTemporaryFile(dir=self.root, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(tmp, path)
            finally:
                stream.close()
                tmp.unlink(missing_ok=True)
        return sha256(data).hexdigest()

    def load(self, run, kind):
        path = self._path(run, kind)
        _check_path(path, directory=False)
        with path.open("rb") as source:
            data = source.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or sha256(data).hexdigest() != run["detail"].get(kind):
            raise ValueError("저장 파일의 지문이 일치하지 않습니다.")
        value = json.loads(data)
        result = value.pop("payload")
        if value != dict(schema=1, id=run["id"], kind=kind, spec=digest(run["spec"])):
            raise ValueError("저장 파일의 실행 또는 버전이 다릅니다.")
        return result

    def discard(self, run, kind):
        self._path(run, kind).unlink(missing_ok=True)
