"""Read ARGOS v2 JSON exports, never import models or grant evaluation status."""

import hashlib
import json
from pathlib import Path
import re

from .projects import _check_path, _read, _unique
from .registry import Registry


def _digest(value, *, ascii_only=False) -> str:
    # argos_replay._digest uses UTF-8. The nested Q checkpoint digest escapes Unicode.
    data = json.dumps(value, ensure_ascii=ascii_only, allow_nan=False,
                      separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def _check_training(report: dict, checkpoints: dict) -> None:
    seeds = report["seeds"]
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds)
            or len(set(seeds)) != len(seeds) or set(checkpoints) != set(map(str, seeds))
            or [t["seed"] for t in report["training"]] != seeds):
        raise ValueError("Legacy training seed mismatch")
    for row in report["training"]:
        step = checkpoints[str(row["seed"])]
        if step["stats"]["epochs"] != 12 or row["epochs"] != 12:
            raise ValueError("Unsupported legacy training version")
        for key, kind, reference in (("model", "trade", "model_id"), ("risk_model", "risk", "risk_id")):
            model = step[key]
            body = {k: v for k, v in model.items() if k != "digest"}
            if (model["kind"] != kind or model["seed"] != row["seed"]
                    or model["version"] != "argos.q5m.v1" or not model["q"]
                    or model["digest"] != _digest(body, ascii_only=True)
                    or model["digest"] != row[reference]):
                raise ValueError("Legacy checkpoint mismatch")


def _receipt(path: Path) -> dict:
    # The app's Lab.export and argos_lab.py --output have the same wire format.
    archive = json.loads(_read(path, 128 * 1024 * 1024).decode("utf-8-sig"), object_pairs_hook=_unique)
    checksum = archive.pop("checksum")
    report = archive["summary"]
    rid = report["execution_id"]
    if (report["version"] != "argos-lab.v2" or not re.fullmatch("[0-9a-f]{32}", rid)
            or rid != report["run_id"] or checksum != _digest(archive)
            or report["data_digest"] != _digest(archive["dataset"])
            or report["model_digest"] != _digest(archive["checkpoints"])
            or report["universe"] != archive["dataset"]["universe"]
            or not archive["dataset"]["sessions"] or not report["runs"]
            or report["gate"]["promoted"] is not False):
        raise ValueError("Invalid legacy export")
    _check_training(report, archive["checkpoints"])
    fingerprint = _digest(dict(
        version=report["version"], data=report["data_digest"], timing=report["timing"],
        seeds=report["seeds"], epochs=12, initial_cash=report["initial_cash"],
        fee_bps=report["fee_bps"], tax_bps=report["tax_bps"], inputs=archive["inputs"],
        config=archive.get("selection_config"), captures=archive.get("captures")))
    if fingerprint != report["input_fingerprint"]:
        raise ValueError("Legacy input mismatch")
    return {"id": rid, "digest": checksum}


def _verify_receipt(path: Path, expected: dict) -> None:
    if json.loads(_read(path, 256), object_pairs_hook=_unique) != expected:
        raise ValueError("Conflicting legacy execution ID")


def reconcile(workspace: Path, archives: list[Path]) -> list[dict]:
    """Check provenance and ID conflicts. Only anonymous receipts persist.

    This does not retrain legacy policies, judge their performance or establish
    that a supplied export covers all prior trials.
    """
    directory = Path(workspace) / "legacy"
    try:
        if not archives:
            raise ValueError("Missing legacy exports")
        receipts = {}
        for archive in archives:
            receipt = _receipt(Path(archive))
            if receipts.setdefault(receipt["id"], receipt) != receipt:
                raise ValueError("Conflicting legacy exports")

        _check_path(directory, directory=True, create=True)
        if any(run["id"] in receipts for run in Registry(workspace).list()):
            raise ValueError("Legacy ID already registered by Lab")

        # Check the whole batch before writing. Exclusive creation protects
        # prior receipts even if another client reconciles the same ID.
        pending = {}
        for rid, receipt in receipts.items():
            path = directory / (rid + ".json")
            if path.exists():
                _verify_receipt(path, receipt)
            else:
                pending[path] = receipt
        for path, receipt in pending.items():
            try:
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(receipt, stream, sort_keys=True)
            except FileExistsError:
                _verify_receipt(path, receipt)
        return list(receipts.values())
    except (AttributeError, KeyError, OSError, TypeError, ValueError, RecursionError):
        # Neither the input path nor raw legacy payloads belong in Lab logs.
        raise ValueError("Invalid or conflicting ARGOS v2 export or receipt") from None
