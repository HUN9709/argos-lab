"""Minimal v2 control data. No weights, exports or operational DB fixtures."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from argos_research_lab.legacy import reconcile
from argos_research_lab.registry import Registry


def digest(data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def example(rid):
    def model(kind):
        item = dict(seed=7, version="argos.q5m.v1", kind=kind, q={"test": 1})
        return dict(item, digest=digest(item))

    trade, risk = model("trade"), model("risk")
    checkpoints = {"7": dict(model=trade, risk_model=risk, stats={"epochs": 12})}
    dataset = dict(universe={"000001": "합성"}, sessions=[{"day": "test"}])
    timing = dict(wait_ms=0, compute_ms=0, submit_ms=0, cutoff_seq=None)
    inputs = {"1": ["000001"]}
    base = dict(version="argos-lab.v2", timing=timing, seeds=[7], initial_cash=100, fee_bps=10, tax_bps=20)
    fingerprint = digest(dict(base, data=digest(dataset), epochs=12, inputs=inputs, config=None, captures=None))
    report = dict(base, execution_id=rid, run_id=rid, data_digest=digest(dataset), input_fingerprint=fingerprint,
                  model_digest=digest(checkpoints), universe=dataset["universe"], runs=[{"case": 1}],
                  training=[dict(seed=7, model_id=trade["digest"], risk_id=risk["digest"], epochs=12)],
                  gate={"promoted": False})
    return dict(summary=report, dataset=dataset, checkpoints=checkpoints, inputs=inputs, logs={})


class LegacyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = self.root / "lab"
        self.receipts = self.workspace / "legacy"

    def export(self, name, archive):
        path = self.root / (name + ".json")
        data = dict(archive, checksum=digest(archive))
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path

    def test_read_only_idempotent_batch_and_anonymous_receipts(self):
        samples = [example("a" * 32), example("b" * 32)]
        files = [self.export(name, sample) for name, sample in zip(("cli", "app"), samples)]
        before = [p.read_bytes() for p in files]
        expected = [{"id": item["summary"]["execution_id"], "digest": digest(item)} for item in samples]
        self.assertEqual(expected, reconcile(self.workspace, files + files))
        self.assertEqual(expected, reconcile(self.workspace, files))
        self.assertEqual(before, [p.read_bytes() for p in files])
        self.assertEqual([], Registry(self.workspace).list())
        saved = [json.loads(p.read_bytes()) for p in sorted(self.receipts.iterdir())]
        self.assertEqual(expected, saved)

    def test_same_id_different_content_rejected_before_and_after_restart(self):
        data = example("a" * 32)
        first = self.export("original", data)
        changed = self.export("replacement", {**data, "logs": {"changed": True}})
        with self.assertRaises(ValueError):
            reconcile(self.workspace, [first, changed])
        self.assertFalse(self.receipts.exists())
        saved = reconcile(self.workspace, [first])
        fresh = self.export("fresh", example("b" * 32))
        with self.assertRaises(ValueError):
            reconcile(self.workspace, [fresh, changed])
        self.assertEqual(1, len(list(self.receipts.iterdir())))
        self.assertEqual(saved, reconcile(self.workspace, [first]))

    def test_colliding_run_even_when_cancelled(self):
        db = Registry(self.workspace)
        run = db.register({"seed": 7}, 1)
        db.transition(run["id"], 1, "cancelled")
        with self.assertRaises(ValueError):
            reconcile(self.workspace, [self.export("collision", example(run["id"]))])
        self.assertEqual("cancelled", db.get(run["id"])["status"])
        self.assertEqual([], list(self.receipts.iterdir()))

    def test_recomputed_archive_checksum_does_not_hide_inconsistent_fields(self):
        for key in ("execution_id", "version", "data_digest", "model_digest", "input_fingerprint"):
            data = example("c" * 32)
            data["summary"][key] = "d" * 32
            with self.subTest(key=key), self.assertRaises(ValueError):
                reconcile(self.workspace, [self.export(key, data)])
        for key in ("dataset", "inputs", "checkpoints"):
            data = example("c" * 32)
            data[key]["extra"] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                reconcile(self.workspace, [self.export(key, data)])
        data = example("c" * 32)
        data["checkpoints"]["7"]["risk_model"]["q"]["test"] += 1
        data["summary"]["model_digest"] = digest(data["checkpoints"])
        with self.assertRaises(ValueError):
            reconcile(self.workspace, [self.export("bad-checkpoint", data)])
        self.assertFalse(self.receipts.exists())

    def test_rejects_traversal_duplicate_keys_and_checksum_mismatch(self):
        path = self.export("test", example("../unsafe"))
        with self.assertRaises(ValueError):
            reconcile(self.workspace, [path])
        self.assertFalse((self.workspace / "unsafe.json").exists())
        path = self.export("test", example("e" * 32))
        valid = path.read_text(encoding="utf-8")
        for text in ('{"logs": {},' + valid[1:], valid.replace("합성", "변경"), "null", "[]"):
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                reconcile(self.workspace, [path])

    def test_modified_receipt_is_never_overwritten(self):
        path = self.export("test", example("f" * 32))
        reconcile(self.workspace, [path])
        receipt, = self.receipts.iterdir()
        receipt.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            reconcile(self.workspace, [path])
        self.assertEqual(b"{}", receipt.read_bytes())
