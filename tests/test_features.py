from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from argos_research_lab import dataset, features
from argos_research_lab.portfolio import simulate


def observation(ts, *values, **kwargs):
    return {**dict(ts=ts, values=values, generated_at=ts, available=ts), **kwargs}


def stream(rows, **kwargs):
    return {**dict(id="market", kind="index", dimension=1, currency="KRW", cost_micros=0,
                   provider="local", version="1", rows=rows), **kwargs}


class FeatureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "not-for-the-registry.json"
        self.rows = dataset.synthetic(["AAA", "BBB"], days=4, interval="5m")
        self.ts = [r["ts"] for r in self.rows if r["symbol"] == "AAA"]

    def build(self, *streams, universe=None, rows=None, **options):
        doc = dict(schema=1, streams=streams)
        if universe is not None:
            doc["universe"] = universe
        self.path.write_text(json.dumps(doc), encoding="utf-8-sig")
        return features.build(self.rows if rows is None else rows, features=self.path, **options)

    def test_watchlist_union_then_historical_intersection_no_retroactive_entry(self):
        rows = dataset.synthetic(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"], days=4, interval="5m")
        (self.path.parent / "names.txt").write_text("EEE\nAAA\nEEE\n", encoding="utf-8-sig")
        universe = dict(symbol="AAA", symbols=["BBB"], soi=["BBB", "CCC"], themes={"양자": ["DDD", "AAA"]},
                        file="names.txt", as_of=self.ts[1],
                        history=[dict(ts=self.ts[0], symbols=["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]),
                                 dict(ts=self.ts[3], symbols=["EEE"])])
        result = self.build(universe=universe, rows=rows)
        frames = result["train"]
        self.assertEqual(frames[0]["candidates"], [])
        self.assertEqual(frames[1]["candidates"], ["AAA", "BBB", "CCC", "DDD", "EEE"])
        self.assertEqual(frames[3]["candidates"], ["EEE"])
        self.assertIn("AAA", frames[3]["bars"])
        self.assertNotIn("FFF", frames[3]["bars"])
        held = simulate(frames, "hold")["summary"]["positions"]
        self.assertEqual(held, {s: 1 for s in frames[1]["candidates"]})
        self.assertFalse(result["summary"]["features"]["universe"]["complete_history"])

    def test_undated_watchlist_rejected_or_explicitly_exploratory(self):
        with self.assertRaises(ValueError):
            self.build(universe={"soi": ["AAA"]})
        data = self.build(universe={"soi": ["BBB"], "exploratory": True})
        meta = data["summary"]["features"]["universe"]
        self.assertTrue(meta["retrospective"])
        self.assertFalse(meta["complete_history"])
        self.assertEqual(data["train"][0]["candidates"], ["BBB"])
        dated = self.build(universe={"soi": ["AAA"], "as_of": self.ts[-1] + 1})
        self.assertFalse(any(f["candidates"] for f in dated["train"]))
        with self.assertRaises(ValueError):
            self.build(universe={"symbols": ["AAA", "NO_DATA"]})

    def test_historical_membership_obeys_receipt_cutoff_and_original_candidate_flags(self):
        history = [dict(ts=self.ts[0], symbols=["AAA", "BBB"]),
                   dict(ts=self.ts[1], symbols=["BBB"], received=self.ts[2], available=self.ts[3], seq=1)]
        self.rows[0]["candidate"] = False
        result = self.build(universe={"history": history})
        self.assertEqual([f["candidates"] for f in result["train"][:5]],
                         [["BBB"], ["AAA", "BBB"], ["AAA", "BBB"], [], ["BBB"]])
        self.assertFalse(result["summary"]["features"]["universe"]["complete_history"])
        complete = self.build(universe={"history": history[:1]})
        self.assertTrue(complete["summary"]["features"]["universe"]["complete_history"])
        result = self.build(universe={"history": history}, selection={"cutoff_seq": 1})
        self.assertEqual(result["train"][2]["candidates"], [])
        self.assertEqual(result["train"][3]["candidates"], ["BBB"])

    def test_market_fx_and_per_symbol_embeddings_keep_dimensions_and_analysis_costs(self):
        instant = self.ts[0]
        index = stream([observation(instant, 100), observation(self.ts[1], 102)])
        fx = stream([observation(instant, 1370.05)], id="usd_krw", kind="fx")
        news = stream([observation(instant, 3.25, -7.75, symbol="AAA"),
                       observation(instant, 1.25, -8.75, symbol="BBB")],
                      id="news", kind="embedding", dimension=2, model="demo", seed=7,
                      trained_until=instant - 3600, cost_micros=400, currency="USD")
        data = self.build(index, fx, news)
        first, second = data["train"][:2]
        self.assertEqual(first["raw"]["AAA"][-4:], [100, 1370.05, 3.25, -7.75])
        self.assertEqual(first["inputs"]["AAA"][-4:], [0, 0, 1, 1])
        self.assertEqual(first["inputs"]["BBB"][-4:], [0, 0, -1, -1])
        self.assertAlmostEqual(second["inputs"]["BBB"][-4], 1)
        self.assertEqual(data["summary"]["dimension"], 9)
        metadata = data["summary"]["features"]
        self.assertEqual(metadata["dimension"], 4)
        self.assertEqual(metadata["metadata"][-1]["cost_micros"], 400)
        self.assertEqual(metadata["metadata"][-1]["seed"], 7)
        self.assertEqual(metadata["metadata"][-1]["generated_first"], instant)
        encoded = json.dumps(metadata)
        for private in (self.path.name, str(self.path.parent), "AAA", "values", "1370.05", "-8.75"):
            self.assertNotIn(private, encoded)
        spec = {**data["summary"]["spec"], "account": ["cash", "held"]}
        joined = features.policy_input(first, "AAA", {"cash": 200, "positions": {"AAA": 1}}, spec, metadata)
        self.assertEqual(joined, first["inputs"]["AAA"] + [200, 1])
        with self.assertRaises(ValueError):
            features.policy_input(first, "AAA", {"cash": 200, "held": 1}, spec, {"dimension": 3})

    def test_delayed_generation_correction_and_expiration_are_masked(self):
        t = self.ts
        obs = [observation(t[0], 10, generated_at=t[1], received=t[0], available=t[1]),
               observation(t[0], 30, received=t[2], generated_at=t[3], available=t[3], seq=1)]
        data = self.build(stream(obs, required=False, missing="zero", max_age_seconds=1200))
        early = data["train"][:6]
        self.assertEqual([f["raw"]["AAA"][-1] for f in early], [0, 10, 10, 0, 30, 0])
        self.assertEqual([f["missing"]["AAA"][-1] for f in early], [True, False, False, True, False, True])
        self.assertEqual(early[-1]["inputs"]["AAA"][-1], 0)
        with self.assertRaises(ValueError):
            self.build(stream(obs, required=True))

    def test_missing_optional_symbol_is_masked_without_reusing_another_symbol(self):
        doc = stream([observation(self.ts[0], 3, symbol="AAA")],
                     kind="embedding", model="demo", seed=123)
        with self.assertRaises(ValueError):
            self.build(doc)
        data = self.build(dict(doc, required=False))
        self.assertTrue(data["train"][0]["missing"]["BBB"][-1])
        self.assertFalse(data["train"][0]["missing"]["AAA"][-1])

    def test_future_only_change_preserves_past_inputs_and_training_scales(self):
        first = observation(self.ts[0], 1)
        original = self.build(stream([first]))
        new = self.build(stream([first, observation(original["test"][0]["ts"], 500)]))
        self.assertEqual(original["train"], new["train"])
        self.assertEqual(original["validation"], new["validation"])
        self.assertNotEqual(original["test"][0]["inputs"], new["test"][0]["inputs"])
        self.assertEqual(original["preprocessing"]["features"]["mean"], new["preprocessing"]["features"]["mean"])
        self.assertNotEqual(original["summary"]["features"]["sha256"], new["summary"]["features"]["sha256"])

    def test_replay_uses_only_registered_bytes_and_frozen_moments(self):
        original = stream([observation(self.ts[0], 10), observation(self.ts[2], 12)])
        saved = self.build(original)
        frozen = deepcopy(saved["preprocessing"])
        with patch("argos_research_lab.dataset._fit", side_effect=AssertionError("unexpected refit")):
            replay = self.build(original, frozen=frozen, replay=True)
            self.assertEqual(replay["preprocessing"], frozen)
            self.assertEqual(replay["validation"], saved["validation"])
            self.assertEqual(replay["test"], saved["test"])
            for change in ({"cost_micros": 1}, {"version": "2"}, {"rows": [observation(self.ts[0], 99)]}):
                with self.assertRaises(ValueError):
                    self.build({**original, **change}, frozen=frozen, replay=True)
            future = dataset.synthetic(["AAA", "BBB"], days=2, interval="5m", start="2026-04-01")
            current = stream([observation(future[0]["ts"], 30)])
            later = self.build(current, rows=future, frozen=frozen)
            self.assertEqual(later["preprocessing"], frozen)
            stored = frozen["features"]
            self.assertEqual(later["test"][0]["inputs"]["AAA"][-1], (30-stored["mean"][0])/stored["scale"][0])
            with self.assertRaises(ValueError):
                self.build({**current, "version": "v2"}, rows=future, frozen=frozen)
            with self.assertRaises(ValueError):
                features.build(future, frozen=frozen)
        frozen["features"]["mean"][0] += 1
        with self.assertRaises(ValueError):
            self.build(original, frozen=frozen, replay=True)

    def test_invalid_streams_and_future_model_rejected(self):
        t = self.ts
        base = stream([observation(t[0], 2)])
        for bad in (
            dict(kind="embedding"), dict(id="../private"), dict(currency=""),
            dict(dimension=True), dict(required=True, missing="zero"), dict(cost_micros=-1),
            dict(rows=[observation(t[0], 1), observation(t[0], 2)]),
            dict(rows=[observation(t[0], 1, generated_at=t[1])]),
            dict(rows=[observation(t[0], 1, received=t[1])]),
            dict(rows=[observation(t[0], True)]), dict(rows=[observation(t[0], 1, 2)]),
            dict(rows=[observation(t[0], float("nan"))]),
            dict(kind="embedding", scope="market", model="future", seed=1, trained_until=t[1]),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.build({**base, **bad})
        with self.assertRaises(ValueError):
            self.build(base, base)

    def test_malformed_input_and_symbol_list_paths_refused(self):
        with self.assertRaises(ValueError):
            self.build(universe={"file": "../names.txt", "exploratory": True})
        self.path.write_text('{"schema":1,"schema":1,"universe":{"symbol":"AAA"}}', encoding="utf-8")
        with self.assertRaises(ValueError):
            features.build(self.rows, features=self.path)
        self.assertEqual(features.build(self.rows), dataset.build(self.rows))

    def test_study_pins_external_version_and_stores_no_raw_observations_or_paths(self):
        from argos_research_lab.inference import fixed
        from argos_research_lab.runtime import TaskManager
        from argos_research_lab.study import Studies

        root = self.path.parent
        self.enterContext(patch.object(tempfile, "tempdir", str(root)))
        studies = Studies(TaskManager(root / "workspace", Path(__file__).resolve().parents[1] / "projects"))
        recipe = dict(source={"type": "synthetic", "days": 4, "interval": "5m"},
                      training={"epochs": 1}, features=str(self.path))
        data = self.build(stream([observation(self.ts[0], 987.123456)]), universe={"symbols": ["AAA"]})
        preview = studies.preview(recipe)
        self.assertEqual(preview["summary"]["features"], data["summary"]["features"])
        job = studies.execute(recipe, expected=preview["fingerprint"])
        self.assertEqual(job["status"], "succeeded")
        serialized = json.dumps(studies.registry.list())
        self.assertNotIn(self.path.name, serialized)
        self.assertNotIn("987.123456", serialized)
        self.assertNotIn('"values"', serialized)
        with patch("argos_research_lab.dataset._fit", side_effect=AssertionError("unexpected refit")):
            report = fixed(studies, job["id"], recipe)
            self.assertEqual(report["refits"], 0)
            self.assertEqual(report["policy"], studies.replay(job["id"], recipe)["shared_q"])
        self.build(stream([observation(self.ts[0], 1.0)]), universe={"symbols": ["AAA"]})
        with self.assertRaises(ValueError):
            fixed(studies, job["id"], recipe)


if __name__ == "__main__":
    unittest.main()
