"""Offline CPU acceptance for the dedicated torch interpreter."""
from copy import deepcopy
import json
import math
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import torch

from argos_research_lab import portfolio, tensor
from argos_research_lab.tensor_state import digest, pack


class Plain(tensor.PPOAlgorithm):
    pass


class Recurrent(Plain):
    recurrent = True


class Staged(Plain):
    trainer = tensor.StagedTrainer


def tape(n=9, symbols=("A", "B"), warmup=0):
    result = []
    for t in range(n):
        bars, inputs = {}, {}
        for k in symbols:
            sign = 1 if k == "A" else -1
            op = 10000 + sign * (t % 4) * 100
            close = op + sign * (-1)**t * 50
            bars[k] = dict(open=op, high=max(op, close), low=min(op, close),
                           close=close, volume=500)
            inputs[k] = [sign * 0.25, (close - op)/100]
        result.append(dict(ts=100 + t, open_ts=99 + t, day="2025-03-04", bars=bars,
                           candidates=list(symbols), inputs=inputs, reset=t == 0, warmup=t < warmup))
    return result


def settings(**options):
    return dict({"width": 8, "epochs": 3, "update_epochs": 2, "seed": 17}, **options)


def clone(data):
    return json.loads(json.dumps(data, allow_nan=False))


def resign(data):
    data["sha256"] = digest({k: v for k, v in data.items() if k != "sha256"})
    return data


def train(cls, frames=None, config=None, account=None):
    saved = []
    cfg = settings() if config is None else config
    results = tensor.train(cls(), frames if frames is not None else tape(), account, cfg,
                           progress=lambda d, n, s, m: saved.append(clone(s)))
    return results, saved


class TrainingTests(unittest.TestCase):
    def test_ppo_and_recurrent_train_on_policy_no_buffer_reuse(self):
        for cls in (Plain, Recurrent):
            with self.subTest(cls=cls):
                epochs = []
                collect = tensor._rollout

                def record(algorithm, *args):
                    epochs.append(tensor.model_state(algorithm.net))
                    return collect(algorithm, *args)

                with patch.object(tensor, "_rollout", side_effect=record):
                    result, states = train(cls, tape(8, warmup=2))
                metrics = result["metrics"]
                self.assertEqual(len(epochs), 3)
                self.assertNotEqual(epochs[0], epochs[1])
                self.assertEqual(epochs[1:], [s["model"] for s in states[:2]])
                self.assertGreater(metrics["changed_weights"], 0)
                self.assertEqual(metrics["steps"], (8 - 2 - 1) * 2 * 3)
                self.assertTrue(math.isfinite(metrics["loss"]))
                for row in metrics["history"]:
                    self.assertAlmostEqual(row["reward"], row["return_pct"])
                    self.assertTrue(row["changed"]["actor"])
                    self.assertTrue(row["changed"]["critic"])
                    self.assertEqual("memory" in row["changed"], cls.recurrent)
                self.assertNotIn("optimizer", result["policy"])
                self.assertFalse(any(k.startswith("critic.") for k in result["policy"]["model"]))
                self.assertEqual(result, clone(result))

    def test_random_window_exact_resume_with_optimizer_and_sampler(self):
        frames = tape(23, warmup=2)
        cfg = settings(sampler="random_window", window=5)
        expected, states = train(Recurrent, frames, cfg)
        picks = [s["sample"] for s in expected["metrics"]["history"]]
        self.assertTrue(all(p["stop"] - p["start"] == 7 for p in picks))
        self.assertTrue(any(r["bootstraps"] for r in expected["metrics"]["history"]))
        self.assertGreater(len(set(p["start"] for p in picks)), 1)
        snapshots = []

        def stop(done, total, checkpoint, metrics):
            snapshots.append(clone(checkpoint))
            if done == 2:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            tensor.train(Recurrent(), frames, {}, cfg, progress=stop)
        self.assertEqual(snapshots, states[:2])
        self.assertTrue(states[1]["optimizer"])
        self.assertNotEqual(states[0]["rng"], states[1]["rng"])
        self.assertEqual(expected, tensor.train(Recurrent(), frames, {}, cfg, resume=snapshots[-1]))
        self.assertEqual(expected, tensor.train(Recurrent(), frames, {}, cfg, resume=states[-1]))

    def test_chronological_random_symbol_and_order_invariance(self):
        cfg = settings(sampler="random_symbol", epochs=5)
        a, _ = train(Recurrent, tape(), cfg)
        b, _ = train(Recurrent, tape(symbols=("B", "A", "A")), cfg)
        self.assertEqual(a, b)
        self.assertEqual({r["sample"]["symbol"] for r in a["metrics"]["history"]}, {"A", "B"})
        self.assertTrue(all(r["steps"] == 8 for r in a["metrics"]["history"]))
        with self.assertRaises(ValueError):
            train(Plain, tape()[::-1])

    def test_supervised_encoder_freeze_and_finetune_are_actual_parameter_changes(self):
        expected, checkpoints = train(Staged)
        first, second, last = expected["metrics"]["history"]
        self.assertEqual([r["stage"] for r in (first, second, last)],
                         ["pretrain", "freeze", "finetune"])
        self.assertEqual(first["trades"], 0)
        self.assertGreater(first["changed"]["encoder"], 0)
        self.assertEqual(first["changed"]["critic"], 0)
        self.assertEqual(second["changed"]["encoder"], 0)
        self.assertGreater(second["changed"]["actor"], 0)
        self.assertGreater(last["changed"]["encoder"], 0)
        encoded = [s["model"]["encoder.0.weight"] for s in checkpoints]
        self.assertEqual(encoded[0], encoded[1])
        self.assertNotEqual(encoded[1], encoded[2])
        for state in checkpoints[:2]:
            self.assertEqual(tensor.train(Staged(), tape(), {}, settings(), resume=state), expected)
        with self.assertRaises(ValueError):
            train(Staged, config=settings(epochs=2))

    def test_replacing_reward_cannot_modify_common_ledger(self):
        class LossPenalty(Plain):
            def Reward(self, transition):
                net = super().Reward(transition)
                return net - 1.0

        cfg = settings(epochs=1)
        a, _ = train(Plain, config=cfg)
        b, _ = train(LossPenalty, config=cfg)
        x, y = (r["metrics"]["history"][0] for r in (a, b))
        self.assertEqual(x["return_pct"], y["return_pct"])
        self.assertEqual(x["trades"], y["trades"])
        self.assertAlmostEqual(x["reward"] - y["reward"], x["steps"])
        self.assertNotEqual(a["policy"]["model"], b["policy"]["model"])

    def test_short_final_batch_can_update_from_one_transition(self):
        result, _ = train(Recurrent, tape(2, symbols=("A",)), settings(epochs=1))
        self.assertEqual(result["metrics"]["steps"], 1)
        self.assertGreater(result["metrics"]["changed_weights"], 0)

    def test_mixed_sequence_lengths_mask_padding_and_warmup(self):
        frames = tape(20, warmup=2)
        frames[17]["reset"] = True
        frames[18]["reset"] = True
        result, _ = train(Recurrent, frames, settings(epochs=1))
        self.assertEqual(result["metrics"]["steps"], (20 - 2 - 1) * 2)
        self.assertTrue(math.isfinite(result["metrics"]["loss"]))

    def test_random_window_excludes_forced_exit_only_segments(self):
        frames = tape(6)
        for i, frame in enumerate(frames):
            frame.update(day=str(i // 3), reset=i % 3 == 0,
                         liquidate=i % 3 == 1, session_end=i % 3 == 2)
        result, _ = train(Plain, frames, settings(sampler="random_window", window=2),
                          {"session_mode": "intraday"})
        for record in result["metrics"]["history"]:
            self.assertIn(record["sample"]["start"], (0, 3))
            self.assertEqual(record["steps"], 2)

    def test_bad_checkpoint_or_data_change_stops_before_collection(self):
        output, states = train(Plain)
        state = states[0]
        bad_shape = clone(state)
        bad_shape["model"]["encoder.0.weight"] = pack(torch.ones(3))
        bad_optimizer = clone(state)
        bad_optimizer["optimizer"].clear()
        bad_rng = clone(state)
        bad_rng["rng"]["values"] = [10]
        with patch.object(tensor, "_rollout", side_effect=AssertionError):
            for damaged in (output["policy"], dict(state, done=2), resign(bad_shape),
                            resign(bad_optimizer), resign(bad_rng)):
                with self.assertRaises(ValueError):
                    tensor.train(Plain(), tape(), {}, settings(), resume=damaged)
            changed = tape()
            changed[0]["inputs"]["A"][1] = 1
            with self.assertRaises(ValueError):
                tensor.train(Plain(), changed, {}, settings(), resume=state)
            with self.assertRaises(ValueError):
                tensor.train(Recurrent(), tape(), {}, settings(), resume=state)
        with self.assertRaises(ValueError):
            tensor.predictor(Plain(), state)

    def test_invalid_contract_and_nonfinite_features_rejected(self):
        class Unsupported(Plain):
            def GetActionSpec(self):
                return (False, True)

        for cfg in (dict(device="remote"), dict(width=33), dict(sampler="shuffle_bars"),
                    dict(window=1), dict(epochs=True), dict(update_epochs=0), dict(threads=0)):
            with self.assertRaises(ValueError):
                train(Plain, config=cfg)
        with self.assertRaises(ValueError):
            train(Unsupported)
        for value in (True, float("nan"), float("inf"), "1"):
            frames = tape()
            frames[0]["inputs"]["B"][0] = value
            with self.assertRaises(ValueError):
                train(Plain, frames)


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = train(Recurrent)[0]["policy"]

    def test_stream_checkpoint_and_actual_account_restart_match_batch(self):
        frames = tape(warmup=1)
        expected = portfolio.simulate(frames, tensor.predictor(Recurrent(), self.policy))
        actor, book = tensor.predictor(Recurrent(), self.policy), portfolio.Portfolio()
        for i, f in enumerate(frames):
            if f["warmup"]:
                account = dict(book.account(), ts=f["ts"])
                self.assertEqual(actor(f, account), {})
                continue
            account = book.advance(f)
            if i == len(frames) - 1:
                break
            actions = actor(f, account)
            self.assertEqual(expected["decisions"][i-1]["actions"], actions)
            self.assertEqual(expected["decisions"][i-1]["account"], account)
            book.submit(actions)
            book = portfolio.Portfolio.restore(clone(book.save()))
            actor = tensor.predictor(Recurrent(), self.policy).restore(clone(actor.save()))
        self.assertEqual(book.ledger, expected["ledger"])
        self.assertEqual(book.summary(), expected["summary"])

    def test_one_symbols_history_does_not_change_another_and_reset_is_explicit(self):
        def run(frames):
            actor = tensor.predictor(Recurrent(), self.policy)
            for frame in frames:
                account = dict(portfolio.Portfolio().account(), ts=frame["ts"])
                actor(frame, account)
            return actor.save()

        frames = tape(3)
        original = run(frames)
        frames[0]["inputs"]["A"][0] *= -10
        changed = run(frames)
        self.assertNotEqual(original["streams"]["A"], changed["streams"]["A"])
        self.assertEqual(original["streams"]["B"], changed["streams"]["B"])
        frames[2]["reset"] = True
        self.assertEqual(run(frames), run(frames[2:]))

    def test_frozen_actor_and_time_guards(self):
        actor = tensor.predictor(Recurrent(), self.policy)
        f = tape()[0]
        initial = deepcopy(self.policy)
        state = dict(portfolio.Portfolio().account(), ts=f["ts"])
        with self.assertRaises(ValueError):
            actor(f, dict(state, ts=f["ts"]+1))
        actor(f, state)
        self.assertEqual(self.policy, initial)
        self.assertFalse(any(p.requires_grad for p in actor.algorithm.net.parameters()))
        with self.assertRaises(ValueError):
            actor(f, state)
        with self.assertRaises(ValueError):
            actor.restore(dict(actor.save(), ts=0))
        with self.assertRaises(ValueError):
            tensor.predictor(Plain(), self.policy)
        damaged = deepcopy(self.policy)
        damaged["model"]["actor.2.weight"] = ""
        with self.assertRaises(ValueError):
            tensor.predictor(Recurrent(), resign(damaged))

    def test_declared_extra_account_inputs_join_after_settlement(self):
        class AccountFeatures(Plain):
            input_spec = dict(schema=1, inputs=[dict(interval="5m", fields=["close", "volume"])],
                              account=["available_cash", "held"])

        policy = train(AccountFeatures, config=settings(epochs=1))[0]["policy"]
        frame = tape()[0]
        account = dict(ts=frame["ts"], available_cash=51000, positions={"A": 2}, pending={})
        vector = tensor._features(frame, "A", account, policy["spec"])
        self.assertEqual(vector, frame["inputs"]["A"] + [0.51, 1.0])
        with self.assertRaises(ValueError):
            tensor.predictor(Plain(), policy)

    def test_legacy_exit_haircut_vs_observed_intraday_execution(self):
        # Original 4.6-M allocates 50% and estimates an exit charge even without
        # an executable final quote. Match size, fees and the 1% volume ceiling.
        frames = tape(3, symbols=("A",))
        for i, f in enumerate(frames):
            price = 11000 if i == 2 else 10000
            f["bars"]["A"] = dict(open=price, high=price, low=price, close=price, volume=500)
            f.update(liquidate=i == 1, session_end=i == 2)
        frames[-1]["bars"]["A"]["volume"] = 0
        legacy_equity = 100000 - 50000 - 50 + 55000 - 55
        old = Path(__file__).resolve().parents[2] / "modules" / "argos-ai" / "rl_market.py"
        if old.is_file():
            module = runpy.run_path(str(old))
            episode = module["Episode"]("2025-03-04", tuple(f["bars"]["A"] for f in frames), ((), ()))
            _, report = module["Ledger"](dict(capital=100000, cost_bps=20, slip_bps=0)).settle(
                episode, lambda t, held: 1)
            self.assertEqual(100000 + report["profit"], legacy_equity)
        policy = deepcopy(self.policy)
        policy["model"]["actor.2.weight"] = pack(torch.zeros((2, 8)))
        policy["model"]["actor.2.bias"] = pack(torch.tensor([0., 1.]))
        cfg = dict(session_mode="intraday", lot=5, participation_bps=100, tax_bps=0)
        policy["spec"]["account"].update(cfg)
        resign(policy)
        failed = portfolio.simulate(frames, tensor.predictor(Recurrent(), policy), cfg)
        self.assertEqual(failed["summary"]["equity"], legacy_equity + 55)
        self.assertEqual(failed["summary"]["positions"], {"A": 5})
        self.assertEqual(failed["summary"]["liquidation_failures"], 1)
        frames[-1]["bars"]["A"]["volume"] = 500
        closed = portfolio.simulate(frames, tensor.predictor(Recurrent(), policy), cfg)
        self.assertEqual(closed["summary"]["equity"], legacy_equity)
        self.assertFalse(closed["summary"]["positions"])
        self.assertEqual(closed["ledger"][-1]["fee"], 55)
