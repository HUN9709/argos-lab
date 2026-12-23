import json
from pathlib import Path
import unittest
from unittest.mock import patch

from argos_research_lab import learning as lab
from argos_research_lab.projects import describe, load_algorithm


def fixture(directory, project):
    # 테스트에 포함한 예제만 불러온다. 예제 폴더에 바이트코드 캐시를 만들지 않는다.
    root = Path(__file__).resolve().parents[1] / directory
    return type(load_algorithm(root, describe(root, project)))


Basic = fixture("projects", "basic")
LossPenalty = fixture("examples", "alternate")


def noop(done, total):
    pass


class LearningTests(unittest.TestCase):
    def test_split_and_fingerprint(self):
        info = lab.dataset_info()
        self.assertLess(info["train"]["end"], info["test"]["start"])
        self.assertEqual(len(info["sha256"]), 64)
        expected = lab.train(Basic(), 7, 5, 12, noop)
        with patch.object(lab, "_TEST", ((1, 1), (2, 2))):
            self.assertNotEqual(lab.dataset_info()["sha256"], info["sha256"])
            self.assertEqual(lab.train(Basic(), 7, 5, 12, noop), expected)
        result = lab.replay(Basic(), expected["weights"], 12)
        with patch.object(lab, "_TRAIN", ()):
            self.assertEqual(lab.replay(Basic(), expected["weights"], 12), result)

    def test_real_updates_progress_seed_and_common_execute(self):
        class Probe(Basic):
            def Execute(self, observation, memory):
                calls.append(observation.step)
                return super().Execute(observation, memory)

        calls, progress = [], []
        result = lab.train(Probe(), 42, 4, 10, lambda d, t: progress.append((d, t)))
        self.assertEqual(progress, [(1, 4), (2, 4), (3, 4), (4, 4)])
        self.assertEqual(calls, list(range(lab.dataset_info()["train"]["steps"])) * 4)
        self.assertNotEqual(result["weights"], result["initial_weights"])
        self.assertGreater(result["metrics"]["changed_weights"], 0)
        self.assertEqual(result["metrics"]["steps"], len(calls))
        self.assertEqual(result, lab.train(Basic(), 42, 4, 10, noop))
        self.assertNotEqual(result["weights"], lab.train(Basic(), 43, 4, 10, noop)["weights"])
        calls.clear()
        lab.replay(Probe(), result["weights"], 10)
        self.assertEqual(calls, list(range(lab.dataset_info()["test"]["steps"])))

    def test_reward_only_changes_learning(self):
        a = lab.train(Basic(), 0, 8, 10, noop)
        b = lab.train(LossPenalty(), 0, 8, 10, noop)
        self.assertIs(LossPenalty.Execute, Basic.Execute)
        self.assertNotEqual(a["weights"], b["weights"])
        self.assertEqual(lab.replay(Basic(), a["weights"], 10),
                         lab.replay(LossPenalty(), a["weights"], 10))

    def test_checkpoint_before_stop_and_exact_continuation(self):
        states = []

        def stop(done, total):
            self.assertEqual(states[-1]["done"], done)
            if done == 3:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            lab.train(Basic(), 78, 8, 6, stop, checkpoint_callback=states.append)
        self.assertEqual(len(states), 3)
        saved = json.loads(json.dumps(states[-1], allow_nan=False))
        resumed = []
        got = lab.train(Basic(), 78, 8, 6, lambda d, t: resumed.append(d),
                        resume=saved, checkpoint_callback=states.append)
        self.assertEqual(resumed, [4, 5, 6, 7, 8])
        self.assertEqual(got, lab.train(Basic(), 78, 8, 6, noop))
        self.assertEqual(got, lab.train(Basic(), 78, 8, 6, noop, resume=states[-1]))
        self.assertEqual(saved, states[2])

    def test_incompatible_or_incomplete_checkpoint_refused(self):
        states = []
        lab.train(Basic(), 0, 2, 0, noop, checkpoint_callback=states.append)
        for bad in ({"done": 3}, {"done": True}, {"seed": 1}, {"schema": True},
                    {"cost_bps": 1}, {"epochs": 3}, {"weights": []}, {"squared_error": -1},
                    {"total_reward": float("nan")}, {"unknown": 2}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lab.train(Basic(), 0, 2, 0, noop, resume={**states[0], **bad})
        with self.assertRaises(ValueError):
            lab.train(Basic(), 0, 2, 0, noop, resume={})

    def test_decision_at_every_step_matches_restored_policy(self):
        weights = lab.train(Basic(), 20, 5, 9, noop)["weights"]
        saved = json.dumps(weights, allow_nan=False)
        result = lab.replay(Basic(), weights, 9)
        self.assertNotIn("weights", result)
        prior_memory = None
        for index, decision in enumerate(result["decisions"]):
            self.assertEqual(lab.infer(Basic(), json.loads(saved), 9, index), decision)
            self.assertEqual(decision["step"], index)
            self.assertEqual(decision["memory_before"], prior_memory)
            prior_memory = decision["memory_after"]
        self.assertEqual(saved, json.dumps(weights))

    def test_infer_never_reads_next_bar_or_fills_current_decision(self):
        # 세 번째 판단까지만 볼 수 있도록 가격 배열을 감싼다.
        class Guard:
            def __len__(self):
                return 15

            def __getitem__(self, index):
                if index > 2:
                    raise AssertionError("미래 시세를 읽음")
                return (100 + index, 105 + index)

        with patch.object(lab, "_TEST", Guard()):
            decision = lab.infer(Basic(), [0, 1] * 6, 0, 2)
        self.assertEqual(decision["step"], 2)
        self.assertEqual(decision["input"]["cash"], 20000 - 101)
        self.assertEqual(decision["action"], "HOLD")

    def test_same_candidate_next_open_and_fees(self):
        result = lab.replay(Basic(), [0, 1] * 6, 10)
        self.assertEqual(result["policy"], result["baseline"])
        self.assertEqual(result["excess_pct"], 0)
        self.assertEqual(result["decisions"][0]["action"], "BUY")
        self.assertEqual(result["decisions"][0]["input"]["held"], 0)
        self.assertEqual(result["decisions"][1]["input"]["held"], 1)
        self.assertEqual(result["policy"]["fills"],
                         [{"step": 1, "quantity": 1, "price": 10280, "fee": 11}])
        self.assertEqual(result["policy"]["equity"], 20000 - 10280 - 11 + 10700)
        self.assertEqual(result["policy"]["return_pct"], 2.045)
        flat = lab.replay(Basic(), [0] * 12, 10)
        self.assertEqual(flat["policy"]["trades"], 0)
        self.assertEqual(flat["policy"]["fees"], 0)
        self.assertEqual(flat["excess_pct"], -2.045)
        self.assertEqual(flat["baseline"], result["baseline"])

    def test_sale_cost_and_budget_rejection(self):
        market = lab._Market(((100, 100), (20000, 21000), (10000, 10500), (10200, 8000)), 10)
        rejected = market.Step((1,))
        self.assertEqual(rejected.status, "rejected")
        self.assertEqual(rejected.net_change, 0)
        self.assertEqual(market.Step((1,)).net_change, 490)
        self.assertEqual(market.Step((0,)).net_change, -311)
        self.assertEqual(market.summary()["fees"], 21)
        self.assertEqual(market.summary()["equity"], 20179)

    def test_invalid_weights_and_actions_refused(self):
        for weights in ([], [0] * 13, [None] * 12, [True] * 12, [float("nan")] * 12,
                        [float("inf")] * 12, ["0"] * 12):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                lab.replay(Basic(), weights, 0)
        for actions in ((True,), ("1",), (0, 1), (1.0,), (2,), (), (-1,)):
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                lab._Market(lab._TRAIN, 5).Step(actions)

    def test_unsupported_specs_rejected_before_execution(self):
        for method, spec in (("GetInputSpec", ("close", "future")),
                             ("GetActionSpec", (False, True)), ("GetActionSpec", (0, 2))):
            algorithm = Basic()
            setattr(algorithm, method, lambda: spec)
            with self.assertRaises(ValueError):
                lab.train(algorithm, 0, 1, 0, noop)
            with self.assertRaises(ValueError):
                lab.replay(algorithm, [0] * 12, 0)

    def test_invalid_score_memory_or_reward_refused(self):
        for bad in (True, lab.PolicyOutput((False, 1), 5), lab.PolicyOutput((0, 1), True),
                    lab.PolicyOutput((1,), 5), lab.PolicyOutput((float("nan"), 1), 5)):
            algorithm = Basic()
            algorithm.Execute = lambda obs, memory: bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lab.replay(algorithm, [0] * 12, 0)
        algorithm = Basic()
        algorithm.Reward = lambda transition: float("inf")
        with self.assertRaises(ValueError):
            lab.train(algorithm, 0, 1, 0, noop)

    def test_inference_rejects_model_changes(self):
        class Mutating(Basic):
            def Execute(self, observation, memory):
                self.weights = (0, 1) * 6
                return super().Execute(observation, memory)

        with self.assertRaises(ValueError):
            lab.infer(Mutating(), [0] * 12, 0, 0)

    def test_strict_recipe_and_step_bounds(self):
        for seed, epochs, bps in ((True, 1, 0), (-1, 1, 0), (2**31, 1, 0),
                                  (0, 0, 0), (0, 1001, 0), (0, 1, 501), (0, 1, False)):
            with self.assertRaises(ValueError):
                lab.train(Basic(), seed, epochs, bps, noop)
        for step in (True, -1, 0.0, lab.dataset_info()["test"]["steps"]):
            with self.assertRaises(ValueError):
                lab.infer(Basic(), [0] * 12, 0, step)
