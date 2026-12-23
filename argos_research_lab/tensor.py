"""LAB-05. Optional PyTorch backend. Only the isolated training process imports it.

Port of ARGOS rl_ppo's binary actor/critic, clipped objective and GAE. LAB-04
provides all actual fills and costs, including holdings that span sessions.
"""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from .dataset import input_spec
from .compatibility import TORCH_MARKET_DIM
from .learning import RLAlgorithmBase, TrainerBase
from .portfolio import Portfolio, _contribution, _frames, _int, normalize_config
from .tensor_state import (check, digest, load_model, load_optimizer, load_rng, model_state,
                           number, optimizer_state, pack, rng_state, seal, unpack, verify)


DEFAULT_TRAINING = dict(seed=42, epochs=3, width=32, device="cpu", sampler="sequential",
                        window=32, update_epochs=4, threads=1)
_WIDTHS = (8, 16, 32, 64, 128)
_GAMMA, _LAMBDA, _CLIP = 0.99, 0.95, 0.2


def _settings(training):
    check(type(training) is dict and not training.keys() - DEFAULT_TRAINING.keys())
    cfg = {**DEFAULT_TRAINING, **training}
    _int(cfg["seed"], 0, 2**31 - 1)
    _int(cfg["epochs"], 1, 1000)
    _int(cfg["threads"], 1, 16)
    _int(cfg["window"], 2, 100000)
    _int(cfg["update_epochs"], 1, 10)
    check(type(cfg["width"]) is int and cfg["width"] in _WIDTHS)
    check(cfg["sampler"] in ("sequential", "random_symbol", "random_window"))
    check(cfg["device"] in ("cpu", "cuda"))
    check(cfg["device"] == "cpu" or torch.cuda.is_available(), "CUDA 장치를 사용할 수 없습니다.")
    return cfg


def _contract(algorithm, market_dim, width, config):
    check(isinstance(algorithm, PPOAlgorithm) and type(algorithm.recurrent) is bool)
    check(algorithm.GetActionSpec() == (0, 1)
          and all(type(v) is int for v in algorithm.GetActionSpec()))
    declared = input_spec(algorithm.input_spec) if algorithm.input_spec is not None else None
    if declared:
        check(sum(g["dimension"] for g in declared["inputs"])
              + getattr(algorithm, "external_dimension", 0) == market_dim)
    fields = [key for key in declared["account"] if key != "held"] if declared else []
    _int(market_dim, 1, TORCH_MARKET_DIM)
    check(type(width) is int and width in _WIDTHS)
    return dict(market_dim=market_dim, width=width, recurrent=algorithm.recurrent,
                inputs=declared, account_fields=fields, account=config)


def _features(frame, symbol, account, spec):
    row = frame["inputs"].get(symbol)
    check(type(row) is list and len(row) == spec["market_dim"])
    values = [number(v) for v in row]
    capital = spec["account"]["capital"]
    values.extend(number(account[k]) / capital for k in spec["account_fields"])
    # Held/not held is always a separate post-encoder branch, as in rl_ppo.
    values.append(float(account["positions"].get(symbol, 0) > 0))
    return values


class ActorCritic(nn.Module):
    def __init__(self, spec, *, inference=False):
        super().__init__()
        width = spec["width"]
        size = spec["market_dim"] + len(spec["account_fields"])
        self.encoder = nn.Sequential(nn.Linear(size, width), nn.Tanh())
        self.memory = nn.LSTM(width, width, batch_first=True) if spec["recurrent"] else None
        self.actor = nn.Sequential(nn.Linear(width + 1, width), nn.Tanh(), nn.Linear(width, 2))
        self.critic = None if inference else nn.Sequential(
            nn.Linear(width + 1, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, observation, memory):
        encoded = self.encoder(observation[..., :-1])
        if self.memory is not None:
            encoded, memory = self.memory(encoded, memory)
        else:
            check(memory is None)
        features = torch.cat((encoded, observation[..., -1:]), -1)
        values = self.critic(features).squeeze(-1) if self.critic is not None else None
        return (self.actor(features), values), memory


@dataclass(frozen=True, slots=True)
class RewardTransition:
    symbol: str
    ts: int
    next_ts: int
    held: int
    target: int
    next_held: int
    net_change: int
    capital: int


def _watch(frame, account):
    active = set(frame["candidates"]) | set(account["positions"]) | set(account["pending"])
    return sorted(active.intersection(frame["bars"]))


class _Streams:
    """Advance a single shared network with independent symbol-indexed LSTM states."""
    def __init__(self, algorithm, spec, device):
        self.algorithm = algorithm
        self.spec = spec
        self.device = device
        self.reset()

    def reset(self):
        self.memory = {}
        self.last = {}
        self.ts = None

    @torch.no_grad()
    def observe(self, frame, account):
        check(account["ts"] == frame["ts"])
        check(self.ts is None or frame["ts"] > self.ts, "같은 시점의 중복 추론은 지원하지 않습니다.")
        if frame.get("reset"):
            self.reset()
        self.ts = frame["ts"]
        self.last = {}
        symbols = _watch(frame, account)
        if not symbols:
            return {}
        inputs = [_features(frame, k, account, self.spec) for k in symbols]
        x = torch.tensor(inputs, dtype=torch.float32, device=self.device)[:, None, :]
        memory = None
        if self.spec["recurrent"]:
            zero = x.new_zeros(self.spec["width"])
            pairs = [self.memory.get(k, (zero, zero)) for k in symbols]
            memory = tuple(torch.stack(tensors)[None, :, :] for tensors in zip(*pairs))
        (logits, values), after = self.algorithm.Execute(x, memory)
        check(logits.shape == (len(symbols), 1, 2) and bool(torch.isfinite(logits).all()))
        if values is not None:
            check(values.shape == (len(symbols), 1) and bool(torch.isfinite(values).all()))
        if after is not None:
            check(self.spec["recurrent"] and len(after) == 2)
            for i, symbol in enumerate(symbols):
                self.memory[symbol] = tuple(t[0, i].clone() for t in after)
        logs = logits[:, 0].log_softmax(-1).tolist()
        baselines = values[:, 0].tolist() if values is not None else [0.] * len(symbols)
        return {key: (inputs[i], logs[i], baselines[i]) for i, key in enumerate(symbols)}

    def allowed(self, frame, account, symbol):
        if frame.get("warmup") or symbol in account["pending"]:
            return False
        return not (self.spec["account"]["session_mode"] == "intraday" and
                    (frame.get("liquidate") or frame.get("session_end")))

    def choose(self, symbol, account, logs, rng=None):
        held = account["positions"].get(symbol, 0)
        raw = int(logs[1] > logs[0]) if rng is None else int(rng.random() < math.exp(logs[1]))
        target = self.spec["account"]["lot"] if raw else 0
        # A partially filled long is already long. Do not implicitly top it up.
        if raw and held:
            target = held
        self.last[symbol] = dict(held=held, raw=raw, target=target, log_probs=logs)
        return target


class Predictor(_Streams):
    def __init__(self, algorithm, spec, device, fingerprint):
        super().__init__(algorithm, spec, device)
        self.fingerprint = fingerprint

    def __call__(self, frame, account):
        actions = {}
        for symbol, (_, logs, _) in self.observe(frame, account).items():
            if self.allowed(frame, account, symbol):
                target = self.choose(symbol, account, logs)
                if target != account["positions"].get(symbol, 0):
                    actions[symbol] = target
        return actions

    def save(self):
        return seal("memory", policy=self.fingerprint, ts=self.ts,
                    streams={k: [pack(t) for t in pair] for k, pair in self.memory.items()})

    def restore(self, snapshot):
        verify(snapshot, "memory", ("policy", "ts", "streams"))
        check(snapshot["policy"] == self.fingerprint)
        if snapshot["ts"] is not None:
            _int(snapshot["ts"])
        saved = snapshot["streams"]
        check(type(saved) is dict and (not saved or self.spec["recurrent"]))
        memory = {}
        for symbol, pair in saved.items():
            check(type(symbol) is str and symbol and type(pair) is list and len(pair) == 2)
            memory[symbol] = tuple(unpack(t, (self.spec["width"],), self.device) for t in pair)
        self.ts, self.memory, self.last = snapshot["ts"], memory, {}
        return self


def predictor(algorithm, policy, device="cpu"):
    verify(policy, "policy", ("spec", "model"))
    check(device in ("cpu", "cuda") and (device == "cpu" or torch.cuda.is_available()))
    spec = policy["spec"]
    check(type(spec) is dict and {"market_dim", "width", "account"} <= spec.keys())
    expected = _contract(algorithm, spec["market_dim"], spec["width"], normalize_config(spec["account"]))
    check(digest(spec) == digest(expected))
    # Multiple backtests may share the same project instance, but never its memory or weights.
    memo = {id(algorithm.net): None} if hasattr(algorithm, "net") else {}
    algorithm = deepcopy(algorithm, memo)
    with torch.random.fork_rng(devices=[]):
        algorithm.net = ActorCritic(spec, inference=True).to(device).eval()
    load_model(algorithm.net, policy["model"])
    algorithm.net.requires_grad_(False)
    return Predictor(algorithm, expected, device, policy["sha256"])


def _sample(frames, cfg, rng, intraday):
    """Sample only a symbol or an interval. Never permute bars inside an episode."""
    start, stop, symbol = 0, len(frames), None
    warm = sum(1 for f in frames if f.get("warmup"))

    def candidates(frame):
        if intraday and (frame.get("liquidate") or frame.get("session_end")):
            return set()
        return set(frame["candidates"]).intersection(frame["bars"])

    if cfg["sampler"] == "random_symbol":
        symbols = sorted({k for f in frames[warm:-1] for k in candidates(f)})
        check(bool(symbols))
        symbol = rng.choice(symbols)
    elif cfg["sampler"] == "random_window":
        length = min(cfg["window"], len(frames) - warm)
        # The last row is settlement only. Restrict starts to windows with
        # a decision opportunity. Never use future returns to select a window.
        prefix = [0]
        for frame in frames[warm:]:
            prefix.append(prefix[-1] + bool(candidates(frame)))
        starts = [i for i in range(len(prefix) - length) if prefix[i + length - 1] > prefix[i]]
        check(bool(starts), "의사결정이 가능한 연속 구간이 없습니다.")
        start = rng.choice(starts)
        stop = start + warm + length
    selected = []
    for i, frame in enumerate(frames[start:stop]):
        item = {**frame, "warmup": i < warm, "reset": not i or frame.get("reset", False)}
        if symbol is not None:
            item["candidates"] = [symbol] if symbol in frame["candidates"] else []
            for key in ("bars", "inputs"):
                item[key] = {symbol: frame[key][symbol]} if symbol in frame[key] else {}
            item["corporate_actions"] = [e for e in frame.get("corporate_actions", [])
                                         if e["symbol"] == symbol]
        selected.append(item)
    return selected, dict(start=start, stop=stop, symbol=symbol, truncated=stop < len(frames))


@dataclass
class _Row:
    features: list
    ts: int
    tick: int
    value: float
    raw: int | None = None
    logp: float = 0.
    reward: float = 0.
    duration: int = 1
    advantage: float = 0.


def _rollout(algorithm, spec, frames, device, rng, truncated, pretrain):
    """Collect transitions and old-policy log probabilities exactly once per update."""
    streams = _Streams(algorithm, spec, device)
    portfolio = Portfolio(spec["account"])
    traces = defaultdict(list)
    pending = {}
    bootstraps = {}
    segment = 0
    for t, frame in enumerate(frames):
        terminal = t == len(frames) - 1
        reset = frame["reset"]
        if frame["warmup"]:
            account = portfolio.account()
            account["ts"] = frame["ts"]
        else:
            account = portfolio.advance(frame)
        observed = streams.observe(frame, account)
        # Attribute each symbol's net change up to the next decision, including
        # partial fills, failed exits and compulsory reductions on the way.
        for symbol in list(pending):
            eligible = symbol in observed and streams.allowed(frame, account, symbol)
            if not (terminal or reset or eligible):
                continue
            row, held, contribution = pending.pop(symbol)
            change = _contribution(portfolio, symbol) - contribution
            transition = RewardTransition(symbol, row.ts, frame["ts"], held, row.raw,
                                          account["positions"].get(symbol, 0), change,
                                          spec["account"]["capital"])
            row.reward = number(algorithm.Reward(transition))
            row.duration = t - row.tick
            if terminal and truncated and not reset and symbol in observed:
                bootstraps[segment, symbol] = observed[symbol][2]
        if terminal:
            break
        if reset:
            segment += 1
        actions = {}
        for symbol, (features, logs, value) in observed.items():
            row = _Row(features, frame["ts"], t, value)
            traces[segment, symbol].append(row)
            if not streams.allowed(frame, account, symbol):
                continue
            if pretrain:
                # A supervised label is available only within this training slice.
                following = frames[t + 1]["bars"].get(symbol)
                if following:
                    row.raw = int(following["close"] > following["open"])
                continue
            target = streams.choose(symbol, account, logs, rng)
            held = account["positions"].get(symbol, 0)
            row.raw = streams.last[symbol]["raw"]
            row.logp = logs[row.raw]
            pending[symbol] = row, held, _contribution(portfolio, symbol)
            if target != held:
                actions[symbol] = target
        if not frame["warmup"]:
            portfolio.submit(actions)

    check(not pending)
    for key, trace in traces.items():
        future, gae = bootstraps.get(key, 0.), 0.
        for row in reversed(trace):
            if row.raw is None:
                continue
            residual = row.reward + _GAMMA ** row.duration * future - row.value
            gae = residual + (_GAMMA * _LAMBDA) ** row.duration * gae
            row.advantage, future = gae, row.value
    return list(traces.values()), portfolio.summary(), len(bootstraps)


def _update(algorithm, optimizer, traces, cfg, pretrain):
    """Recompute the contiguous LSTM history from zero at each declared boundary."""
    device = cfg["device"]
    # A single long stream must not force hundreds of tiny streams to use
    # the same padded length. Bucketing bounds padded observations to < 2x.
    buckets = defaultdict(list)
    for trace in traces:
        if any(r.raw is not None for r in trace):
            buckets[len(trace).bit_length()].append(trace)
    rows, batches = [], []
    for sequences in buckets.values():
        x = nn.utils.rnn.pad_sequence(
            [torch.tensor([r.features for r in seq], dtype=torch.float32) for seq in sequences],
            batch_first=True).to(device)
        indices = []
        for b, seq in enumerate(sequences):
            for t, row in enumerate(seq):
                if row.raw is not None:
                    indices.append((b, t))
                    rows.append(row)
        b, t = torch.tensor(indices, device=device).T
        batches.append((x, b, t))
    check(bool(rows), "선택한 학습 구간에 의사결정 가능한 전이가 없습니다.")
    # Mask out padding, warm-up, pending orders and forced exits from the loss.
    actions = torch.tensor([r.raw for r in rows], device=device)
    data = torch.tensor([(r.logp, r.advantage, r.advantage + r.value) for r in rows],
                        device=device, dtype=torch.float32)
    old, advantages, returns = data.unbind(1)
    if len(rows) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    losses = []
    for _ in range(cfg["update_epochs"]):
        scores, baselines = [], []
        for x, b, t in batches:
            (logits, estimates), _ = algorithm.Execute(x, None)
            scores.append(logits[b, t])
            baselines.append(estimates[b, t])
        selected = torch.cat(scores)
        if pretrain:
            loss = F.cross_entropy(selected, actions)
        else:
            logp = selected.log_softmax(-1)
            ratio = (logp.gather(1, actions[:, None]).squeeze(1) - old).exp()
            clipped = ratio.clamp(1 - _CLIP, 1 + _CLIP)
            surrogate = torch.minimum(ratio * advantages, clipped * advantages)
            cost = (torch.cat(baselines) - returns).square().mean()
            entropy = -(logp.exp() * logp).sum(-1).mean()
            loss = -surrogate.mean() + 0.5 * cost - 0.01 * entropy
        check(bool(torch.isfinite(loss)), "PPO 손실 값이 유한하지 않습니다.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(algorithm.net.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    return dict(steps=len(rows), loss=sum(losses) / len(losses),
                reward=sum(r.reward for r in rows))


@dataclass(frozen=True)
class _Context:
    frames: tuple
    config: dict
    spec: dict
    resume: dict | None
    progress: object


def _changed(net, before):
    changed = defaultdict(int)
    for name, p in net.named_parameters():
        changed[name.split(".")[0]] += int((p.detach() != before[name]).sum())
    return dict(changed)


def _parameters(net):
    return {k: v.detach().clone() for k, v in net.named_parameters()}


class PPOTrainer(TrainerBase):
    """Save at complete rollout boundaries. No stale on-policy batch survives."""
    minimum_epochs = 1

    def __init__(self, algorithm):
        self.algorithm = algorithm

    def stage(self, epoch):
        return "ppo"

    def SaveState(self, ctx):
        return seal("checkpoint", done=len(self.history), epochs=ctx.config["epochs"],
                    recipe=self.recipe, history=deepcopy(self.history),
                    model=model_state(self.algorithm.net),
                    optimizer=optimizer_state(self.algorithm.net, self.optimizer),
                    rng=rng_state(self.rng, ctx.config["device"]))

    def RestoreState(self, ctx):
        data = ctx.resume
        verify(data, "checkpoint", ("done", "epochs", "recipe", "history", "model", "optimizer", "rng"))
        done = _int(data["done"], 1, ctx.config["epochs"])
        check(data["recipe"] == self.recipe and type(data["epochs"]) is int
              and data["epochs"] == ctx.config["epochs"])
        check(type(data["history"]) is list and len(data["history"]) == done)
        self.history = deepcopy(data["history"])
        steps = {k: 0 for k, _ in self.algorithm.net.named_parameters()}
        for epoch, item in enumerate(self.history):
            check(type(item) is dict and item.get("stage") == self.stage(epoch))
            _int(item.get("steps"), 1)
            number(item.get("loss"))
            for name in steps:
                if item["stage"] == "pretrain" and name.startswith("critic."):
                    continue
                if item["stage"] == "freeze" and name.startswith("encoder."):
                    continue
                steps[name] += ctx.config["update_epochs"]
        load_model(self.algorithm.net, data["model"])
        load_optimizer(self.algorithm.net, self.optimizer, data["optimizer"], steps)
        load_rng(self.rng, data["rng"], ctx.config["device"])

    def Train(self, ctx):
        cfg, net = ctx.config, self.algorithm.net
        check(cfg["epochs"] >= self.minimum_epochs, "단계별 학습에는 에폭이 3회 이상 필요합니다.")
        self.rng = random.Random(cfg["seed"])
        self.optimizer = torch.optim.Adam(net.parameters(), lr=3e-4, foreach=False)
        self.history = []
        self.recipe = digest([cfg, ctx.spec, ctx.frames, type(self).__qualname__,
                              type(self.algorithm).__module__, type(self.algorithm).__qualname__])
        initial = _parameters(net)
        if ctx.resume is not None:
            self.RestoreState(ctx)
        for epoch in range(len(self.history), cfg["epochs"]):
            frames, sample = _sample(ctx.frames, cfg, self.rng,
                                     ctx.spec["account"]["session_mode"] == "intraday")
            stage = self.stage(epoch)
            net.encoder.requires_grad_(stage != "freeze")
            before = _parameters(net)
            traces, report, bootstraps = _rollout(
                self.algorithm, ctx.spec, frames, cfg["device"], self.rng,
                sample["truncated"], stage == "pretrain")
            stats = _update(self.algorithm, self.optimizer, traces, cfg, stage == "pretrain")
            stats.update(stage=stage, changed=_changed(net, before), trades=report["trades"],
                         return_pct=report["return_pct"], bootstraps=bootstraps, sample=sample)
            self.history.append(stats)
            if ctx.progress is not None:
                ctx.progress(epoch + 1, cfg["epochs"], self.SaveState(ctx), deepcopy(stats))
        policy = seal("policy", spec=ctx.spec, model=model_state(net, actor_only=True))
        return dict(policy=policy, metrics=dict(epochs=len(self.history), history=self.history,
                    steps=sum(s["steps"] for s in self.history), loss=self.history[-1]["loss"],
                    changed_weights=sum(_changed(net, initial).values())))


class StagedTrainer(PPOTrainer):
    """One supervised epoch, one PPO epoch with frozen encoder, then full PPO."""
    minimum_epochs = 3

    def stage(self, epoch):
        return ("pretrain", "freeze", "finetune")[min(epoch, 2)]


class PPOAlgorithm(RLAlgorithmBase):
    recurrent = False
    trainer = PPOTrainer
    input_spec = None

    def GetInputSpec(self):
        return self.input_spec

    def CreateTrainer(self):
        return self.trainer(self)

    def Execute(self, observation, memory):
        return self.net(observation, memory)

    def Reward(self, transition):
        return 100. * transition.net_change / transition.capital


def train(algorithm, frames, account, training, *, resume=None, progress=None):
    """The caller passes only a sealed training slice. Evaluation never runs here."""
    frames, cfg = _frames(frames), _settings(training)
    config = normalize_config(account)
    check(all(type(f.get("inputs")) is dict for f in frames))
    row = next((r for f in frames for r in f["inputs"].values()), None)
    check(type(row) is list)
    spec = _contract(algorithm, len(row), cfg["width"], config)
    check(issubclass(algorithm.trainer, PPOTrainer))
    context = _Context(frames, cfg, spec, resume, progress)
    devices = [0] if cfg["device"] == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.set_num_threads(cfg["threads"])
        torch.random.default_generator.manual_seed(cfg["seed"])
        if devices:
            torch.cuda.manual_seed(cfg["seed"])
        algorithm.net = ActorCritic(spec).to(cfg["device"]).train()
        return algorithm.Learn(context)
