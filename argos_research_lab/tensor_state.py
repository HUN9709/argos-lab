"""Strict JSON transport for finite float32 tensors. No executable deserializer."""
from array import array
import base64
import hashlib
import json
import math
import sys

import torch


def check(ok, message="학습 자료 또는 저장 상태의 규격이 일치하지 않습니다."):
    if not ok:
        raise ValueError(message)


def number(value):
    check(type(value) in (int, float) and -1e20 <= value <= 1e20)
    return float(value)


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def seal(kind, **fields):
    data = {"schema": 1, "kind": kind, **fields}
    return {**data, "sha256": digest(data)}


def verify(data, kind, fields):
    check(type(data) is dict and set(data) == {"schema", "kind", "sha256", *fields})
    check(type(data["schema"]) is int and data["schema"] == 1 and data["kind"] == kind)
    check(data["sha256"] == digest({k: v for k, v in data.items() if k != "sha256"}),
          "저장한 텐서의 지문이 다릅니다.")


def pack(tensor):
    check(tensor.dtype == torch.float32 and bool(torch.isfinite(tensor).all()))
    values = array("f", tensor.detach().cpu().flatten().tolist())
    if sys.byteorder != "little":
        values.byteswap()
    return base64.b64encode(values).decode("ascii")


def unpack(payload, shape, device):
    size = math.prod(shape) * 4
    check(type(payload) is str and len(payload) == 4 * ((size + 2) // 3))
    raw = base64.b64decode(payload, validate=True)
    check(len(raw) == size and base64.b64encode(raw).decode("ascii") == payload)
    values = array("f", raw)
    if sys.byteorder != "little":
        values.byteswap()
    result = torch.frombuffer(values, dtype=torch.float32).view(shape)
    check(bool(torch.isfinite(result).all()))
    return result.to(device)


def model_state(net, *, actor_only=False):
    return {name: pack(p) for name, p in net.named_parameters()
            if not actor_only or not name.startswith("critic.")}


def load_model(net, state):
    check(type(state) is dict and state.keys() == net.state_dict().keys())
    parameters = {k: unpack(state[k], p.shape, p.device) for k, p in net.named_parameters()}
    net.load_state_dict(parameters, strict=True)


def optimizer_state(net, optimizer):
    moments = {}
    for name, p in net.named_parameters():
        if p in optimizer.state:
            m = optimizer.state[p]
            moments[name] = {"step": int(m["step"].item()), "mean": pack(m["exp_avg"]),
                             "square": pack(m["exp_avg_sq"])}
    return moments


def load_optimizer(net, optimizer, saved, steps):
    check(type(saved) is dict and set(saved) == {k for k, v in steps.items() if v})
    for name, p in net.named_parameters():
        if name not in saved:
            continue
        item = saved[name]
        check(type(item) is dict and set(item) == {"step", "mean", "square"})
        check(type(item["step"]) is int and item["step"] == steps[name])
        square = unpack(item["square"], p.shape, p.device)
        check(bool((square >= 0).all()))
        optimizer.state[p] = dict(step=torch.tensor(float(item["step"])),
                                  exp_avg=unpack(item["mean"], p.shape, p.device),
                                  exp_avg_sq=square)


def rng_state(rng, device):
    def encode(state):
        return base64.b64encode(bytes(state.tolist())).decode("ascii")

    version, values, cached = rng.getstate()
    check(cached is None)
    return dict(version=version, values=list(values), torch=encode(torch.get_rng_state()),
                cuda=encode(torch.cuda.get_rng_state()) if device == "cuda" else None)


def load_rng(rng, state, device):
    check(type(state) is dict and set(state) == {"version", "values", "torch", "cuda"})
    check(type(state["version"]) is int and state["version"] == rng.getstate()[0])
    values = state["values"]
    check(type(values) is list and len(values) == len(rng.getstate()[1])
          and all(type(v) is int and 0 <= v < 2**32 for v in values) and values[-1] <= 624)
    rng.setstate((state["version"], tuple(values), None))

    def decode(text, expected):
        check(type(text) is str and len(text) <= 2 * expected.numel())
        raw = base64.b64decode(text, validate=True)
        check(len(raw) == expected.numel())
        return torch.tensor(list(raw), dtype=torch.uint8)

    torch.set_rng_state(decode(state["torch"], torch.get_rng_state()))
    if device == "cuda":
        torch.cuda.set_rng_state(decode(state["cuda"], torch.cuda.get_rng_state()))
    else:
        check(state["cuda"] is None)
