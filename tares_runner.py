from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from evaluation_metrics import checked_aggregate_score, ogbench_success_flag


# ============================================================
# Utilities
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state(device):
    name, keys, position, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), position, has_gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def trim_after_checkpoint(path: Path, step: int) -> None:
    if not path.exists():
        return
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        keys = reader.fieldnames
        rows = [r for r in reader if r.get("step", "").isdigit() and int(r["step"]) <= step]
    if not keys:
        raise ValueError(f"Empty or invalid CSV: {path}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float))
    tmp.replace(path)


def append_csv(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for p, tp in zip(source.parameters(), target.parameters()):
            tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)


def grad_norm(parameters) -> float:
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            total += float(p.grad.detach().square().sum())
    return math.sqrt(total)


def finite_float(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


@contextmanager
def frozen_parameters(module: nn.Module):
    """Freeze parameter gradients while preserving input/action derivatives."""
    params = list(module.parameters())
    flags = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)


def autograd_list(loss: Tensor, params, *, retain_graph: bool = False):
    params = list(params)
    grads = torch.autograd.grad(
        loss,
        params,
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True,
    )
    return [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads)]


def list_dot(xs, ys) -> Tensor:
    if not xs:
        return torch.zeros(())
    return sum((x * y).sum() for x, y in zip(xs, ys))


def list_norm(xs) -> Tensor:
    return torch.sqrt(list_dot(xs, xs).clamp_min(0.0))


def assign_gradients(params, grads) -> None:
    for p, g in zip(params, grads):
        p.grad = g.detach().clone()


# ============================================================
# Official-equation-faithful GFP modules (PyTorch port)
# ============================================================

class MLP(nn.Module):
    """GELU MLP matching the released GFP/FQL architecture shape."""
    def __init__(self, in_dim: int, out_dim: int, hidden: int, depth: int, *, layer_norm: bool):
        super().__init__()
        self.hidden = nn.ModuleList()
        d = in_dim
        for _ in range(depth):
            self.hidden.append(nn.Linear(d, hidden))
            d = hidden
        self.output = nn.Linear(d, out_dim)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(depth)]) if layer_norm else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in [*self.hidden, self.output]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.hidden):
            x = F.gelu(layer(x))
            if self.layer_norms is not None:
                x = self.layer_norms[i](x)
        return self.output(x)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: Tensor) -> Tensor:
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        half = self.dim // 2
        if half <= 1:
            return t
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=t.dtype)
            * (-math.log(10000.0) / float(half - 1))
        )
        args = t * freqs
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


class OneStepActor(nn.Module):
    """GFP one-step actor A(s,z). Output is clipped only where the released code clips it."""
    def __init__(self, state_dim: int, action_dim: int, hidden: int, depth: int):
        super().__init__()
        self.action_dim = action_dim
        self.net = MLP(state_dim + action_dim, action_dim, hidden, depth, layer_norm=False)

    def forward(self, state: Tensor, noise: Tensor) -> Tensor:
        return self.net(torch.cat([state, noise], dim=-1))


class FlowVelocity(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int, depth: int, time_dim: int = 64):
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.net = MLP(state_dim + action_dim + time_dim, action_dim, hidden, depth, layer_norm=False)

    def forward(self, state: Tensor, action_t: Tensor, t: Tensor) -> Tensor:
        return self.net(torch.cat([state, action_t, self.time_emb(t)], dim=-1))


class QHead(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int, depth: int):
        super().__init__()
        self.net = MLP(state_dim + action_dim, 1, hidden, depth, layer_norm=True)

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        return self.net(torch.cat([state, action], dim=-1)).squeeze(-1)


class TwinCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int, depth: int):
        super().__init__()
        self.q1 = QHead(state_dim, action_dim, hidden, depth)
        self.q2 = QHead(state_dim, action_dim, hidden, depth)

    def forward(self, state: Tensor, action: Tensor) -> Tuple[Tensor, Tensor]:
        return self.q1(state, action), self.q2(state, action)


def q_aggregate(critic: TwinCritic, state: Tensor, action: Tensor, rule: str) -> Tensor:
    q1, q2 = critic(state, action)
    if rule == "min":
        return torch.minimum(q1, q2)
    if rule == "mean":
        return 0.5 * (q1 + q2)
    if rule == "max":
        return torch.maximum(q1, q2)
    raise ValueError(f"unknown q aggregation: {rule}")


def value_options(
    critic: TwinCritic,
    obs: Tensor,
    actor_actions: Optional[Tensor],
    flow_actions: Optional[Tensor],
    *,
    rule: str,
    q_rule: str,
) -> Tensor:
    if rule == "actor":
        assert actor_actions is not None
        return q_aggregate(critic, obs, actor_actions, q_rule)
    if rule in {"vabc", "flow"}:
        assert flow_actions is not None
        return q_aggregate(critic, obs, flow_actions, q_rule)
    assert actor_actions is not None and flow_actions is not None
    qa = q_aggregate(critic, obs, actor_actions, q_rule)
    qf = q_aggregate(critic, obs, flow_actions, q_rule)
    if rule == "min":
        return torch.minimum(qa, qf)
    if rule == "mean":
        return 0.5 * (qa + qf)
    if rule == "max":
        return torch.maximum(qa, qf)
    raise ValueError(f"unknown value aggregation: {rule}")


def flow_sample(flow: FlowVelocity, state: Tensor, noise: Tensor, steps: int) -> Tensor:
    action = noise
    dt = 1.0 / float(steps)
    # Released GFP uses Euler time i/K.
    for i in range(int(steps)):
        t = torch.full((*state.shape[:-1], 1), i / float(steps), device=state.device, dtype=state.dtype)
        action = action + dt * flow(state, action, t)
    return action.clamp(-1.0, 1.0)


# ============================================================
# Hyperchaotic Lorenz transition probes
# ============================================================

class LorenzProbeBank:
    """Bounded deterministic probes. No claim that the probe is environment noise."""
    def __init__(
        self,
        *,
        steps: int = 100_000,
        burn_in: int = 2_000,
        dt: float = 0.005,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        eta: float = -1.0,
        initial=(1.0, 1.0, 1.0, 0.5),
        delay_lag: int = 7,
        stride: int = 13,
    ) -> None:
        self.delay_lag = int(delay_lag)
        self.stride = int(stride)
        self.cursor = 0

        def field(x):
            xx, yy, zz, ww = x
            return np.asarray([
                sigma * (yy - xx),
                xx * (rho - zz) - yy,
                xx * yy - beta * zz,
                -yy * zz + eta * ww,
            ], np.float64)

        x = np.asarray(initial, np.float64)
        traj = np.empty((steps + burn_in, 4), np.float64)
        for i in range(len(traj)):
            k1 = field(x)
            k2 = field(x + 0.5 * dt * k1)
            k3 = field(x + 0.5 * dt * k2)
            k4 = field(x + dt * k3)
            x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            if not np.all(np.isfinite(x)):
                raise FloatingPointError("Lorenz probe integration diverged")
            traj[i] = x
        traj = traj[burn_in:]
        traj = (traj - traj.mean(0, keepdims=True)) / np.maximum(traj.std(0, keepdims=True), 1e-8)
        scale = np.maximum(np.quantile(np.abs(traj), 0.995, axis=0, keepdims=True), 1e-8)
        self.stream = np.clip(traj / scale, -1.0, 1.0).reshape(-1).astype(np.float32)

    def sample(self, batch: int, dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        max_delay = (dim - 1) * self.delay_lag
        available = len(self.stream) - max_delay - 1
        starts = (self.cursor + self.stride * np.arange(batch, dtype=np.int64)) % available
        offsets = self.delay_lag * np.arange(dim, dtype=np.int64)
        vals = self.stream[starts[:, None] + offsets[None, :]]
        self.cursor = int((self.cursor + self.stride * batch) % available)
        return torch.as_tensor(vals, device=device, dtype=dtype)


class IIDProbeBank:
    """Deterministic bounded probe stream used only for matched ablations."""
    def __init__(self, *, kind: str, steps: int = 100_000, seed: int = 0, delay_lag: int = 7, stride: int = 13):
        if kind not in {"gaussian", "uniform"}:
            raise ValueError(kind)
        self.delay_lag = int(delay_lag)
        self.stride = int(stride)
        self.cursor = 0
        rng = np.random.default_rng(int(seed) + (9137 if kind == "gaussian" else 19139))
        n = max(int(steps) * 4, 10_000)
        if kind == "gaussian":
            raw = rng.normal(size=n).astype(np.float64)
            scale = max(float(np.quantile(np.abs(raw), 0.995)), 1e-8)
            raw = np.clip(raw / scale, -1.0, 1.0)
        else:
            raw = rng.uniform(-1.0, 1.0, size=n)
        self.stream = raw.astype(np.float32)

    def sample(self, batch: int, dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        max_delay = (dim - 1) * self.delay_lag
        available = len(self.stream) - max_delay - 1
        starts = (self.cursor + self.stride * np.arange(batch, dtype=np.int64)) % available
        offsets = self.delay_lag * np.arange(dim, dtype=np.int64)
        vals = self.stream[starts[:, None] + offsets[None, :]]
        self.cursor = int((self.cursor + self.stride * batch) % available)
        return torch.as_tensor(vals, device=device, dtype=dtype)


# ============================================================
# Dataset loading
# ============================================================

@contextmanager
def dataset_cache_lock(name: str):
    root = os.environ.get("CATS_DATASET_LOCK_DIR", "").strip()
    if not root:
        yield
        return
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    key = re.sub(r"-singletask-task\d+-v0$", "", name)
    key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
    fh = (root_path / (key + ".lock")).open("a+")
    try:
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except Exception:
            pass
        yield
    finally:
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        fh.close()


def detect_suite(name: str) -> str:
    if name.startswith("toy-"):
        return "toy"
    if "singletask" in name or name.startswith("ogbench:"):
        return "ogbench"
    return "d4rl"


class ToyLinearEnv:
    def __init__(self, state_dim=5, action_dim=2, horizon=40, seed=0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        self.A = (0.93 * np.eye(state_dim)).astype(np.float32)
        self.B = self.rng.normal(0, 0.2, (state_dim, action_dim)).astype(np.float32)
        self.goal = np.linspace(-0.4, 0.4, state_dim).astype(np.float32)
        self.action_space = type("Box", (), {"low": -np.ones(action_dim, np.float32), "high": np.ones(action_dim, np.float32)})()
        self.observation_space = type("Box", (), {"shape": (state_dim,)})()
        self.spec = type("Spec", (), {"max_episode_steps": horizon})()
        self.t = 0
        self.s = np.zeros(state_dim, np.float32)

    def reset(self, seed=None, **kwargs):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.s = self.rng.normal(0, 0.4, self.state_dim).astype(np.float32)
        return self.s.copy(), {}

    def step(self, action):
        a = np.asarray(action, np.float32).clip(-1, 1)
        ns = self.A @ self.s + self.B @ a + 0.01 * self.rng.normal(size=self.state_dim)
        reward = -float(np.square(ns - self.goal).mean() + 0.02 * np.square(a).mean())
        self.s = ns.astype(np.float32)
        self.t += 1
        truncated = self.t >= self.horizon
        success = float(np.linalg.norm(self.s - self.goal) < 0.35)
        return self.s.copy(), reward, False, truncated, {"success": success}

    def close(self):
        pass


def make_toy_dataset(seed=0, n=12_000):
    env = ToyLinearEnv(seed=seed)
    rows = {k: [] for k in ["observations", "actions", "rewards", "next_observations", "terminals", "masks"]}
    s, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 11)
    for i in range(n):
        a = np.tanh(-0.45 * s[:2] + 0.35 * rng.normal(size=2)).astype(np.float32)
        ns, r, terminated, truncated, _ = env.step(a)
        rows["observations"].append(s)
        rows["actions"].append(a)
        rows["rewards"].append(r)
        rows["next_observations"].append(ns)
        rows["terminals"].append(float(terminated or truncated))
        rows["masks"].append(float(not terminated))
        s = ns
        if terminated or truncated:
            s, _ = env.reset(seed=seed + i + 1)
    data = {k: np.asarray(v, np.float32) for k, v in rows.items()}
    split = int(0.9 * n)
    return env, {k: v[:split] for k, v in data.items()}, {k: v[split:] for k, v in data.items()}


def _ogbench_cache_roots():
    roots = []
    explicit = os.environ.get("OGBENCH_DATA_DIR", "").strip()
    if explicit:
        roots.append(Path(explicit).expanduser())
    roots.extend([
        Path.home() / ".ogbench",
        Path.home() / ".cache" / "ogbench",
        Path.home() / "ogbench",
        Path.cwd() / "datasets",
        Path.cwd() / "data",
    ])
    out, seen = [], set()
    for root in roots:
        try:
            key = str(root.resolve())
        except Exception:
            key = str(root)
        if key not in seen:
            out.append(root)
            seen.add(key)
    return out


def _matches_ogbench_family(path: Path, name: str) -> bool:
    family = name.split("-singletask")[0]
    tokens = {
        family.lower(),
        family.lower().replace("-", "_"),
        family.lower().replace("_", "-"),
    }
    hay = str(path).lower().replace("\\", "/")
    hay_u = hay.replace("-", "_")
    return any(t in hay or t.replace("-", "_") in hay_u for t in tokens)


def _archive_is_valid(path: Path) -> bool:
    try:
        if path.suffix.lower() == ".npz":
            obj = np.load(path, allow_pickle=False)
            try:
                _ = obj.files
                if obj.files:
                    # Force one array header/read; truncated downloads can pass ZipFile construction.
                    _ = np.asarray(obj[obj.files[0]]).shape
            finally:
                obj.close()
            return True
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                return zf.testzip() is None
    except (zipfile.BadZipFile, EOFError, OSError, ValueError):
        return False
    return True


def _purge_corrupt_ogbench_archives(name: str) -> int:
    """Remove only matching, invalid .npz/.zip cache files."""
    removed = 0
    for root in _ogbench_cache_roots():
        if not root.exists():
            continue
        for pattern in ("*.npz", "*.zip"):
            for path in root.rglob(pattern):
                if not _matches_ogbench_family(path, name):
                    continue
                if _archive_is_valid(path):
                    continue
                try:
                    path.unlink()
                    removed += 1
                    print(f"[cache repair] removed corrupt OGBench cache file: {path}", flush=True)
                except OSError as exc:
                    print(f"[cache repair] could not remove {path}: {exc}", flush=True)
    return removed


def _ogbench_version_tuple():
    try:
        from importlib import metadata
        text = metadata.version("ogbench")
    except Exception:
        return (0, 0, 0), "unknown"
    nums = [int(x) for x in re.findall(r"\d+", text)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums), text


def load_raw_dataset(name: str, seed: int):
    suite = detect_suite(name)
    if suite == "toy":
        env, train, val = make_toy_dataset(seed=seed)
        return env, train, val, suite
    with dataset_cache_lock(name):
        if suite == "ogbench":
            import ogbench
            env_name = name.split(":", 1)[1] if name.startswith("ogbench:") else name
            version_tuple, version_text = _ogbench_version_tuple()
            # Official GFP pins ogbench<1.2. Under that protocol the keyword
            # success_timing is not accepted, so we do not pass it.
            kwargs = dict(compact_dataset=False)
            if version_tuple >= (1, 2, 0):
                kwargs["success_timing"] = "post"
            print(f"[ogbench] version={version_text}; env={env_name}; kwargs={kwargs}", flush=True)

            def make_ogbench():
                return ogbench.make_env_and_datasets(env_name, **kwargs)

            try:
                env, train, val = make_ogbench()
            except (zipfile.BadZipFile, EOFError, OSError, ValueError) as exc:
                removed = _purge_corrupt_ogbench_archives(env_name)
                print(
                    f"[cache repair] {type(exc).__name__} for {env_name}; removed={removed}; retrying once",
                    flush=True,
                )
                env, train, val = make_ogbench()
            train = {k: np.asarray(v) for k, v in train.items() if isinstance(v, (np.ndarray, list, tuple))}
            val = {k: np.asarray(v) for k, v in val.items() if isinstance(v, (np.ndarray, list, tuple))}
            return env, train, val, suite
        import gym
        import d4rl  # noqa: F401
        env = gym.make(name)
        data = {k: np.asarray(v) for k, v in d4rl.qlearning_dataset(env).items()}
        return env, data, None, suite


@dataclass
class TensorBatch:
    state: Tensor
    action: Tensor
    reward: Tensor
    next_state: Tensor
    mask: Tensor
    terminal: Tensor


@dataclass
class DatasetArrays:
    state: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    next_state: np.ndarray
    mask: np.ndarray
    terminal: np.ndarray
    action_low: np.ndarray
    action_high: np.ndarray
    transition_rms: np.ndarray
    name: str
    suite: str

    @property
    def size(self):
        return int(len(self.state))

    def sample(self, batch_size: int, device: torch.device) -> TensorBatch:
        idx = np.random.randint(0, self.size, size=int(batch_size))
        def tt(x):
            return torch.as_tensor(x[idx], device=device, dtype=torch.float32)
        return TensorBatch(tt(self.state), tt(self.action), tt(self.reward), tt(self.next_state), tt(self.mask), tt(self.terminal))


def _action_bounds(env, action_dim: int):
    low = np.asarray(getattr(env.action_space, "low", -np.ones(action_dim)), np.float32).reshape(-1)
    high = np.asarray(getattr(env.action_space, "high", np.ones(action_dim)), np.float32).reshape(-1)
    low = np.where(np.isfinite(low), low, -1.0).astype(np.float32)
    high = np.where(np.isfinite(high), high, 1.0).astype(np.float32)
    return low, high


def normalize_action(action, low, high):
    span = np.maximum(high - low, 1e-6)
    return np.clip(2.0 * (action - low) / span - 1.0, -1.0, 1.0).astype(np.float32)


def denormalize_action(action, low, high):
    action = np.asarray(action)
    return (low + 0.5 * (action + 1.0) * (high - low)).clip(low, high).astype(np.float32)


def prepare_dataset(env, raw: Dict[str, np.ndarray], suite: str, name: str) -> DatasetArrays:
    state = np.asarray(raw["observations"], np.float32)
    action = np.asarray(raw["actions"], np.float32)
    reward = np.asarray(raw["rewards"], np.float32).reshape(-1, 1)
    next_state = np.asarray(raw["next_observations"], np.float32)
    terminal = np.asarray(raw.get("terminals", np.zeros(len(state))), np.float32).reshape(-1, 1)
    if suite == "ogbench" and "masks" in raw:
        mask = np.asarray(raw["masks"], np.float32).reshape(-1, 1)
    else:
        mask = (1.0 - terminal).astype(np.float32)
    if suite == "d4rl" and name.startswith("antmaze-"):
        reward = reward - 1.0
    low, high = _action_bounds(env, action.shape[-1])
    action = normalize_action(action, low, high)
    transition_rms = np.sqrt(np.mean(np.square(next_state - state), axis=0) + 1e-6).astype(np.float32)
    return DatasetArrays(
        state=state,
        action=action,
        reward=reward,
        next_state=next_state,
        mask=mask,
        terminal=terminal,
        action_low=low,
        action_high=high,
        transition_rms=transition_rms,
        name=name,
        suite=suite,
    )


# ============================================================
# Evaluation
# ============================================================

def env_reset(env, seed: int):
    try:
        out = env.reset(seed=seed)
    except TypeError:
        try:
            env.seed(seed)
        except Exception:
            pass
        out = env.reset()
    return out if isinstance(out, tuple) else (out, {})


def env_step(env, action):
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
    else:
        obs, reward, done, info = out
        terminated, truncated = bool(done), False
    return obs, float(reward), bool(terminated), bool(truncated), info


def evaluate_policy(env, ds: DatasetArrays, actor: OneStepActor, *, episodes: int, seed: int, device: torch.device):
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("Evaluation episode count must be a positive integer")
    actor_was = actor.training
    actor.eval()
    returns, successes = [], []
    rng = np.random.default_rng(seed + 19)
    try:
        with torch.no_grad():
            for ep in range(int(episodes)):
                obs, _ = env_reset(env, seed + ep)
                total, success, done, guard = 0.0, 0.0, False, 0
                max_steps = int(getattr(getattr(env, "spec", None), "max_episode_steps", 0) or 10_000)
                while not done and guard < max_steps + 5:
                    s = torch.as_tensor(np.asarray(obs, np.float32), device=device).unsqueeze(0)
                    z = torch.as_tensor(rng.normal(size=(1, actor.action_dim)), device=device, dtype=torch.float32)
                    a_norm = actor(s, z).clamp(-1.0, 1.0)[0].cpu().numpy()
                    a = denormalize_action(a_norm, ds.action_low, ds.action_high)
                    obs, reward, terminated, truncated, info = env_step(env, a)
                    if not math.isfinite(reward):
                        raise ValueError("Evaluation returned a nonfinite reward")
                    total += reward
                    done = terminated or truncated
                    guard += 1
                    if ds.suite == "ogbench":
                        if isinstance(info, dict) and isinstance(info.get("success"), np.generic):
                            info = {**info, "success": info["success"].item()}
                        success = max(success, ogbench_success_flag(info))
                    elif isinstance(info, dict):
                        success = max(success, finite_float(info.get("success", 0.0), 0.0))
                    if ds.suite == "d4rl" and ds.name.startswith("antmaze-") and reward > 0:
                        success = max(success, 1.0)
                if not done:
                    raise ValueError("Evaluation episode exceeded its horizon without terminating")
                if not math.isfinite(total):
                    raise ValueError("Evaluation episode returned a nonfinite total")
                returns.append(total)
                successes.append(success)
    finally:
        actor.train(actor_was)
    raw_return = float(np.mean(returns))
    if ds.suite == "d4rl":
        score = float(env.get_normalized_score(raw_return)) * 100.0
        if not math.isfinite(score):
            raise ValueError("D4RL normalized return is not finite")
    elif ds.suite == "ogbench":
        score = float(np.mean(successes)) * 100.0
    else:
        score = raw_return
    return {"score": score, "raw_return": raw_return, "success_rate": float(np.mean(successes)) * 100.0}


# ============================================================
# Training
# ============================================================

def _pulse_schedule(step: int, start: int, end: int, maximum: float) -> float:
    if step <= start or step >= end or end <= start:
        return 0.0
    u = (step - start) / float(end - start)
    return float(maximum * math.sin(math.pi * u) ** 2)


def _huber_positive(x: Tensor) -> Tensor:
    """Huber penalty for x>=0 with unit transition."""
    return torch.where(x <= 1.0, 0.5 * x.square(), x - 0.5)


def _critic_twin_values(critic: TwinCritic, state: Tensor, action: Tensor):
    with frozen_parameters(critic):
        return critic(state, action)


def train(job: Dict[str, Any]):
    name = job["dataset"]
    method = job["method"]
    seed = int(job["seed"])
    output = Path(job["output"])
    from paper import json_text, same_config, validate_checkpoint, validate_job
    config = validate_job(job)
    config_text = json_text(config)
    if (not same_config(json.loads((output / "job.json").read_text()), job)
            or (output / "final.json").exists()):
        raise ValueError("Refusing a mismatched or already finalized job")
    if not (output / "checkpoint.pt").exists() and any(
        (output / f).exists() for f in ("metrics.csv", "training_metrics.csv")
    ):
        raise ValueError("Existing metrics without checkpoint; start a clean output directory")
    atomic_json(output / "config.json", job)

    set_seed(seed)
    if not torch.cuda.is_available() and job.get("require_gpu", True):
        raise RuntimeError("CUDA is required but unavailable")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    env, raw, _val, suite = load_raw_dataset(name, seed)
    ds = prepare_dataset(env, raw, suite, name)
    state_dim, action_dim = ds.state.shape[-1], ds.action.shape[-1]
    profile = dict(job["profile"])
    atomic_json(output / "resolved_profile.json", profile)

    hidden = int(job["hidden"])
    depth = int(job["depth"])
    actor = OneStepActor(state_dim, action_dim, hidden, depth).to(device)
    flow = FlowVelocity(state_dim, action_dim, hidden, depth, int(job["time_dim"])).to(device)
    critic = TwinCritic(state_dim, action_dim, hidden, depth).to(device)
    target_critic = TwinCritic(state_dim, action_dim, hidden, depth).to(device)
    target_critic.load_state_dict(critic.state_dict())
    target_critic.requires_grad_(False)

    # A single Adam over disjoint parameter blocks matches the released optimizer
    # organization. We manually assign module-wise gradients to reproduce the
    # released stop-gradient paths and prevent actor Q loss from updating critic.
    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(flow.parameters()) + list(critic.parameters()),
        lr=float(job["lr"]),
    )
    actor_params = list(actor.parameters())
    flow_params = list(flow.parameters())
    critic_params = list(critic.parameters())

    if method == "gaussian_amplitude":
        probe = IIDProbeBank(kind="gaussian", steps=int(job["probe_steps"]), seed=seed)
    elif method == "uniform_amplitude":
        probe = IIDProbeBank(kind="uniform", steps=int(job["probe_steps"]), seed=seed)
    else:
        probe = LorenzProbeBank(steps=int(job["probe_steps"]), burn_in=int(job["probe_burn_in"]))
    transition_rms = torch.as_tensor(ds.transition_rms, device=device, dtype=torch.float32)

    steps = int(job["steps"])
    batch_size = int(profile["batch_size"])
    discount = float(profile["discount"])
    flow_steps = int(profile["flow_steps"])
    q_rule = str(profile["q_agg"])
    target_rule = str(profile["target_agg"])
    guidance_rule = str(profile["guidance_agg"])
    alpha = float(profile["alpha"])
    eta = float(profile["eta_temperature"])
    tau = float(job["tau"])

    allowed_methods = {
        "tares",
        "no_projection",
        "persistent_auxiliary",
        "gaussian_amplitude",
        "uniform_amplitude",
        "auxiliary_off",
    }
    if method not in allowed_methods:
        raise ValueError(f"Unsupported ablation method: {method}")
    r3 = method != "auxiliary_off"
    projection_enabled = method != "no_projection"
    persistent_auxiliary = method == "persistent_auxiliary"
    calibration_start = int(job["calibration_start"])
    calibration_end = int(job["calibration_end"])
    active_end = int(job["active_end"])
    probe_radius = float(job["probe_radius"])
    budget_multiplier = float(job["budget_multiplier"])
    budget_ema_beta = float(job["budget_ema_beta"])
    min_tangent_budget = float(job["min_tangent_budget"])
    lambda_max = float(job["lambda_max"]) if r3 else 0.0
    auxiliary_grad_ratio = float(job["auxiliary_grad_ratio"])
    safety_margin = float(job["safety_margin"])
    safety_temperature = float(job["safety_temperature"])
    max_residual = float(job["max_residual"])
    min_probe_rms = float(job["min_probe_rms"])
    min_gate_mass = float(job["min_gate_mass"])
    probe_denominator_floor = float(job["probe_denominator_floor"])

    budget_q75_ema = float("nan")
    tangent_budget = float("nan")
    budget_frozen = False

    metrics_path = output / "metrics.csv"
    train_metrics_path = output / "training_metrics.csv"
    checkpoint_path = output / "checkpoint.pt"
    start_step = 0

    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        validate_checkpoint(ckpt, config, device.type)
        if not 0 <= int(ckpt["step"]) <= steps:
            raise ValueError("Invalid checkpoint step")
        actor.load_state_dict(ckpt["actor"])
        flow.load_state_dict(ckpt["flow"])
        critic.load_state_dict(ckpt["critic"])
        target_critic.load_state_dict(ckpt["target_critic"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        probe.cursor = int(ckpt.get("probe_cursor", 0))
        budget_q75_ema = float(ckpt.get("budget_q75_ema", float("nan")))
        tangent_budget = float(ckpt.get("tangent_budget", float("nan")))
        budget_frozen = bool(ckpt.get("budget_frozen", False))
        trim_after_checkpoint(metrics_path, start_step)
        trim_after_checkpoint(train_metrics_path, start_step)
        restore_rng(ckpt["rng_state"], device)
        print(f"[resume] {name} {method} from step {start_step}", flush=True)

    def save_checkpoint(step: int):
        tmp = checkpoint_path.with_suffix(".tmp")
        torch.save({
            "actor": actor.state_dict(),
            "flow": flow.state_dict(),
            "critic": critic.state_dict(),
            "target_critic": target_critic.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "job_config": config,
            "device_type": device.type,
            "rng_state": rng_state(device),
            "probe_cursor": probe.cursor,
            "budget_q75_ema": budget_q75_ema,
            "tangent_budget": tangent_budget,
            "budget_frozen": budget_frozen,
        }, tmp)
        tmp.replace(checkpoint_path)

    eval_every = int(job["eval_every"])
    eval_episodes = int(job["eval_episodes"])
    final_eval_episodes = int(job["final_eval_episodes"])
    eval_seed = int(job["eval_seed"])
    log_every = int(job["log_every"])
    save_every = int(job["save_every"])
    t0 = time.time()
    last_diag: Dict[str, Any] = {}
    last_eval_result: Optional[Dict[str, Any]] = None

    for step in range(start_step + 1, steps + 1):
        batch = ds.sample(batch_size, device)
        z = torch.randn((batch_size, action_dim), device=device)

        # ----- Critic target, released GFP aggregation semantics -----
        with torch.no_grad():
            next_actor = None if target_rule in {"vabc", "flow"} else actor(batch.next_state, z).clamp(-1.0, 1.0)
            # Released default target_use_next=False for the VaBC branch.
            flow_condition = batch.state
            next_flow = None if target_rule == "actor" else flow_sample(flow, flow_condition, z, flow_steps)
            next_q = value_options(
                target_critic,
                batch.next_state,
                next_actor,
                next_flow,
                rule=target_rule,
                q_rule=q_rule,
            )
            target_q = batch.reward.squeeze(-1) + discount * batch.mask.squeeze(-1) * next_q
        q1, q2 = critic(batch.state, batch.action)
        critic_loss = 0.5 * (q1 - target_q).square().mean() + 0.5 * (q2 - target_q).square().mean()

        # ----- Repaired GFP actor paths -----
        actor_action_raw = actor(batch.state, z)
        with torch.no_grad():
            flow_anchor = flow_sample(flow, batch.state, z, flow_steps)
        distill_loss = (actor_action_raw - flow_anchor).square().mean()
        actor_action = actor_action_raw.clamp(-1.0, 1.0)
        # Current critic parameters are constants for actor loss, while dQ/da remains.
        with frozen_parameters(critic):
            q_actor = q_aggregate(critic, batch.state, actor_action, q_rule)
        q_loss = -q_actor.mean()
        lam = 1.0 / q_actor.detach().abs().mean().clamp_min(1e-6)
        q_loss = lam * q_loss
        actor_base_loss = alpha * distill_loss + q_loss

        # ----- GFP value-aware behavior flow matching -----
        x0 = torch.randn_like(batch.action)
        t = torch.rand((batch_size, 1), device=device)
        xt = (1.0 - t) * x0 + t * batch.action
        velocity_target = batch.action - x0
        velocity_pred = flow(batch.state, xt, t)
        flow_error = (velocity_pred - velocity_target).square().mean(dim=-1)
        if eta == 0.0:
            guidance = torch.ones_like(flow_error)
        else:
            with torch.no_grad():
                g_actor = None if guidance_rule in {"vabc", "flow"} else actor_action
                g_flow = None if guidance_rule == "actor" else flow_anchor
                q_ref = value_options(
                    target_critic,
                    batch.state,
                    g_actor,
                    g_flow,
                    rule=guidance_rule,
                    q_rule=q_rule,
                )
                q_data = q_aggregate(target_critic, batch.state, batch.action, q_rule)
                logits = ((lam / eta) * (q_data - q_ref)).clamp(-60.0, 60.0)
                guidance = torch.sigmoid(logits)
        vabc_loss = (guidance.detach() * flow_error).mean()

        # ----- TARES -----
        # PATH = Projected Antithetic Transition-tangent Homotopy.
        tangent_cost = torch.zeros((), device=device)
        excess_loss = torch.zeros((), device=device)
        gate_mass = torch.zeros((), device=device)
        residual_norm = torch.zeros((), device=device)
        lcb_gap_mean = torch.zeros((), device=device)
        probe_rms_mean = torch.zeros((), device=device)
        batch_q75 = float("nan")
        schedule_lambda = 0.0
        lambda_eff = 0.0
        grad_cos_before = float("nan")
        grad_cos_after = float("nan")
        aux_grad_norm_value = 0.0
        projected_aux_grad_norm_value = 0.0
        path_computed = False

        # During calibration we measure the geometry but apply no intervention.
        need_path_geometry = r3 and step >= calibration_start and (step < active_end or persistent_auxiliary)
        if need_path_geometry:
            path_computed = True
            chaos_amp = probe.sample(batch_size, 1, device, batch.state.dtype).abs()
            direction_std = ((batch.next_state - batch.state) / transition_rms.clamp_min(1e-3)).clamp(-3.0, 3.0)
            direction_rms = direction_std.square().mean(dim=-1, keepdim=True).sqrt()
            direction_std = direction_std / direction_rms.clamp_min(1.0)
            normalized_probe = probe_radius * chaos_amp * direction_std
            probe_delta = normalized_probe * transition_rms
            probe_rms = normalized_probe.square().mean(dim=-1).sqrt()
            probe_rms_mean = probe_rms.mean()
            plus_state = batch.state + probe_delta
            minus_state = batch.state - probe_delta

            plus_actor_raw = actor(plus_state, z)
            minus_actor_raw = actor(minus_state, z)
            with torch.no_grad():
                plus_flow = flow_sample(flow, plus_state, z, flow_steps)
                minus_flow = flow_sample(flow, minus_state, z, flow_steps)
            residual_clean = actor_action_raw - flow_anchor
            residual_plus = plus_actor_raw - plus_flow
            residual_minus = minus_actor_raw - minus_flow
            central_delta = residual_plus - residual_minus

            denominator = 4.0 * normalized_probe.square().mean(dim=-1).clamp_min(probe_denominator_floor ** 2)
            per_cost = central_delta.square().mean(dim=-1) / denominator
            per_residual_norm = torch.stack([
                residual_clean.square().mean(dim=-1).sqrt(),
                residual_plus.square().mean(dim=-1).sqrt(),
                residual_minus.square().mean(dim=-1).sqrt(),
            ], dim=0).max(dim=0).values
            residual_norm = per_residual_norm.mean()
            batch_q75 = float(torch.quantile(per_cost.detach(), 0.75))

            # Calibrate a frozen task-relative tangent budget under pure GFP updates.
            if calibration_start <= step <= calibration_end and not budget_frozen:
                if not math.isfinite(budget_q75_ema):
                    budget_q75_ema = batch_q75
                else:
                    budget_q75_ema = budget_ema_beta * budget_q75_ema + (1.0 - budget_ema_beta) * batch_q75
                if step >= calibration_end:
                    tangent_budget = max(min_tangent_budget, budget_multiplier * budget_q75_ema)
                    budget_frozen = True
                    print(
                        f"[TARES budget frozen] step={step} q75_ema={budget_q75_ema:.6g} budget={tangent_budget:.6g}",
                        flush=True,
                    )

            if step > calibration_end and not budget_frozen:
                fallback = batch_q75 if math.isfinite(batch_q75) else min_tangent_budget
                tangent_budget = max(min_tangent_budget, budget_multiplier * fallback)
                budget_q75_ema = fallback
                budget_frozen = True

            with torch.no_grad():
                # Twin-critic lower confidence gap across clean and antithetic states.
                state_action_pairs = [
                    (batch.state, actor_action, flow_anchor),
                    (plus_state, plus_actor_raw.clamp(-1.0, 1.0), plus_flow),
                    (minus_state, minus_actor_raw.clamp(-1.0, 1.0), minus_flow),
                ]
                gaps = []
                for st, aa, fa in state_action_pairs:
                    q1a, q2a = target_critic(st, aa)
                    q1f, q2f = target_critic(st, fa)
                    gaps.extend([q1a - q1f, q2a - q2f])
                lcb_gap = torch.stack(gaps, dim=0).min(dim=0).values
                lcb_gap_mean = lcb_gap.mean()
                safety_gate = torch.sigmoid((lcb_gap + safety_margin) / max(safety_temperature, 1e-6))
                radius_gate = (per_residual_norm <= max_residual).float()
                transition_gate = (probe_rms >= min_probe_rms).float()
                gate = safety_gate * radius_gate * transition_gate
            gate_mass = gate.mean()
            tangent_cost = (gate * per_cost).sum() / gate.sum().clamp_min(1.0)

            if budget_frozen and math.isfinite(tangent_budget):
                relative_excess = F.relu(per_cost / max(tangent_budget, min_tangent_budget) - 1.0)
                per_penalty = _huber_positive(relative_excess)
                excess_loss = (gate * per_penalty).sum() / gate.sum().clamp_min(1.0)
            if persistent_auxiliary:
                schedule_lambda = lambda_max if step > calibration_end else 0.0
            else:
                schedule_lambda = _pulse_schedule(step, calibration_end, active_end, lambda_max)

        # ----- Exact module-wise gradient paths -----
        optimizer.zero_grad(set_to_none=True)
        critic_grads = autograd_list(critic_loss, critic_params)
        flow_grads = autograd_list(vabc_loss, flow_params)

        active_aux = bool(
            r3
            and path_computed
            and budget_frozen
            and schedule_lambda > 0.0
            and float(gate_mass.detach()) >= min_gate_mass
            and float(excess_loss.detach()) > 0.0
        )
        actor_base_grads = autograd_list(actor_base_loss, actor_params, retain_graph=active_aux)
        actor_base_norm = list_norm(actor_base_grads)
        actor_update_grads = actor_base_grads

        if active_aux:
            aux_grads = autograd_list(excess_loss, actor_params)
            aux_norm = list_norm(aux_grads)
            aux_grad_norm_value = float(aux_norm.detach())
            base_sq = list_dot(actor_base_grads, actor_base_grads)
            dot_before = list_dot(aux_grads, actor_base_grads)
            denom_cos = (aux_norm * actor_base_norm).clamp_min(1e-12)
            grad_cos_before = float((dot_before / denom_cos).detach())
            # Exact half-space projection when the GFP actor gradient is nonzero.
            # If the base gradient is numerically zero, suppress the auxiliary update
            # so the method falls back to GFP rather than dividing by a tiny norm.
            if not projection_enabled:
                projected = aux_grads
            elif float(base_sq.detach()) > 1e-20:
                coeff = torch.minimum(dot_before, torch.zeros_like(dot_before)) / base_sq
                projected = [h - coeff * g for h, g in zip(aux_grads, actor_base_grads)]
            else:
                projected = [torch.zeros_like(h) for h in aux_grads]
            projected_norm = list_norm(projected)
            projected_aux_grad_norm_value = float(projected_norm.detach())
            grad_cos_after = float((list_dot(projected, actor_base_grads) / (projected_norm * actor_base_norm).clamp_min(1e-12)).detach())
            norm_cap = auxiliary_grad_ratio * float(actor_base_norm.detach()) / max(float(projected_norm.detach()), 1e-12)
            lambda_eff = min(schedule_lambda, norm_cap)
            actor_update_grads = [g + float(lambda_eff) * h for g, h in zip(actor_base_grads, projected)]

        assign_gradients(critic_params, critic_grads)
        assign_gradients(flow_params, flow_grads)
        assign_gradients(actor_params, actor_update_grads)
        actor_gn = float(list_norm(actor_update_grads).detach())
        actor_base_gn = float(actor_base_norm.detach())
        flow_gn = float(list_norm(flow_grads).detach())
        critic_gn = float(list_norm(critic_grads).detach())
        optimizer.step()
        soft_update(critic, target_critic, tau)

        total_loss_for_log = critic_loss.detach() + vabc_loss.detach() + actor_base_loss.detach() + float(lambda_eff) * excess_loss.detach()
        if step % log_every == 0 or step == steps:
            last_diag = {
                "step": step,
                "total_loss_proxy": float(total_loss_for_log),
                "critic_loss": float(critic_loss.detach()),
                "vabc_loss": float(vabc_loss.detach()),
                "distill_loss": float(distill_loss.detach()),
                "q_loss": float(q_loss.detach()),
                "q_scale_lambda": float(lam.detach()),
                "guidance_mean": float(guidance.mean()),
                "guidance_gt_05": float((guidance > 0.5).float().mean()),
                "actor_base_grad_norm": actor_base_gn,
                "actor_update_grad_norm": actor_gn,
                "flow_grad_norm": flow_gn,
                "critic_grad_norm": critic_gn,
                "path_tangent_cost": float(tangent_cost.detach()),
                "path_excess_loss": float(excess_loss.detach()),
                "path_budget_q75_batch": batch_q75,
                "path_budget_q75_ema": budget_q75_ema,
                "path_tangent_budget": tangent_budget,
                "path_budget_frozen": int(budget_frozen),
                "path_gate_mass": float(gate_mass.detach()),
                "path_schedule_lambda": float(schedule_lambda),
                "path_lambda_eff": float(lambda_eff),
                "path_aux_grad_norm": aux_grad_norm_value,
                "path_projected_aux_grad_norm": projected_aux_grad_norm_value,
                "path_grad_cos_before": grad_cos_before,
                "path_grad_cos_after": grad_cos_after,
                "path_residual_norm": float(residual_norm.detach()),
                "path_lcb_gap": float(lcb_gap_mean.detach()),
                "path_probe_rms": float(probe_rms_mean.detach()),
                "elapsed_sec": time.time() - t0,
            }
            append_csv(train_metrics_path, last_diag)
            print("[train]", name, method, last_diag, flush=True)

        if step % eval_every == 0 or step == steps:
            ep_count = eval_episodes if step < steps else final_eval_episodes
            ev = evaluate_policy(env, ds, actor, episodes=ep_count, seed=eval_seed, device=device)
            row = {
                "step": step,
                "dataset": name,
                "suite": suite,
                "method": method,
                "seed": seed,
                "eval_episodes": ep_count,
                "job_config": config_text,
                "score_kind": job["score_kind"],
                **ev,
                "elapsed_sec": time.time() - t0,
            }
            append_csv(metrics_path, row)
            last_eval_result = dict(ev)
            print("[eval]", row, flush=True)

        if step % save_every == 0 or step == steps:
            save_checkpoint(step)

    final_eval = last_eval_result
    if final_eval is None:
        with metrics_path.open(newline="") as f:
            found = [row for row in csv.DictReader(f) if int(row["step"]) == steps]
        if len(found) != 1 or found[0].get("job_config") != config_text:
            raise ValueError("Final checkpoint is missing its unique evaluation")
        final_eval = {k: float(found[0][k]) for k in ("score", "raw_return", "success_rate")}
    checked_aggregate_score(final_eval, job["score_kind"], final_eval_episodes)
    try:
        from importlib import metadata as _metadata
        ogbench_version = _metadata.version("ogbench") if suite == "ogbench" else None
    except Exception:
        ogbench_version = None
    result = {
        "dataset": name,
        "suite": suite,
        "method": method,
        "seed": seed,
        "steps": steps,
        "eval_episodes": final_eval_episodes,
        "job_config": config,
        "score_kind": job["score_kind"],
        **final_eval,
        "elapsed_sec": time.time() - t0,
        "device": str(device),
        "ogbench_version": ogbench_version,
        "ogbench_protocol": "official GFP ogbench<1.2" if suite == "ogbench" else None,
        "dataset_size": ds.size,
        "obs_dim": state_dim,
        "action_dim": action_dim,
        "profile": profile,
        "gradient_path_repair": {
            "critic_from_bellman_only": True,
            "flow_from_vabc_only": True,
            "actor_q_uses_frozen_current_critic": True,
            "shared_global_gradient_clip": False,
        },
        "r3_path_config": {
            "enabled": r3,
            "calibration_start": calibration_start,
            "calibration_end": calibration_end,
            "active_end": active_end,
            "probe_radius": probe_radius,
            "budget_multiplier": budget_multiplier,
            "final_tangent_budget": tangent_budget,
            "lambda_max": lambda_max,
            "auxiliary_grad_ratio": auxiliary_grad_ratio,
            "safety_margin": safety_margin,
            "safety_temperature": safety_temperature,
            "max_residual": max_residual,
            "projection_enabled": projection_enabled,
            "persistent_auxiliary": persistent_auxiliary,
            "probe_kind": {"gaussian_amplitude": "gaussian", "uniform_amplitude": "uniform", "auxiliary_off": None}.get(method, "lorenz"),
        },
        "last_training": last_diag,
    }
    atomic_json(output / "final.json", result)
    try:
        env.close()
    except Exception:
        pass
    print("[done]", result, flush=True)
    return result


def preflight_dataset(name: str) -> None:
    env, raw, _val, suite = load_raw_dataset(name, seed=0)
    try:
        n = len(raw["observations"])
        print(f"[dataset preflight] PASS name={name} suite={suite} transitions={n}", flush=True)
    finally:
        try:
            env.close()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job")
    parser.add_argument("--preflight-dataset")
    args = parser.parse_args()
    if args.preflight_dataset:
        preflight_dataset(args.preflight_dataset)
        return
    if not args.job:
        parser.error("--job is required unless --preflight-dataset is used")
    train(json.loads(Path(args.job).read_text()))


if __name__ == "__main__":
    main()
