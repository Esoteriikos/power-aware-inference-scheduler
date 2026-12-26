"""CPU backend: a small language model through ONNX Runtime, power from a
`cpu_power` provider, thread count as the clock knob.

The model is SmolLM2-135M-Instruct exported to ONNX with a KV cache
(int8 weights, float activations). Prompts are random token ids of the
requested length and generation runs for exactly the requested number of
tokens, ignoring end-of-sequence, so the workload controls the shape of
every request. The output text is irrelevant: what is measured is the power
and the time per step.

Continuous batching: each active request has its own rows in the KV cache
arrays. New requests are prefilled together, left-padded to a common prompt
length, then merged into the existing cache by left-padding along the
sequence axis. Finished requests are dropped by row selection.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .base import Backend, Capabilities
from .cpu_power import PowerProvider, pick_provider

DEFAULT_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_FILE = "onnx/model_int8.onnx"
DEFAULT_DIR = Path("models/smollm2-135m")


def fetch_model(model_dir: Path = DEFAULT_DIR, repo: str = DEFAULT_REPO) -> Path:
    from huggingface_hub import hf_hub_download

    for f in (DEFAULT_FILE, "config.json"):
        hf_hub_download(repo, f, local_dir=str(model_dir))
    return model_dir / DEFAULT_FILE


def thread_levels(max_threads: int | None = None) -> list[float]:
    n = max_threads or os.cpu_count() or 1
    levels = [1]
    while levels[-1] * 2 < n:
        levels.append(levels[-1] * 2)
    if levels[-1] != n:
        levels.append(n)
    return [float(x) for x in levels]


class CPUBackend(Backend):
    def __init__(
        self,
        model_path: str | Path | None = None,
        max_batch: int = 16,
        threads: list[float] | None = None,
        provider: str | None = None,
        vocab_size: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self._ort = ort
        self.model_path = Path(model_path) if model_path else DEFAULT_DIR / DEFAULT_FILE
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"{self.model_path} not found; run `powersched fetch-model` first"
            )
        self._sessions: dict[int, ort.InferenceSession] = {}
        levels = threads or thread_levels()
        self._threads = int(max(levels))
        self._session(self._threads)  # load once to read shapes
        self.provider: PowerProvider | None = pick_provider(provider)
        self.caps = Capabilities(
            name="cpu",
            max_batch=max_batch,
            clock_levels=levels,
            clock_unit="threads",
            power_source=self.provider.description if self.provider else None,
        )
        self.vocab_size = vocab_size or 49152
        self._rng = np.random.default_rng(0)
        # state
        self._ids: list[int] = []
        self._kv: list[np.ndarray] = []  # per layer: key, value interleaved [b, h, T, d]
        self._mask = np.zeros((0, 0), dtype=np.int64)
        self._last = np.zeros((0,), dtype=np.int64)

    # -- session / shapes --------------------------------------------------
    def _session(self, threads: int):
        s = self._sessions.get(threads)
        if s is None:
            so = self._ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            so.graph_optimization_level = self._ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.log_severity_level = 3
            s = self._ort.InferenceSession(
                str(self.model_path), so, providers=["CPUExecutionProvider"]
            )
            self._sessions[threads] = s
            if not hasattr(self, "_kv_names"):
                self._introspect(s)
        return s

    def _introspect(self, s) -> None:
        inputs = {i.name: i for i in s.get_inputs()}
        self._kv_names = [n for n in inputs if n.startswith("past_key_values")]
        self._kv_names.sort(key=lambda n: (int(n.split(".")[1]), n.endswith("value")))
        shape = inputs[self._kv_names[0]].shape
        self._n_heads = int(shape[1])
        self._head_dim = int(shape[3])
        self._kv_dtype = np.float16 if "float16" in inputs[self._kv_names[0]].type else np.float32
        self._has_pos = "position_ids" in inputs
        outputs = [o.name for o in s.get_outputs()]
        self._present_names = [n.replace("past_key_values", "present") for n in self._kv_names]
        missing = [n for n in self._present_names if n not in outputs]
        if missing:
            raise RuntimeError(f"model lacks present outputs {missing[:2]}")

    # -- knobs -------------------------------------------------------------
    def set_clock(self, level: float) -> None:
        self._threads = int(level)
        self._session(self._threads)

    def clock(self) -> float:
        return float(self._threads)

    def read_power(self) -> float | None:
        return self.provider.read() if self.provider else None

    # -- helpers -----------------------------------------------------------
    def _empty_kv(self, b: int) -> list[np.ndarray]:
        return [
            np.zeros((b, self._n_heads, 0, self._head_dim), dtype=self._kv_dtype)
            for _ in self._kv_names
        ]

    def _run(self, ids: np.ndarray, mask: np.ndarray, kv: list[np.ndarray]):
        feeds = {"input_ids": ids, "attention_mask": mask}
        if self._has_pos:
            pos = np.cumsum(mask, axis=1) - 1
            pos = np.clip(pos[:, -ids.shape[1] :], 0, None).astype(np.int64)
            feeds["position_ids"] = pos
        for n, arr in zip(self._kv_names, kv, strict=True):
            feeds[n] = arr
        outs = self._session(self._threads).run(["logits", *self._present_names], feeds)
        logits = outs[0]
        present = list(outs[1:])
        return logits, present

    @staticmethod
    def _left_pad_seq(kv: list[np.ndarray], mask: np.ndarray, target: int):
        pad = target - mask.shape[1]
        if pad <= 0:
            return kv, mask
        kv = [np.pad(a, ((0, 0), (0, 0), (pad, 0), (0, 0))) for a in kv]
        mask = np.pad(mask, ((0, 0), (pad, 0)))
        return kv, mask

    # -- steps -------------------------------------------------------------
    def prefill(self, ids: list[int], prompt_lens: list[int]) -> float:
        if len(self._ids) + len(ids) > self.caps.max_batch:
            raise ValueError("batch exceeds max_batch")
        t0 = time.perf_counter()
        n = len(ids)
        lmax = max(prompt_lens)
        tok = np.zeros((n, lmax), dtype=np.int64)
        mask = np.zeros((n, lmax), dtype=np.int64)
        for r, plen in enumerate(prompt_lens):
            tok[r, lmax - plen :] = self._rng.integers(1, self.vocab_size, size=plen)
            mask[r, lmax - plen :] = 1
        logits, present = self._run(tok, mask, self._empty_kv(n))
        last = np.argmax(logits[:, -1, :], axis=-1).astype(np.int64)
        if self._ids:
            target = max(self._mask.shape[1], lmax)
            old_kv, old_mask = self._left_pad_seq(self._kv, self._mask, target)
            new_kv, new_mask = self._left_pad_seq(present, mask, target)
            self._kv = [
                np.concatenate([a, b_], axis=0) for a, b_ in zip(old_kv, new_kv, strict=True)
            ]
            self._mask = np.concatenate([old_mask, new_mask], axis=0)
            self._last = np.concatenate([self._last, last])
        else:
            self._kv, self._mask, self._last = present, mask, last
        self._ids.extend(ids)
        return time.perf_counter() - t0

    def decode(self) -> float:
        b = len(self._ids)
        if b == 0:
            return 0.0
        t0 = time.perf_counter()
        mask = np.concatenate([self._mask, np.ones((b, 1), dtype=np.int64)], axis=1)
        logits, present = self._run(self._last.reshape(b, 1), mask, self._kv)
        self._last = np.argmax(logits[:, -1, :], axis=-1).astype(np.int64)
        self._kv, self._mask = present, mask
        return time.perf_counter() - t0

    def remove(self, ids: list[int]) -> None:
        drop = set(ids)
        keep = np.asarray([i not in drop for i in self._ids], dtype=bool)
        self._ids = [i for i in self._ids if i not in drop]
        if not self._ids:
            self._kv, self._mask = [], np.zeros((0, 0), dtype=np.int64)
            self._last = np.zeros((0,), dtype=np.int64)
            return
        self._kv = [a[keep] for a in self._kv]
        self._mask = self._mask[keep]
        self._last = self._last[keep]
        # trim leading columns that are padding for every remaining row
        lead = int(np.argmax(self._mask.any(axis=0))) if self._mask.any() else 0
        if lead > 0:
            self._kv = [a[:, :, lead:, :] for a in self._kv]
            self._mask = self._mask[:, lead:]

    def active_count(self) -> int:
        return len(self._ids)
