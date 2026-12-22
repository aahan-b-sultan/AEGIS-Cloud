"""ONNX Runtime inference for range-Doppler classification."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from app.core.config import get_settings
from app.services.preprocess import normalize_sequence

logger = logging.getLogger(__name__)
settings = get_settings()

_DLL_HANDLES: list[object] = []


def _cuda_dll_directories() -> list[Path]:
    """Locate CUDA/cuDNN DLL folders shipped with PyTorch or nvidia pip wheels."""
    if os.name != "nt":
        return []
    candidates: list[Path] = []
    try:
        import importlib.util

        spec = importlib.util.find_spec("torch")
        if spec and spec.submodule_search_locations:
            candidates.append(
                Path(next(iter(spec.submodule_search_locations))) / "lib"
            )
    except Exception:
        pass
    try:
        import site

        for site_dir in site.getsitepackages():
            nvidia = Path(site_dir) / "nvidia"
            if nvidia.exists():
                candidates.extend(nvidia.glob("*/bin"))
    except Exception:
        pass
    for variable in ("CUDA_PATH", "CUDA_HOME"):
        value = os.environ.get(variable)
        if value:
            candidates.append(Path(value) / "bin")
    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        try:
            resolved = str(path.resolve())
        except OSError:
            continue
        if resolved not in seen and path.is_dir():
            seen.add(resolved)
            unique.append(path)
    return unique


def _configure_windows_cuda_dlls() -> None:
    """Make PyTorch-bundled CUDA 12 / cuDNN 9 libraries visible to ONNX Runtime."""
    if os.name != "nt" or _DLL_HANDLES:
        return
    for directory in _cuda_dll_directories():
        try:
            _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
        except OSError:
            continue
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
        logger.debug("Registered CUDA DLL directory: %s", directory)


@dataclass
class Prediction:
    label: str
    raw_label: str
    confidence: float
    probabilities: dict[str, float]
    entropy: float
    is_threat: bool
    is_uncertain: bool
    inference_ms: float
    model_version: str


class OnnxRadarEngine:
    def __init__(
        self,
        model_path: Path,
        metadata_path: Path,
        provider: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found at {self.model_path}. "
                "Run `python -m ml.export_onnx --sequence 1` after training."
            )
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Model metadata not found at {self.metadata_path}."
            )

        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.classes = list(self.metadata["classes"])
        self.sequence_length = int(self.metadata["input"]["sequence_length"])
        self.in_channels = int(self.metadata["input"]["channels"])
        self.abs_min = float(self.metadata["normalization"]["abs_min"])
        self.abs_max = float(self.metadata["normalization"]["abs_max"])
        self.temperature = float(self.metadata.get("temperature", 1.0))
        uncertainty = self.metadata.get("uncertainty", {})
        self.uncertainty_threshold = float(
            uncertainty.get("max_prob_threshold", 0.0)
        )
        entropy_threshold = uncertainty.get("entropy_threshold")
        self.entropy_threshold = (
            float(entropy_threshold) if entropy_threshold is not None else None
        )
        self.model_version = str(
            self.metadata.get("model_version", self.model_path.stem)
        )

        _configure_windows_cuda_dlls()
        self.session, self.provider = self._create_session(provider)
        self.input_name = self.session.get_inputs()[0].name
        self._lock = threading.Lock()
        self._warmup()

    def _create_session(self, provider: str) -> tuple[ort.InferenceSession, str]:
        available = ort.get_available_providers()
        requested = provider.lower()
        if requested in {"auto", "cuda", "gpu"}:
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        options.inter_op_num_threads = 1
        if providers[0] == "CPUExecutionProvider":
            options.intra_op_num_threads = max(1, min(8, os.cpu_count() or 1))
        else:
            options.intra_op_num_threads = 1

        try:
            session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=providers
            )
        except Exception as exc:
            if providers[0] == "CUDAExecutionProvider":
                logger.warning("CUDA provider failed (%s); falling back to CPU", exc)
                options.intra_op_num_threads = max(
                    1, min(8, os.cpu_count() or 1)
                )
                session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
            else:
                raise

        active = session.get_providers()[0]
        logger.info("ONNX Runtime provider: %s", active)
        return session, active

    def _warmup(self) -> None:
        dummy = np.zeros(
            (1, self.in_channels, 11, 61), dtype=np.float32
        )
        with self._lock:
            for _ in range(3):
                self.session.run(None, {self.input_name: dummy})

    def info(self) -> dict:
        return {
            "loaded": True,
            "model_version": self.model_version,
            "provider": self.provider,
            "metadata": self.metadata,
            "error": None,
        }

    def predict(self, sequence: np.ndarray) -> Prediction:
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.ndim == 2:
            sequence = sequence[None, ...]
        if sequence.shape[0] < self.sequence_length:
            pad = np.repeat(
                sequence[:1], self.sequence_length - sequence.shape[0], axis=0
            )
            sequence = np.concatenate([pad, sequence], axis=0)
        elif sequence.shape[0] > self.sequence_length:
            sequence = sequence[-self.sequence_length :]

        x = normalize_sequence(sequence, self.abs_min, self.abs_max)
        if x.shape[0] != self.in_channels:
            raise ValueError(
                f"Model expects {self.in_channels} channels, got {x.shape[0]}"
            )
        x = np.expand_dims(x, axis=0)

        started = time.perf_counter()
        with self._lock:
            logits = self.session.run(None, {self.input_name: x})[0]
        inference_ms = (time.perf_counter() - started) * 1000.0

        logits = np.asarray(logits, dtype=np.float64).reshape(-1)
        scaled = logits / max(self.temperature, 1e-6)
        scaled = scaled - scaled.max()
        exp = np.exp(scaled)
        probs = exp / exp.sum()
        max_prob = float(probs.max())
        entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
        index = int(probs.argmax())
        raw_label = self.classes[index]
        is_uncertain = max_prob < self.uncertainty_threshold
        if self.entropy_threshold is not None:
            is_uncertain = is_uncertain or entropy > self.entropy_threshold
        label = "uncertain" if is_uncertain else raw_label

        return Prediction(
            label=label,
            raw_label=raw_label,
            confidence=max_prob,
            probabilities={
                name: float(prob) for name, prob in zip(self.classes, probs, strict=True)
            },
            entropy=entropy,
            is_threat=(label == "drone"),
            is_uncertain=is_uncertain,
            inference_ms=inference_ms,
            model_version=self.model_version,
        )


@lru_cache(maxsize=1)
def get_engine() -> OnnxRadarEngine:
    model_path, metadata_path = settings.model_paths()
    return OnnxRadarEngine(
        model_path=model_path,
        metadata_path=metadata_path,
        provider=settings.model_provider,
    )


def reset_engine() -> None:
    get_engine.cache_clear()
