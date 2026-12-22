"""Configuration loader for PCB defect inspection & ONNX benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    raw_dir: str = "data/raw/DeepPCB"
    cache_dir: str = "data/processed"
    tile_size: int = 64
    stride: int = 64
    min_box_overlap_ratio: float = 0.50
    val_board_ratio: float = 0.15
    train_neg_pos_ratio: float = 3.0
    max_alignment_jitter_px: int = 1
    illumination_gain_range: tuple[float, float] = (0.92, 1.08)
    gaussian_noise_std: float = 0.015


@dataclass
class ModelConfig:
    base_channels: int = 32
    num_classes: int = 7
    dropout: float = 0.15


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 2.0e-3
    weight_decay: float = 1.0e-4
    num_workers: int = 0
    escape_cost_weight: float = 20.0
    overkill_cost_weight: float = 1.0
    target_max_escape_rate: float = 0.01


@dataclass
class QuantizationConfig:
    calibration_boards: int = 40
    max_calibration_tiles: int = 1500


@dataclass
class BenchmarkConfig:
    warmup_runs: int = 30
    latency_runs: int = 300
    throughput_batches: int = 80
    throughput_batch_size: int = 32
    intra_op_threads: int = 4
    inter_op_threads: int = 1


@dataclass
class ArtifactsConfig:
    output_dir: str = "artifacts"
    reports_dir: str = "reports"


@dataclass
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    artifacts: ArtifactsConfig = field(default_factory=ArtifactsConfig)


def _merge(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    kwargs = dict(raw)
    if cls is DataConfig and "illumination_gain_range" in kwargs:
        kwargs["illumination_gain_range"] = tuple(kwargs["illumination_gain_range"])
    return cls(**kwargs)


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    cfg_path = Path(path)
    if not cfg_path.exists():
        return Config()
    raw = yaml.safe_load(cfg_path.read_text()) or {}
    return Config(
        seed=int(raw.get("seed", 42)),
        data=_merge(DataConfig, raw.get("data")),
        model=_merge(ModelConfig, raw.get("model")),
        train=_merge(TrainConfig, raw.get("train")),
        quantization=_merge(QuantizationConfig, raw.get("quantization")),
        benchmark=_merge(BenchmarkConfig, raw.get("benchmark")),
        artifacts=_merge(ArtifactsConfig, raw.get("artifacts")),
    )
