from __future__ import annotations

from pathlib import Path

from bugguardian.baseline import build_baseline_pipeline
from bugguardian.config_utils import load_config
from bugguardian.data_loader import load_all_projects
from bugguardian.proposed import build_proposed_pipeline, build_tuned_proposed_search


def load_frame_and_config():
    config = load_config("config.yaml")
    frame = load_all_projects(
        Path(config["paths"]["raw_data_dir"]),
        config["dataset"]["project_files"],
        config["dataset"]["text_fields"],
    )
    return frame, config


def build_model_builders(config: dict):
    return {
        "baseline": lambda: build_baseline_pipeline(config),
        "proposed": lambda: build_proposed_pipeline(config),
    }
