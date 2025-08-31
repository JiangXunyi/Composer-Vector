"""
Single source of truth for all file paths in composerito.
All other modules must import path functions from here - no ad-hoc os.path.join anywhere else.
"""
import os
from datetime import datetime
from typing import Optional


def get_base_dir() -> str:
    """Get base directory from environment or default."""
    return os.environ.get("COMPOSERITO_BASE", "/deepfreeze/xunyijiang/projects/composerito")


def generate_run_timestamp() -> str:
    """Generate strict run timestamp in YYYY-MM-DD_HH-MM-SS format."""
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def run_root(run_ts: str) -> str:
    """Get root directory for a specific run."""
    base = get_base_dir()
    return os.path.join(base, run_ts)


def composer_root(composer: str, run_ts: str) -> str:
    """Get directory for a specific composer in a run."""
    return os.path.join(run_root(run_ts), f"composer={composer}")


def layer_file(composer: str, layer_name: str, run_ts: str) -> str:
    """Get file path for layer activations."""
    composer_dir = composer_root(composer, run_ts)
    return os.path.join(composer_dir, f"{layer_name}.npy")


def metadata_file(composer: str, run_ts: str) -> str:
    """Get metadata.json file path."""
    composer_dir = composer_root(composer, run_ts)
    return os.path.join(composer_dir, "metadata.json")


def inputs_file(composer: str, run_ts: str) -> str:
    """Get inputs.jsonl file path.""" 
    composer_dir = composer_root(composer, run_ts)
    return os.path.join(composer_dir, "inputs.jsonl")


def analysis_root() -> str:
    """Get root directory for analysis outputs."""
    base = get_base_dir()
    return os.path.join(base, "analysis_out")


def dataset_file() -> str:
    """Get dataset.csv file path for analysis."""
    return os.path.join(analysis_root(), "dataset.csv")


def vectors_file() -> str:
    """Get vectors.npz file path for analysis."""
    return os.path.join(analysis_root(), "vectors.npz")


def analysis_plot_file(plot_name: str) -> str:
    """Get plot file path for analysis."""
    return os.path.join(analysis_root(), f"{plot_name}.png")


def ensure_dir(path: str) -> None:
    """Ensure directory exists, create if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)


def ensure_composer_dir(composer: str, run_ts: str) -> None:
    """Ensure composer directory exists for a run."""
    composer_dir = composer_root(composer, run_ts)
    os.makedirs(composer_dir, exist_ok=True)


def output_abc_file(composer: str, run_ts: str, genre: str, generation_index: int) -> str:
    """Get output ABC file path for generated music."""
    composer_dir = composer_root(composer, run_ts)
    genre_dir = os.path.join(composer_dir, f"instrumental={genre}")
    os.makedirs(genre_dir, exist_ok=True)
    return os.path.join(genre_dir, f"generated_{generation_index:03d}.abc")


def output_xml_file(composer: str, run_ts: str, genre: str, generation_index: int) -> str:
    """Get output XML file path for generated music."""
    composer_dir = composer_root(composer, run_ts)
    genre_dir = os.path.join(composer_dir, f"instrumental={genre}")
    os.makedirs(genre_dir, exist_ok=True)
    return os.path.join(genre_dir, f"generated_{generation_index:03d}.xml")
