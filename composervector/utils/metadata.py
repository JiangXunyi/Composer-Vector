"""
Metadata and input logging utilities.
"""
import json
import time
import subprocess
from typing import Dict, Any, Optional
from datetime import datetime
from .paths import metadata_file, inputs_file, ensure_composer_dir


def get_git_info() -> Dict[str, str]:
    """Get git information for code versioning."""
    try:
        git_sha = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], 
            cwd=__file__.replace('/metadata.py', ''),
            stderr=subprocess.DEVNULL
        ).decode().strip()
        
        git_branch = subprocess.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            cwd=__file__.replace('/metadata.py', ''),
            stderr=subprocess.DEVNULL
        ).decode().strip()
        
        return {"git_sha": git_sha, "git_branch": git_branch}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_sha": "unknown", "git_branch": "unknown"}


def create_run_metadata(
    run_ts: str,
    model_info: Dict[str, Any],
    generation_config: Dict[str, Any],
    device: str
) -> Dict[str, Any]:
    """Create metadata for a run."""
    git_info = get_git_info()
    
    return {
        "run_ts": run_ts,
        "package": "composervector",
        "model": {
            "name": model_info.get("name", "NotaGen"),
            "checkpoint": model_info.get("checkpoint", "unknown"),
            "git_sha": git_info["git_sha"],
            "git_branch": git_info["git_branch"]
        },
        "decoder": {
            "num_layers": model_info.get("num_layers", 20),
            "hidden_size": model_info.get("hidden_size", 1280),
            "patch_size": model_info.get("patch_size", 16)
        },
        "device": str(device),
        "args": {
            "seconds": generation_config.get("seconds", 30),
            "top_k": generation_config.get("top_k", 9),
            "top_p": generation_config.get("top_p", 0.9),
            "temperature": generation_config.get("temperature", 1.2),
            "steer": generation_config.get("steering_strength", 0.0)
        },
        "started_at": datetime.now().isoformat(),
        "finished_at": None  # Will be updated when complete
    }


def save_run_metadata(composer: str, run_ts: str, metadata: Dict[str, Any]) -> None:
    """Save run metadata to JSON file."""
    print(run_ts)
    ensure_composer_dir(composer, run_ts)
    
    metadata_path = metadata_file(composer, run_ts)
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    print(f"Metadata saved: {metadata_path}")


def update_run_metadata(composer: str, run_ts: str, updates: Dict[str, Any]) -> None:
    """Update existing run metadata."""
    metadata_path = metadata_file(composer, run_ts)
    
    # Read existing metadata
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    except FileNotFoundError:
        metadata = {}
    
    # Apply updates
    metadata.update(updates)
    
    # Write back
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)


def log_generation_input(
    composer: str,
    run_ts: str,
    prompt: str,
    seconds: int,
    seed: Optional[int] = None,
    notes: Optional[Dict[str, Any]] = None
) -> None:
    """Log a single generation input to JSONL file."""
    ensure_composer_dir(composer, run_ts)
    
    input_record = {
        "prompt": prompt,
        "composer": composer,
        "seconds": seconds,
        "seed": seed,
        "run_ts": run_ts,
        "timestamp": datetime.now().isoformat(),
        "notes": notes or {}
    }
    
    inputs_path = inputs_file(composer, run_ts)
    
    # Append to JSONL file
    with open(inputs_path, 'a') as f:
        f.write(json.dumps(input_record, default=str) + '\n')
    
    print(f"Input logged: {inputs_path}")


class MetadataLogger:
    """Helper class for managing metadata throughout a generation run."""
    
    def __init__(self, composer: str, run_ts: str):
        self.composer = composer
        self.run_ts = run_ts
        self.metadata = None
        
    def initialize_metadata(self, 
                          model_info: Dict[str, Any],
                          generation_config: Dict[str, Any],
                          device: str) -> None:
        """Initialize and save run metadata."""
        self.metadata = create_run_metadata(self.run_ts, model_info, generation_config, device)
        save_run_metadata(self.composer, self.run_ts, self.metadata)
        
    def log_input(self, 
                  prompt: str,
                  seconds: int,
                  seed: Optional[int] = None,
                  notes: Optional[Dict[str, Any]] = None) -> None:
        """Log generation input."""
        log_generation_input(self.composer, self.run_ts, prompt, seconds, seed, notes)
        
    def finalize_metadata(self, generation_duration: float, success: bool = True) -> None:
        """Update metadata with final information."""
        updates = {
            "finished_at": datetime.now().isoformat(),
            "generation_duration_seconds": generation_duration,
            "success": success
        }
        
        update_run_metadata(self.composer, self.run_ts, updates)
        print(f"Metadata finalized for {self.composer} run {self.run_ts}")


# Schema validation (for documentation)
METADATA_SCHEMA = {
    "run_ts": "str",                     # YYYY-MM-DD_HH-MM-SS
    "package": "str",                    # composervector
    "model": {
        "name": "str",                   # NotaGen-XYZ
        "checkpoint": "str",             # path to model checkpoint
        "git_sha": "str",                # git commit hash
        "git_branch": "str"              # git branch name
    },
    "decoder": {
        "num_layers": "int",             # 12, 20, etc.
        "hidden_size": "int",            # 1024, 1280, etc.
        "patch_size": "int"              # 16
    },
    "device": "str",                     # cuda:0, cpu, etc.
    "args": {
        "seconds": "int",                # generation length
        "top_k": "int",
        "top_p": "float",
        "temperature": "float",
        "steer": "float"                 # steering strength
    },
    "started_at": "str",                 # ISO timestamp
    "finished_at": "str",                # ISO timestamp
    "generation_duration_seconds": "float",
    "success": "bool"
}


INPUTS_SCHEMA = {
    "prompt": "str",                     # generation prompt
    "composer": "str",                   # beethoven, bach, etc.
    "seconds": "int",                    # generation length
    "seed": "int|null",                  # random seed
    "run_ts": "str",                     # YYYY-MM-DD_HH-MM-SS
    "timestamp": "str",                  # ISO timestamp when logged
    "notes": "dict"                      # additional notes/config
}
