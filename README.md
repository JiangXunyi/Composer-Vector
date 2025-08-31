# Composerito - NotaGen Steering & Analysis Framework

A standardized framework for NotaGen steering experiments and activation analysis with clean architecture.

## Features

- **Standardized paths**: Single source of truth for file organization
- **Producer/Consumer architecture**: Clean separation of generation and side effects
- **Activation collection**: Extract last-patch activations per layer with safe hooks
- **Cross-run analysis**: Dimensionality reduction and clustering of composer activations
- **Reproducible experiments**: Complete metadata logging and CLI interface

## Quick Start

```bash
# Run steering experiment
python cli.py generate --beethoven-file data/Beethoven.abc --strengths 0.0 0.2 0.5 --pieces 2

# Analyze collected activations
python cli.py analyze

# Show system info
python cli.py info
```

## File Structure

```
/deepfreeze/xunyijiang/projects/composerito/
├── 2025-08-21_17-12-03/           # Run timestamp
│   └── composer=beethoven/         # Per-composer data
│       ├── L00_Block.npy          # Layer activations (1D float32)
│       ├── L00_Attn.npy
│       ├── L00_MLP.npy
│       ├── ...
│       ├── metadata.json          # Run metadata
│       └── inputs.jsonl           # Input log (append-only)
└── analysis_out/                  # Analysis outputs
    ├── dataset.csv                # Gathered dataset
    ├── vectors.npz                # All vectors
    ├── all_layers_pca.png         # Global PCA plot
    ├── L00_Block_pca.png          # Per-layer PCA plots
    └── clusters.csv               # Clustering results
```

## Architecture Overview

### 1. Paths (`paths.py`)
Single source of truth for all file paths. No `os.path.join` anywhere else.

```python
from composerito.paths import run_root, composer_root, layer_file

run_dir = run_root("2025-08-21_17-12-03")
composer_dir = composer_root("beethoven", "2025-08-21_17-12-03")  
activation_file = layer_file("beethoven", "L00_Block", "2025-08-21_17-12-03")
```

### 2. Generation (`generation.py`)
Clean Producer/Consumer pattern:

- **Producer**: Yields generation chunks with no side effects
- **Consumers**: Handle printing, saving, activation collection
- **Orchestrator**: Coordinates producer and consumers

```python
from composerito.generation import GenerationOrchestrator, TextPrinter
from composerito.activation_collector import ActivationCollector

consumers = [
    TextPrinter(enabled=True),
    ActivationCollector(model, run_ts, composer, enabled=True)
]

orchestrator = GenerationOrchestrator(consumers)
orchestrator.run_generation(producer, metadata)
```

### 3. Activation Collection (`activation_collector.py`)
Safe hook-based extraction of last-patch activations:

```python
collector = ActivationCollector(model, run_ts, composer)
# Hooks are automatically registered/removed
# Activations saved as L00_Block.npy, L01_Attn.npy, etc.
```

### 4. Analysis (`analysis.py`)
Cross-run analysis with PCA and clustering:

```python
from composerito.analysis import run_analysis_pipeline

run_analysis_pipeline(force_regather=True)
# Creates plots: all_layers_pca.png, L00_Block_pca.png, etc.
```

## CLI Commands

### Generate
```bash
python cli.py generate \
    --beethoven-file data/Beethoven.abc \
    --strengths 0.0 0.2 0.5 \
    --pieces 2 \
    --consumers text activations
```

### Analyze
```bash
python cli.py analyze [--regather]
```

### Info
```bash
python cli.py info
```

## Data Schemas

### Metadata (`metadata.json`)
```json
{
  "run_ts": "2025-08-21_17-12-03",
  "package": "composerito", 
  "model": {
    "name": "NotaGen",
    "checkpoint": "...",
    "git_sha": "abc123..."
  },
  "decoder": {
    "num_layers": 20,
    "hidden_size": 1280,
    "patch_size": 16
  },
  "device": "cuda:0",
  "args": {...},
  "started_at": "2025-08-21T17:12:03",
  "finished_at": "2025-08-21T17:15:30"
}
```

### Inputs (`inputs.jsonl`)
```jsonl
{"prompt": "...", "composer": "beethoven", "seconds": 30, "seed": 123, "run_ts": "...", "notes": {...}}
```

### Dataset (`dataset.csv`)
```csv
timestamp,composer,layer,path,dim
2025-08-21_17-12-03,beethoven,L00_Block,/.../L00_Block.npy,1280
```

## Layer Naming Convention

- **Block level**: `L00_Block`, `L01_Block`, ..., `L19_Block`
- **Attention**: `L00_Attn`, `L01_Attn`, ...
- **MLP**: `L00_MLP`, `L01_MLP`, ...

## Environment Variables

- `COMPOSERITO_BASE`: Base directory (default: `/deepfreeze/xunyijiang/projects/composerito`)

## Dependencies

- torch
- transformers  
- numpy
- pandas
- matplotlib
- scikit-learn
- pathlib

## Validation Checklist

- [ ] Hook sees non-empty tensors for each targeted layer
- [ ] `.npy` files have consistent dims per layer across runs  
- [ ] Turning off ActivationCollector changes nothing in outputs
- [ ] Activations path adds <10% overhead in wall time
- [ ] Same `--seed` yields same vectors for deterministic configs
- [ ] PCA plots render with colors by composer
- [ ] Per-layer plots exist for all layers with ≥3 samples

## Migration from Old Code

1. Replace all hardcoded paths with `paths.py` functions
2. Wrap generation loop as Producer (yields chunks)
3. Create Consumers for side effects (printing, saving)
4. Register activation hooks before generation, remove after
5. Add metadata/inputs writing at run start/end
6. Use analysis tools for visualization

## Troubleshooting

### No activation files found
```bash
python cli.py info  # Check if any runs exist
python cli.py generate --help  # Check generation options
```

### Hook registration fails
- Ensure model has `patch_level_decoder` attribute
- Check layer naming matches actual model architecture
- Verify CUDA memory availability

### Analysis plots empty
- Run with `--regather` to rebuild dataset
- Check that activation files have consistent dimensions
- Ensure at least 3 samples per composer for meaningful plots
