# CLAUDE.md - AI Assistant Guide for GUI-Actor

**Last Updated**: 2025-11-16
**Version**: 1.0
**Purpose**: Comprehensive guide for AI assistants working with the GUI-Actor codebase

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Codebase Structure](#codebase-structure)
3. [Key Concepts & Architecture](#key-concepts--architecture)
4. [Development Workflows](#development-workflows)
5. [Code Conventions](#code-conventions)
6. [Common Tasks](#common-tasks)
7. [Testing Guidelines](#testing-guidelines)
8. [Troubleshooting](#troubleshooting)
9. [Important Notes & Gotchas](#important-notes--gotchas)

---

## Project Overview

### What is GUI-Actor?

GUI-Actor is a Vision-Language Model enhanced with an attention-based action head for **coordinate-free visual grounding** in GUI automation tasks. It's a research project from Microsoft Research.

**Key Innovation**: Instead of generating coordinates as text tokens (x=123, y=456), GUI-Actor uses visual attention mechanisms to directly identify target UI elements—mimicking human behavior.

### Project Status

- **Maturity**: Research prototype with production-quality model architecture
- **Language**: Python 3.10-3.12
- **License**: MIT
- **Primary Dependencies**: PyTorch, Transformers, Qwen2-VL, DeepSpeed
- **Maintained By**: Microsoft Research

### Quick Facts

- **Total Code**: ~3,700 lines across core, eval, and verifier modules
- **Model Sizes**: 2B, 3B, 7B parameters
- **Benchmarks**: ScreenSpot, ScreenSpot-v2, ScreenSpot-Pro
- **Best Performance**: 44.6 on ScreenSpot-Pro (state-of-the-art)

---

## Codebase Structure

### Directory Layout

```
/home/user/GUI-Actor/
├── src/gui_actor/              # Core package
│   ├── __init__.py
│   ├── modeling.py             # Model architecture (361 lines)
│   ├── inference.py            # Inference pipeline (298 lines)
│   ├── dataset.py              # Data loading (534 lines)
│   ├── trainer.py              # Training logic (313 lines)
│   ├── constants.py            # Constants & configs (41 lines)
│   └── utils.py                # Utilities (90 lines)
│
├── eval/                       # Evaluation scripts
│   ├── screenSpot.py           # ScreenSpot benchmark
│   ├── screenSpot_v2.py        # ScreenSpot-v2 benchmark
│   └── screenSpot_pro.py       # ScreenSpot-Pro benchmark
│
├── verifier/                   # Grounding verifier
│   ├── verifier_model.py       # Verifier implementation (363 lines)
│   ├── verifier_data_generation.py
│   ├── eval_ss_with_verifier.py
│   ├── run_ss_v1.sh
│   ├── run_ss_v2.sh
│   ├── run_ss_pro.sh
│   └── ScreenSpot-v2-new/      # Converted dataset
│
├── scripts/                    # Training scripts
│   ├── warmup.sh               # Stage 1: Pointer head training
│   ├── train.sh                # Stage 2: Full training
│   └── zero3.json              # DeepSpeed ZeRO-3 config
│
├── data/
│   └── data_config.yaml        # Training data paths
│
├── assets/images/              # Documentation images
├── .github/workflows/          # CI/CD
├── pyproject.toml              # Dependencies
├── README.md                   # User documentation
├── UPDATES.md                  # Project status report
├── CLAUDE.md                   # This file
└── LICENSE

# NOT PRESENT (but should be):
├── tests/                      # ⚠️ No tests exist yet
└── .env                        # ⚠️ No env config support
```

### File Responsibilities

#### Core Module (`src/gui_actor/`)

| File | Lines | Purpose | Key Classes/Functions |
|------|-------|---------|----------------------|
| `modeling.py` | 361 | Model architecture | `Qwen2VLForConditionalGenerationWithPointer`, `VisionHead_MultiPatch` |
| `inference.py` | 298 | Inference pipeline | `inference()`, `get_prediction_region_point()` |
| `dataset.py` | 534 | Data loading | `LazySupervisedDataset`, data preprocessing |
| `trainer.py` | 313 | Training logic | `AGUVISTrainer` (custom HuggingFace trainer) |
| `constants.py` | 41 | Configuration | Special tokens, chat templates |
| `utils.py` | 90 | Utilities | `draw_point()`, `draw_bbox()` |

#### Evaluation Module (`eval/`)

| File | Purpose | Input | Output |
|------|---------|-------|--------|
| `screenSpot.py` | ScreenSpot benchmark | HF dataset + model | Predictions JSON + metrics |
| `screenSpot_v2.py` | ScreenSpot-v2 benchmark | HF dataset + model | Predictions JSON + metrics |
| `screenSpot_pro.py` | ScreenSpot-Pro benchmark | Local data + model | Predictions JSON + metrics |

#### Verifier Module (`verifier/`)

| File | Purpose |
|------|---------|
| `verifier_model.py` | Grounding verifier implementation |
| `verifier_data_generation.py` | Generate training data for verifier |
| `eval_ss_with_verifier.py` | Evaluation with verifier integration |

---

## Key Concepts & Architecture

### 1. Model Architecture

```
Qwen2VLForConditionalGenerationWithPointer
│
├── [Base Model: Qwen2VLForConditionalGeneration]
│   ├── visual: Vision encoder
│   ├── model: Language model
│   └── lm_head: Language modeling head
│
└── [New Component: multi_patch_pointer_head]
    └── VisionHead_MultiPatch
        ├── projection_enc: Linear(vision_hidden → D)
        ├── projection_dec: Linear(text_hidden → D)
        ├── self_attention: MultiheadAttention(D, num_heads)
        └── Output: Attention scores over visual patches
```

**Key Innovation**: Multi-patch attention mechanism
- Visual features go through self-attention before cross-attention
- Produces attention scores for each visual patch
- Top-k patches selected as candidate regions
- Loss: KL divergence between predicted and ground-truth distributions

### 2. Training Pipeline

#### Two-Stage Training

**Stage 1: Warmup** (`scripts/warmup.sh`)
- **What's trained**: Only `multi_patch_pointer_head` + new token embeddings
- **What's frozen**: Base Qwen2-VL model
- **Purpose**: Initialize pointer head without disrupting pre-trained knowledge
- **Learning Rate**: 1e-4
- **Duration**: Shorter, focus on convergence of pointer head

**Stage 2: Full Training** (`scripts/train.sh`)
- **What's trained**: All parameters
- **Base**: Warmup checkpoint
- **Purpose**: Fine-tune entire model end-to-end
- **Learning Rate**: 1e-4 (with different rates for different param groups)
- **Duration**: Full training run

#### Loss Function

```python
# In modeling.py
total_loss = lm_loss_weight * lm_loss + pointer_loss_weight * pointer_loss

# Default weights:
# lm_loss_weight = 1.0
# pointer_loss_weight = 1.0
```

**Pointer Loss**: KL divergence between:
- Predicted attention distribution over patches
- Ground-truth distribution (derived from bbox coordinates)

### 3. Inference Pipeline

```python
# High-level flow
conversation → process_vision_info() → tokenize → model.generate()
                                                         ↓
                                               [forced special tokens]
                                                         ↓
                                               extract attention scores
                                                         ↓
                                               group into regions (BFS)
                                                         ↓
                                               select top-k regions
                                                         ↓
                                               return points & bboxes
```

**Key Components**:

1. **ForceFollowTokensLogitsProcessor**: Forces model to generate special tokens in specific sequence
2. **Region Grouping**: BFS algorithm to group spatially adjacent high-attention patches
3. **Top-k Selection**: Rank regions by total attention score

### 4. Data Format

#### Training Data Format

```json
{
  "id": "unique_identifier",
  "image": "path/to/image.png",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\nClick the submit button"
    },
    {
      "from": "gpt",
      "value": "Okay."
    }
  ],
  "bbox": [x1, y1, x2, y2],  // Normalized coordinates [0, 1]
  "data_source": "dataset_name"
}
```

#### Conversation Format (Inference)

```python
conversation = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "System message"}]
    },
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "path.png"},  # or PIL.Image
            {"type": "text", "text": "Instruction"}
        ]
    }
]
```

### 5. Special Tokens

Defined in `src/gui_actor/constants.py`:

```python
# These tokens trigger pointer head activation
POINTER_START_TOKEN = "<|pointer_start|>"
POINTER_END_TOKEN = "<|pointer_end|>"
```

During generation, model is forced to output these tokens, which triggers the pointer head to produce attention scores.

---

## Development Workflows

### Setup Workflow

```bash
# 1. Clone repository
git clone https://github.com/microsoft/GUI-Actor.git
cd GUI-Actor

# 2. Create conda environment
conda create -n gui_actor python=3.10
conda activate gui_actor

# 3. Install PyTorch with CUDA support
conda install pytorch torchvision torchaudio pytorch-cuda -c pytorch -c nvidia

# 4. Install package in editable mode
pip install -e .

# 5. (Optional) Install pre-commit hooks
pre-commit install
```

### Training Workflow

#### Prerequisites

1. **Prepare training data**:
   - Download datasets (not yet publicly available)
   - Update `data/data_config.yaml` with correct paths

2. **Prepare base model**:
   - Download `Qwen/Qwen2-VL-2B-Instruct` or `Qwen/Qwen2-VL-7B-Instruct`

#### Step 1: Warmup Training

```bash
# Edit scripts/warmup.sh
# Key parameters to check:
# - llm_model: Path to Qwen2-VL checkpoint
# - output_dir: Where to save checkpoints
# - nproc_per_node: Number of GPUs

bash scripts/warmup.sh
```

**Expected Output**: Checkpoint in `output_dir` with trained pointer head

#### Step 2: Full Training

```bash
# Edit scripts/train.sh
# Key parameters to check:
# - llm_model: Path to WARMUP checkpoint (not base model!)
# - output_dir: Where to save final checkpoints

bash scripts/train.sh
```

**Expected Output**: Final model checkpoint ready for inference/evaluation

#### Training Parameters (Default)

```python
# From scripts/*.sh
learning_rate: 1e-4
per_device_train_batch_size: 1
gradient_accumulation_steps: 8  # Effective batch size = 8
num_train_epochs: 1
lr_scheduler_type: "cosine"
warmup_ratio: 0.03
bf16: True
gradient_checkpointing: True
dataloader_num_workers: 8
```

### Evaluation Workflow

#### ScreenSpot Benchmark

```bash
python eval/screenSpot.py \
    --model_name_or_path microsoft/GUI-Actor-7B-Qwen2-VL \
    --save_path ./results/screenspot
```

**Output**:
- `results/screenspot/screenspot_all_preds.json` - All predictions
- `results/screenspot/screenspot_all_metrics.txt` - Metrics summary

#### ScreenSpot-v2 Benchmark

```bash
python eval/screenSpot_v2.py \
    --model_name_or_path microsoft/GUI-Actor-7B-Qwen2-VL \
    --save_path ./results/screenspot_v2
```

#### ScreenSpot-Pro Benchmark

```bash
# First download data from HuggingFace
# Dataset: likaixin/ScreenSpot-Pro

python eval/screenSpot_pro.py \
    --model_name_or_path microsoft/GUI-Actor-7B-Qwen2-VL \
    --data_path /path/to/ScreenSpot-Pro \
    --save_path ./results/screenspot_pro
```

#### With Verifier

```bash
# ScreenSpot with verifier
bash verifier/run_ss_v1.sh

# ScreenSpot-v2 with verifier
bash verifier/run_ss_v2.sh

# ScreenSpot-Pro with verifier
bash verifier/run_ss_pro.sh
```

### Inference Workflow (Python API)

```python
import torch
from transformers import Qwen2VLProcessor
from gui_actor.modeling import Qwen2VLForConditionalGenerationWithPointer
from gui_actor.inference import inference

# Load model
model = Qwen2VLForConditionalGenerationWithPointer.from_pretrained(
    "microsoft/GUI-Actor-7B-Qwen2-VL",
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
    attn_implementation="flash_attention_2"  # Requires flash-attn
).eval()

# Load processor
processor = Qwen2VLProcessor.from_pretrained("microsoft/GUI-Actor-7B-Qwen2-VL")

# Prepare conversation
conversation = [
    {"role": "system", "content": [{"type": "text", "text": "You are a GUI agent..."}]},
    {"role": "user", "content": [
        {"type": "image", "image": "screenshot.png"},
        {"type": "text", "text": "Click the submit button"}
    ]}
]

# Run inference
result = inference(
    conversation,
    model,
    processor.tokenizer,
    processor,
    use_placeholder=True,  # Use image placeholder in prompt
    topk=3  # Return top 3 candidate regions
)

# Get results
click_point = result["topk_points"][0]  # (x, y) in [0, 1] normalized
bbox = result["topk_bboxes"][0]  # (x1, y1, x2, y2) in [0, 1]
text_response = result["text"]  # Model's text response
```

---

## Code Conventions

### Python Style

- **Formatter**: Ruff (configured in `pyproject.toml`)
- **Line Length**: 120 characters (Ruff default)
- **Imports**: Standard library → Third-party → Local
- **Naming**:
  - Classes: `PascalCase`
  - Functions: `snake_case`
  - Constants: `UPPER_SNAKE_CASE`
  - Private: `_leading_underscore`

### Documentation

**Current State**: Limited docstrings
**Expected Standard** (for new code):

```python
def inference(
    conversation: List[Dict],
    model: Qwen2VLForConditionalGenerationWithPointer,
    tokenizer: AutoTokenizer,
    processor: Qwen2VLProcessor,
    use_placeholder: bool = True,
    topk: int = 3
) -> Dict[str, Any]:
    """
    Run GUI grounding inference on a conversation.

    Args:
        conversation: List of message dicts with role and content
        model: Pre-loaded GUI-Actor model
        tokenizer: Tokenizer for the model
        processor: Qwen2VL processor for image handling
        use_placeholder: Whether to use image placeholder in prompt
        topk: Number of candidate regions to return

    Returns:
        Dictionary containing:
            - 'topk_points': List of (x, y) tuples in [0, 1]
            - 'topk_bboxes': List of (x1, y1, x2, y2) tuples in [0, 1]
            - 'text': Model's text response
            - 'pointer_scores': Raw attention scores (if available)

    Example:
        >>> result = inference(conversation, model, tokenizer, processor)
        >>> click_x, click_y = result['topk_points'][0]
    """
```

### Type Hints

**Current State**: Minimal type hints
**Expected Standard** (for new code): Type hints for all function signatures

```python
from typing import List, Dict, Tuple, Optional, Any
import torch
from PIL import Image

def get_prediction_region_point(
    pointer_scores: torch.Tensor,
    vision_grid_thw: List[Tuple[int, int, int]],
    topk: int = 3
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float, float, float]]]:
    """Extract top-k regions from pointer scores."""
    ...
```

### Error Handling

**Current Practice**: Limited error handling
**Recommended Practice**:

```python
def load_model(model_path: str) -> Qwen2VLForConditionalGenerationWithPointer:
    """Load model with proper error handling."""
    if not os.path.exists(model_path) and not model_path.startswith("microsoft/"):
        raise ValueError(f"Model path does not exist: {model_path}")

    try:
        model = Qwen2VLForConditionalGenerationWithPointer.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {model_path}: {e}")
```

### Git Workflow

**Branch Naming**:
- Feature: `feature/description`
- Bugfix: `bugfix/description`
- Docs: `docs/description`

**Commit Messages**:
```
<type>: <subject>

<body>

<footer>
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

Example:
```
feat: add support for batch inference

- Implement batching in inference.py
- Update documentation with batch examples
- Add batch size parameter to inference function

Closes #123
```

---

## Common Tasks

### Task 1: Add a New Evaluation Benchmark

**Files to Create/Modify**:
1. Create `eval/new_benchmark.py`
2. Update `README.md` with usage instructions

**Template** (`eval/new_benchmark.py`):

```python
import argparse
from transformers import Qwen2VLProcessor
from gui_actor.modeling import Qwen2VLForConditionalGenerationWithPointer
from gui_actor.inference import inference

def evaluate_new_benchmark(model_path: str, data_path: str, save_path: str):
    """Evaluate on new benchmark."""

    # Load model
    model = Qwen2VLForConditionalGenerationWithPointer.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0"
    ).eval()

    processor = Qwen2VLProcessor.from_pretrained(model_path)

    # Load benchmark data
    # ...

    # Run evaluation
    # ...

    # Save results
    # ...

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, default="./results")
    args = parser.parse_args()

    evaluate_new_benchmark(args.model_name_or_path, args.data_path, args.save_path)
```

### Task 2: Modify Training Configuration

**Files to Modify**:
- `scripts/warmup.sh` or `scripts/train.sh`

**Common Parameters to Adjust**:

```bash
# Learning rate
--learning_rate 5e-5  # Default: 1e-4

# Batch size (effective = per_device * gradient_accumulation * num_gpus)
--per_device_train_batch_size 2  # Default: 1
--gradient_accumulation_steps 4  # Default: 8

# Loss weights
--lm_loss_weight 1.0  # Default: 1.0
--pointer_loss_weight 2.0  # Default: 1.0 (increase for more pointer focus)

# Memory optimization
--gradient_checkpointing  # Already enabled by default
--max_seq_length 16384  # Default: 24576 (reduce if OOM)

# Data
--data_config_path ./data/custom_data_config.yaml  # Custom data
```

### Task 3: Add New Dataset to Training

**File to Modify**: `data/data_config.yaml`

```yaml
datasets:
  # Existing datasets...

  # Add new dataset
  - json_path: /path/to/new_dataset.json
    images_folder: /path/to/images/
    sampling_strategy: "all"  # or "first_n", "random"
    # Optional: limit number of samples
    # sampling_number: 10000
```

**JSON Format**:
```json
[
  {
    "id": "example_001",
    "image": "relative/path/to/image.png",
    "conversations": [
      {"from": "human", "value": "<image>\nClick login button"},
      {"from": "gpt", "value": "Okay."}
    ],
    "bbox": [0.5, 0.3, 0.6, 0.4],  # [x1, y1, x2, y2] normalized
    "data_source": "my_dataset"
  }
]
```

### Task 4: Implement a New Utility Function

**File to Modify**: `src/gui_actor/utils.py`

**Template**:

```python
def new_utility_function(
    param1: Type1,
    param2: Type2 = default_value
) -> ReturnType:
    """
    Brief description of what the function does.

    Args:
        param1: Description of param1
        param2: Description of param2 with default

    Returns:
        Description of return value

    Example:
        >>> result = new_utility_function(value1, value2)
    """
    # Implementation
    pass
```

### Task 5: Debug Model Training

**Common Issues & Solutions**:

1. **OOM (Out of Memory)**:
   ```bash
   # Reduce batch size
   --per_device_train_batch_size 1
   --gradient_accumulation_steps 16

   # Reduce sequence length
   --max_seq_length 16384

   # Enable CPU offloading in DeepSpeed config
   # Edit scripts/zero3.json
   ```

2. **Loss not decreasing**:
   ```bash
   # Check loss weights
   --lm_loss_weight 1.0
   --pointer_loss_weight 1.0

   # Verify data loading
   # Add print statements in dataset.py

   # Lower learning rate
   --learning_rate 5e-5
   ```

3. **Checkpoint loading fails**:
   ```bash
   # Ensure using warmup checkpoint for full training
   --llm_model /path/to/warmup_checkpoint  # NOT base Qwen2-VL

   # Check if pointer head exists in checkpoint
   # Should have 'multi_patch_pointer_head' in state dict
   ```

---

## Testing Guidelines

### Current State

⚠️ **No formal tests exist in the repository**

### Recommended Test Structure

```
tests/
├── __init__.py
├── conftest.py                 # Pytest fixtures
├── fixtures/                   # Test data
│   ├── sample_image.png
│   ├── sample_conversation.json
│   └── sample_checkpoint/
├── unit/
│   ├── test_modeling.py
│   ├── test_inference.py
│   ├── test_dataset.py
│   └── test_utils.py
├── integration/
│   ├── test_training_pipeline.py
│   ├── test_inference_pipeline.py
│   └── test_evaluation.py
└── test_imports.py            # Basic import tests
```

### Example Test (to be implemented)

```python
# tests/unit/test_utils.py
import pytest
from gui_actor.utils import draw_point, draw_bbox
from PIL import Image

def test_draw_point():
    """Test drawing a point on an image."""
    img = Image.new('RGB', (100, 100), color='white')
    point = (0.5, 0.5)  # Center of image

    result = draw_point(img, point)

    assert result.size == (100, 100)
    # Further assertions on pixel values at point location

def test_draw_bbox():
    """Test drawing a bounding box on an image."""
    img = Image.new('RGB', (100, 100), color='white')
    bbox = (0.2, 0.2, 0.8, 0.8)  # [x1, y1, x2, y2]

    result = draw_bbox(img, bbox)

    assert result.size == (100, 100)
    # Further assertions on bbox visualization
```

### Running Tests (when implemented)

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/gui_actor --cov-report=html

# Run specific test file
pytest tests/unit/test_utils.py

# Run specific test
pytest tests/unit/test_utils.py::test_draw_point

# Run with verbose output
pytest -v
```

---

## Troubleshooting

### Installation Issues

#### Issue: Flash Attention Installation Fails

```bash
# Error: "flash-attn could not be installed"

# Solution 1: Install from source
pip install ninja
pip install flash-attn --no-build-isolation

# Solution 2: Use without flash attention
# In inference, remove or change:
attn_implementation="flash_attention_2"  # Remove this parameter
```

#### Issue: PDM Installation Issues

```bash
# Error: PDM commands not working

# Solution: Use pip instead
pip install -e .

# Or install PDM properly
curl -sSL https://pdm.fming.dev/install-pdm.py | python3 -
```

### Training Issues

#### Issue: "Data path not found"

```bash
# Error in dataset.py: FileNotFoundError

# Solution: Update data_config.yaml with correct paths
# Use absolute paths or ensure relative paths are correct
data_config.yaml:
  - json_path: /absolute/path/to/data.json
    images_folder: /absolute/path/to/images/
```

#### Issue: "Checkpoint does not contain pointer head"

```bash
# Error when loading checkpoint for full training

# Solution: Ensure using WARMUP checkpoint, not base model
# Warmup checkpoint should have 'multi_patch_pointer_head' in state dict

# Check checkpoint:
import torch
ckpt = torch.load("checkpoint/pytorch_model.bin")
print("multi_patch_pointer_head" in ckpt)  # Should be True
```

#### Issue: DeepSpeed OOM

```bash
# Error: CUDA out of memory during training

# Solution 1: Edit scripts/zero3.json
{
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {
            "device": "cpu"  # Offload to CPU
        },
        "offload_param": {
            "device": "cpu"  # Offload parameters to CPU
        }
    }
}

# Solution 2: Reduce batch size in training script
--per_device_train_batch_size 1
--gradient_accumulation_steps 16
```

### Inference Issues

#### Issue: "Special tokens not in vocabulary"

```bash
# Error: "<|pointer_start|>" not found

# Solution: Ensure using GUI-Actor checkpoint, not base Qwen2-VL
# GUI-Actor models have special tokens added during training
model_path = "microsoft/GUI-Actor-7B-Qwen2-VL"  # Correct
# NOT "Qwen/Qwen2-VL-7B-Instruct"
```

#### Issue: Poor Grounding Performance

```bash
# Model produces inaccurate coordinates

# Debugging steps:
1. Check if image is loaded correctly
2. Verify instruction format matches training
3. Try with topk=5 to see other candidates
4. Use verifier for better selection

# Example with debugging:
result = inference(conversation, model, tokenizer, processor, topk=5)
print("Top 5 candidates:", result["topk_points"])
print("Pointer scores:", result.get("pointer_scores"))
```

### Evaluation Issues

#### Issue: ScreenSpot dataset download fails

```bash
# Error loading dataset from HuggingFace

# Solution: Manual download
from datasets import load_dataset
dataset = load_dataset("rootsautomation/ScreenSpot", split="test", cache_dir="./cache")

# Or download manually and load from disk
```

---

## Important Notes & Gotchas

### 1. Two-Stage Training is Critical

⚠️ **Do NOT skip warmup training**

```bash
# WRONG: Training directly from base model
bash scripts/train.sh  # With llm_model=Qwen/Qwen2-VL-7B-Instruct

# CORRECT: Two-stage approach
bash scripts/warmup.sh      # Stage 1: Train pointer head
bash scripts/train.sh       # Stage 2: Use warmup checkpoint
```

**Why**: Warmup training initializes the pointer head before full fine-tuning. Skipping this results in unstable training and poor performance.

### 2. Coordinate Normalization

⚠️ **All coordinates are normalized to [0, 1]**

```python
# Input bbox format (in JSON):
"bbox": [x1, y1, x2, y2]  # All values in [0, 1]

# Output from inference:
result["topk_points"][0]  # (x, y) in [0, 1]
result["topk_bboxes"][0]  # (x1, y1, x2, y2) in [0, 1]

# Convert to pixel coordinates:
img_width, img_height = image.size
pixel_x = x * img_width
pixel_y = y * img_height
```

### 3. Image Format Flexibility

The model accepts multiple image formats:

```python
# All valid:
{"type": "image", "image": "path/to/image.png"}
{"type": "image", "image": PIL.Image.open("path.png")}
{"type": "image", "image_url": "file://path.png"}
{"type": "image", "image_url": "https://example.com/image.png"}
{"type": "image", "image_url": "data:image/png;base64,iVBORw0KG..."}
```

### 4. Special Tokens Sequence

The model is forced to generate this sequence:

```
<|pointer_start|> <|pointer_end|>
```

**During these tokens**, the pointer head is active and produces attention scores. Don't modify this sequence without understanding the implications.

### 5. Deprecated Code Still Present

⚠️ **Single-patch mode is deprecated** but still in codebase

Located at `src/gui_actor/modeling.py:322`:
```python
# Deprecated branch - single patch mode is no longer used
```

**Do NOT use single-patch mode**. Always use multi-patch mode (the default).

### 6. Data Config Paths are Hardcoded

⚠️ **Paths in `data/data_config.yaml` are hardcoded**

```yaml
# Current (hardcoded):
- json_path: /mnt/datasets/Uground/uground_aguvis_bbox_filter.json

# Need to update for your environment:
- json_path: /your/path/to/data.json
```

**No environment variable support** currently exists. You must manually edit the file.

### 7. Multi-GPU Training Assumption

Scripts assume 4 GPUs by default:

```bash
# In scripts/warmup.sh and scripts/train.sh:
--nproc_per_node=4  # Number of GPUs
```

**If you have different GPU count**, update this parameter:

```bash
--nproc_per_node=8  # For 8 GPUs
--nproc_per_node=1  # For single GPU
```

### 8. Flash Attention Recommended but Optional

```python
# Recommended (faster):
attn_implementation="flash_attention_2"

# If flash-attn not installed:
attn_implementation="sdpa"  # Or just omit the parameter
```

Flash Attention significantly speeds up training/inference but requires manual installation.

### 9. Pointer Loss Weight Impact

The `pointer_loss_weight` significantly affects training:

```bash
# High weight: Model focuses more on grounding accuracy
--pointer_loss_weight 2.0

# Low weight: Model focuses more on language generation
--pointer_loss_weight 0.5

# Balanced (default):
--pointer_loss_weight 1.0
```

Adjust based on your use case.

### 10. Verifier is Separate Model

The grounding verifier is a **separate model**, not part of the main GUI-Actor model:

```python
# Main model
model = Qwen2VLForConditionalGenerationWithPointer.from_pretrained(...)

# Verifier (separate)
verifier = GroundingVerifier.from_pretrained(...)

# Use together:
candidates = inference(conversation, model, ...)
best_candidate = verifier.select_best(candidates, image, instruction)
```

---

## Quick Reference

### File Navigation Cheatsheet

| Task | File Location |
|------|---------------|
| Model architecture | `src/gui_actor/modeling.py` |
| Run inference | `src/gui_actor/inference.py` |
| Data loading | `src/gui_actor/dataset.py` |
| Training logic | `src/gui_actor/trainer.py` |
| Constants/config | `src/gui_actor/constants.py` |
| Utilities | `src/gui_actor/utils.py` |
| ScreenSpot eval | `eval/screenSpot.py` |
| Training config | `scripts/warmup.sh`, `scripts/train.sh` |
| Data paths | `data/data_config.yaml` |
| Dependencies | `pyproject.toml` |

### Command Cheatsheet

```bash
# Installation
pip install -e .

# Training (two-stage)
bash scripts/warmup.sh
bash scripts/train.sh

# Evaluation
python eval/screenSpot.py --model_name_or_path microsoft/GUI-Actor-7B-Qwen2-VL
python eval/screenSpot_v2.py --model_name_or_path microsoft/GUI-Actor-7B-Qwen2-VL
python eval/screenSpot_pro.py --model_name_or_path <model> --data_path <data> --save_path <output>

# Evaluation with verifier
bash verifier/run_ss_v1.sh
bash verifier/run_ss_v2.sh
bash verifier/run_ss_pro.sh

# Code quality
ruff check .
ruff format .
pre-commit run --all-files
```

### Import Patterns

```python
# Model
from gui_actor.modeling import Qwen2VLForConditionalGenerationWithPointer

# Inference
from gui_actor.inference import inference

# Dataset
from gui_actor.dataset import LazySupervisedDataset

# Constants
from gui_actor.constants import POINTER_START_TOKEN, POINTER_END_TOKEN, chat_template

# Utils
from gui_actor.utils import draw_point, draw_bbox

# Processor (from transformers)
from transformers import Qwen2VLProcessor

# Vision utils (from qwen_vl_utils)
from qwen_vl_utils import process_vision_info
```

---

## Conclusion

This guide provides comprehensive information for AI assistants working with the GUI-Actor codebase. Key takeaways:

1. **Architecture**: Attention-based pointer head for coordinate-free grounding
2. **Training**: Two-stage process (warmup → full training)
3. **Data**: Normalized coordinates [0, 1], specific JSON format
4. **Gaps**: No tests, no public training data, incomplete verifier docs
5. **Best Practices**: Use warmup training, adjust loss weights, verify checkpoints

For updates and additional information, refer to:
- `README.md` - User documentation
- `UPDATES.md` - Project status and roadmap
- GitHub Issues - Community questions and bug reports

---

**Maintained By**: Development Team
**Last Updated**: 2025-11-16
**Version**: 1.0
