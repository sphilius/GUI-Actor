# GUI-Actor Project Status Report

**Generated:** 2025-11-16
**Branch:** claude/document-repo-status-01G8Ykf6ouwWL2Qw4Qu1zArb

---

## Executive Summary

GUI-Actor is a cutting-edge research project from Microsoft Research that introduces a novel approach to GUI grounding for AI agents. The project implements a Vision-Language Model enhanced with an attention-based action head for **coordinate-free visual grounding**, addressing fundamental limitations in traditional coordinate-generation methods. The codebase is well-structured and demonstrates state-of-the-art performance on multiple benchmarks, but has several gaps in testing infrastructure, data availability, and complete feature releases.

---

## 1. Project Purpose & Overview

### What is GUI-Actor?

GUI-Actor addresses a fundamental question in GUI automation: *How should AI agents interact with graphical interfaces?*

Traditional approaches generate screen coordinates as text tokens (e.g., "x=123, y=456"), but this suffers from:
- **Weak spatial-semantic alignment**: Text-based coordinate generation doesn't align well with visual understanding
- **Ambiguous supervision signals**: Coordinate prediction as text tokens lacks clear grounding supervision
- **Granularity mismatch**: Mismatch between vision encoder patches and action space precision

### Solution Approach

GUI-Actor mimics human behavior—humans don't calculate precise coordinates before clicking; they perceive the target element and interact directly. The model uses:

1. **Attention-based Action Head**: Visual attention mechanisms instead of text-based coordinate generation
2. **Multi-candidate Generation**: Produces multiple candidate regions in a single forward pass
3. **Grounding Verifier**: Evaluates and selects the most plausible action region
4. **State-of-the-art Performance**: Achieves superior results on ScreenSpot benchmarks

### Key Achievements

- GUI-Actor-7B surpasses UI-TARS-72B (10x larger) on ScreenSpot-Pro: **44.6** vs 38.1
- Outperforms comparable models across multiple benchmarks
- Supports multiple model sizes: 2B, 3B, and 7B parameters
- Built on Qwen2-VL and Qwen2.5-VL backbones

---

## 2. Repository Contents

### Directory Structure

```
/home/user/GUI-Actor/
├── src/gui_actor/          # Core source code (~1,631 lines)
│   ├── modeling.py         # Model architecture (361 lines)
│   ├── inference.py        # Inference pipeline (298 lines)
│   ├── dataset.py          # Data loading (534 lines)
│   ├── trainer.py          # Training logic (313 lines)
│   ├── constants.py        # Configuration constants (41 lines)
│   └── utils.py            # Utilities (90 lines)
├── eval/                   # Evaluation scripts (~859 lines)
│   ├── screenSpot.py       # ScreenSpot benchmark
│   ├── screenSpot_v2.py    # ScreenSpot-v2 benchmark
│   └── screenSpot_pro.py   # ScreenSpot-Pro benchmark
├── verifier/              # Grounding verifier module (~1,218 lines)
│   ├── verifier_model.py   # Verifier implementation (363 lines)
│   ├── verifier_data_generation.py
│   ├── eval_ss_with_verifier.py
│   └── ScreenSpot-v2-new/  # Converted dataset
├── scripts/               # Training scripts
│   ├── warmup.sh          # Stage 1: Warmup training
│   ├── train.sh           # Stage 2: Full training
│   └── zero3.json         # DeepSpeed ZeRO-3 config
├── data/
│   └── data_config.yaml   # Training data paths
├── assets/images/         # Documentation images
├── .github/workflows/     # CI/CD (CodeQL security scanning)
├── pyproject.toml         # Dependencies & build config
├── README.md              # Main documentation
└── LICENSE                # MIT License
```

### Core Components

#### 1. Model Architecture (`src/gui_actor/modeling.py:361`)

```python
Qwen2VLForConditionalGenerationWithPointer
├── Base: Qwen2VLForConditionalGeneration
├── multi_patch_pointer_head: VisionHead_MultiPatch
│   ├── projection_enc: Visual feature projection
│   ├── projection_dec: Text feature projection
│   └── self_attention: MultiheadAttention
└── Loss: Combined LM loss + pointer loss (KL divergence)
```

Key innovations:
- Multi-patch attention mechanism
- Self-attention on visual features before cross-attention
- Configurable loss weights for training flexibility

#### 2. Inference Pipeline (`src/gui_actor/inference.py:298`)

- Processes conversations with vision info
- Forces special token sequences using `ForceFollowTokensLogitsProcessor`
- Extracts attention scores from action head
- Groups regions using BFS (Breadth-First Search)
- Selects top-k candidate regions

#### 3. Training Pipeline (`src/gui_actor/trainer.py:313`, `train.py:315`)

Two-stage training approach:
1. **Warmup**: Train only pointer head and new token embeddings
2. **Full Training**: Train all parameters

Features:
- Custom parameter grouping for different learning rates
- DeepSpeed ZeRO-3 optimization for large models
- Gradient checkpointing for memory efficiency
- Mixed precision (bfloat16) training

#### 4. Grounding Verifier (`verifier/verifier_model.py:363`)

- Binary classification for grounding correctness
- Input: Image with red circle marking + instruction
- Score-based selection with adaptive thresholds
- Built on UITARS-SFT-2B checkpoint

---

## 3. What's Been Done

### Fully Implemented Features ✅

1. **Core Architecture**
   - Multi-patch pointer head implementation
   - Attention-based visual grounding
   - Integration with Qwen2-VL backbone
   - Custom loss functions (LM loss + pointer loss)

2. **Training Infrastructure**
   - Two-stage training pipeline (warmup + full)
   - DeepSpeed ZeRO-3 integration
   - Custom trainer with parameter grouping
   - Gradient checkpointing and mixed precision

3. **Inference System**
   - Complete inference pipeline
   - Region grouping algorithm (BFS)
   - Top-k candidate selection
   - Support for various image formats

4. **Evaluation Framework**
   - ScreenSpot benchmark evaluation
   - ScreenSpot-v2 benchmark evaluation
   - ScreenSpot-Pro benchmark evaluation
   - Comprehensive metrics calculation

5. **Model Releases**
   - GUI-Actor-2B-Qwen2-VL on HuggingFace
   - GUI-Actor-7B-Qwen2-VL on HuggingFace
   - Pre-trained checkpoints available

6. **Verifier Module**
   - Verifier model implementation
   - Data generation pipeline
   - Integration with evaluation scripts
   - Performance improvements demonstrated

7. **Documentation**
   - Comprehensive README with examples
   - Citation information
   - Installation instructions
   - Usage examples

### Development Infrastructure ✅

- **Version Control**: Git with proper .gitignore
- **CI/CD**: GitHub Actions for CodeQL security scanning
- **Code Quality**: Ruff linting configured
- **Pre-commit Hooks**: Configured for code quality
- **Dependency Management**: PDM for package management

---

## 4. What's Working Well

### Technical Performance ✅

1. **State-of-the-Art Results**
   - GUI-Actor-7B achieves 44.6 on ScreenSpot-Pro (best in class)
   - Outperforms models 10x larger (vs UI-TARS-72B)
   - Consistent performance across all benchmarks
   - Verifier provides 3-4 point improvements

2. **Architecture Benefits**
   - Coordinate-free grounding more closely mimics human behavior
   - Multi-candidate generation in single forward pass
   - Efficient attention mechanism
   - Good generalization to unseen resolutions

3. **Code Quality**
   - Clean separation of concerns
   - Modular architecture
   - Well-structured codebase
   - Clear file organization

4. **Scalability**
   - Supports multiple model sizes (2B, 3B, 7B)
   - Works with both Qwen2-VL and Qwen2.5-VL backbones
   - Efficient memory usage with gradient checkpointing
   - Multi-GPU training support

### Research Impact ✅

- Published on arXiv
- Models available on HuggingFace
- Active development from Microsoft Research team
- Strong benchmark results attracting community attention

---

## 5. What's Not Working / Issues

### Critical Gaps ❌

#### 1. **No Test Coverage** (HIGH PRIORITY)
**Status**: Zero formal tests
**Impact**: HIGH - Production readiness blocked

- `pytest>=8.2.2` listed as dev dependency but no tests exist
- No unit tests for core functionality
- No integration tests for training/inference
- No test fixtures or test data
- Reliance on evaluation scripts as de-facto testing

**Risks**:
- Breaking changes may go undetected
- Refactoring is risky without test coverage
- New contributors cannot verify their changes
- Regression bugs may be introduced

**Location**: No `/tests/` directory exists

---

#### 2. **Incomplete Verifier Release** (MEDIUM PRIORITY)
**Status**: Code exists but marked incomplete in README
**Impact**: MEDIUM - Feature partially available

From `README.md:62`:
```markdown
- [ ] Code for grounding verifier
```

**What's Missing**:
- Complete integration with Aguvis SFT training
- Full training pipeline documentation
- Verifier-specific documentation incomplete
- Some TODO comments in verifier code

**Evidence**:
- `verifier/eval_ss_with_verifier.py:430` has TODO comment
- `verifier/eval_ss_with_verifier.py:497` has translation TODO
- README marks verifier as incomplete

---

#### 3. **Training Data Not Available** (MEDIUM PRIORITY)
**Status**: Not publicly released
**Impact**: MEDIUM - Users cannot reproduce training

From `README.md:116`:
```markdown
1. Download the processed data from [here (coming soon)]().
```

**Issues**:
- Hardcoded paths in `data/data_config.yaml` pointing to `/mnt/datasets/`
- No data download scripts
- No data processing pipeline publicly available
- Users cannot fine-tune or retrain models

**Affected Files**:
- `data/data_config.yaml` - All paths hardcoded
- `src/gui_actor/dataset.py` - Assumes specific data format

---

#### 4. **Qwen2.5-VL Support Incomplete** (LOW PRIORITY)
**Status**: Results shown but implementation not public
**Impact**: LOW - Research results available, code pending

From `README.md:63`:
```markdown
- [ ] Support for Qwen2.5-VL
```

**Status**:
- Results tables show Qwen2.5-VL performance
- No public code for Qwen2.5-VL training/inference
- Marked as TODO in roadmap

---

### Code Quality Issues ⚠️

#### 1. **Limited Documentation**
- No API documentation
- Missing docstrings in many functions
- No type hints in most functions
- Limited inline comments for complex logic

**Examples**:
- `src/gui_actor/modeling.py` - Minimal function docstrings
- `src/gui_actor/inference.py` - Complex logic lacks comments

---

#### 2. **Hardcoded Configurations**
- No environment variable support for paths
- Configuration values scattered across files
- Limited flexibility for different deployments

**Examples**:
- `data/data_config.yaml` - All paths hardcoded to `/mnt/datasets/`
- No `.env` support

---

#### 3. **Error Handling Gaps**
- Limited try-catch blocks
- Minimal input validation
- Potential for cryptic errors with wrong inputs

**Examples**:
- `src/gui_actor/inference.py` - Limited validation of conversation format
- `src/gui_actor/dataset.py` - Some error handling but could be improved

---

#### 4. **Memory Management Concerns**
- No explicit memory cleanup in inference
- Potential OOM issues with many sequential inferences
- No guidance on batching strategies

---

### Known TODOs in Code

1. **`src/gui_actor/modeling.py:207`**
   ```python
   # if we get 4D attention mask we cannot calculate rope deltas anymore. TODO @raushan fixme
   ```

2. **`verifier/eval_ss_with_verifier.py:430`**
   ```python
   # # TODO: comment out function calls based on your need
   ```

3. **`verifier/eval_ss_with_verifier.py:497`**
   ```python
   # TODO: Translate the data
   ```

4. **Deprecated Code**
   - `src/gui_actor/modeling.py:322` - Single-patch mode marked as deprecated but still in codebase

---

## 6. What's Left to Do

### High Priority 🔴

#### 1. Implement Comprehensive Testing
**Effort**: HIGH | **Impact**: HIGH

- [ ] Create test infrastructure
  - [ ] Set up pytest configuration
  - [ ] Create test fixtures for sample data
  - [ ] Add test data to repository
- [ ] Unit tests for core modules
  - [ ] Test `modeling.py` - model initialization, forward pass
  - [ ] Test `inference.py` - region extraction, grouping logic
  - [ ] Test `dataset.py` - data loading, preprocessing
  - [ ] Test `utils.py` - visualization functions
- [ ] Integration tests
  - [ ] Test full inference pipeline
  - [ ] Test training setup (without full training run)
  - [ ] Test evaluation scripts
- [ ] Add CI/CD testing
  - [ ] Add test runs to GitHub Actions
  - [ ] Set up coverage reporting
  - [ ] Enforce minimum coverage thresholds

**Files to Create**:
- `tests/test_modeling.py`
- `tests/test_inference.py`
- `tests/test_dataset.py`
- `tests/test_utils.py`
- `tests/conftest.py` (pytest fixtures)
- `tests/fixtures/` (test data)
- `.github/workflows/tests.yml`

---

#### 2. Release Training Data or Data Processing Pipeline
**Effort**: MEDIUM | **Impact**: HIGH

- [ ] Option A: Release processed training data
  - [ ] Prepare data repository on HuggingFace Datasets
  - [ ] Create data loading examples
  - [ ] Update `data_config.yaml` with public paths
- [ ] Option B: Release data processing scripts
  - [ ] Document data sources
  - [ ] Create data download scripts
  - [ ] Create data preprocessing scripts
  - [ ] Add data format conversion utilities
- [ ] Add environment variable support
  - [ ] Replace hardcoded paths with env vars
  - [ ] Create `.env.example` template
  - [ ] Update documentation

**Files to Modify**:
- `data/data_config.yaml` - Add env var support
- `src/gui_actor/dataset.py` - Support flexible paths
- Create `scripts/download_data.sh`
- Create `scripts/process_data.py`

---

#### 3. Complete Verifier Documentation and Release
**Effort**: MEDIUM | **Impact**: MEDIUM

- [ ] Complete verifier implementation
  - [ ] Resolve TODO at `verifier/eval_ss_with_verifier.py:430`
  - [ ] Resolve TODO at `verifier/eval_ss_with_verifier.py:497`
  - [ ] Document verifier training process
- [ ] Improve verifier documentation
  - [ ] Add comprehensive README in `verifier/`
  - [ ] Document verifier architecture
  - [ ] Add usage examples
  - [ ] Document integration with main model
- [ ] Release verifier checkpoints
  - [ ] Upload to HuggingFace
  - [ ] Document checkpoint usage

**Files to Modify/Create**:
- `verifier/README.md` - Expand with complete documentation
- `verifier/eval_ss_with_verifier.py` - Resolve TODOs
- Update main `README.md` - Check off verifier TODO

---

### Medium Priority 🟡

#### 4. Add Comprehensive API Documentation
**Effort**: MEDIUM | **Impact**: MEDIUM

- [ ] Add docstrings to all public functions
- [ ] Add type hints throughout codebase
- [ ] Generate API documentation (Sphinx or MkDocs)
- [ ] Create developer guide
- [ ] Document architecture decisions

**Files to Modify**: All `.py` files in `src/gui_actor/`

---

#### 5. Improve Configuration Management
**Effort**: LOW | **Impact**: MEDIUM

- [ ] Centralize configuration
- [ ] Add environment variable support
- [ ] Create configuration validation
- [ ] Support multiple environment configs (dev, prod, test)

**Files to Create/Modify**:
- `src/gui_actor/config.py` - Central configuration
- `.env.example` - Environment template
- Update all scripts to use centralized config

---

#### 6. Implement Qwen2.5-VL Support
**Effort**: MEDIUM | **Impact**: MEDIUM

- [ ] Add Qwen2.5-VL training code
- [ ] Add Qwen2.5-VL inference code
- [ ] Update documentation
- [ ] Release Qwen2.5-VL checkpoints

**Files to Modify**:
- Update `README.md` - Check off TODO
- Potentially `src/gui_actor/modeling.py` - Add Qwen2.5-VL support

---

### Low Priority 🟢

#### 7. Create Demo Application
**Effort**: MEDIUM | **Impact**: LOW

- [ ] Create web-based demo (Gradio or Streamlit)
- [ ] Create interactive notebook
- [ ] Deploy demo to HuggingFace Spaces
- [ ] Add video demonstrations

**Files to Create**:
- `demo/app.py` - Gradio/Streamlit app
- `demo/notebook.ipynb` - Interactive notebook
- Update `README.md` - Check off demo TODO

---

#### 8. Improve Error Handling and Validation
**Effort**: MEDIUM | **Impact**: LOW

- [ ] Add input validation to all public functions
- [ ] Improve error messages
- [ ] Add logging throughout codebase
- [ ] Create troubleshooting guide

---

#### 9. Add Performance Optimizations
**Effort**: HIGH | **Impact**: LOW

- [ ] Optimize inference speed
- [ ] Add batching support for inference
- [ ] Implement caching mechanisms
- [ ] Profile and optimize hot paths
- [ ] Add memory cleanup utilities

---

#### 10. Clean Up Deprecated Code
**Effort**: LOW | **Impact**: LOW

- [ ] Remove single-patch mode from `modeling.py:322`
- [ ] Review and remove other deprecated code
- [ ] Update comments

---

## 7. What to Do Next

### Immediate Action Items (This Sprint)

#### 1. Set Up Basic Testing Infrastructure
**Owner**: Development Team
**Timeline**: 1-2 days

```bash
# Step 1: Create test directory structure
mkdir -p tests/fixtures
touch tests/__init__.py
touch tests/conftest.py

# Step 2: Create basic test files
touch tests/test_modeling.py
touch tests/test_inference.py
touch tests/test_dataset.py
```

**First Tests to Write**:
1. Model initialization test
2. Inference basic functionality test
3. Dataset loading test

---

#### 2. Add Environment Variable Support
**Owner**: Development Team
**Timeline**: 1 day

```bash
# Step 1: Create .env.example
cat > .env.example << EOF
# Data paths
TRAINING_DATA_PATH=/path/to/data
UGROUND_IMAGES_PATH=/path/to/images

# Model paths
MODEL_CHECKPOINT_PATH=/path/to/checkpoints

# Training config
LEARNING_RATE=1e-4
BATCH_SIZE=1
EOF

# Step 2: Update data_config.yaml to use env vars
# Step 3: Install python-dotenv
```

---

#### 3. Document Known Issues
**Owner**: Development Team
**Timeline**: 2 hours

Create `KNOWN_ISSUES.md`:
- List all TODOs from code
- Document workarounds
- Link to related GitHub issues

---

### Short-term Goals (Next 2 Weeks)

1. **Testing Coverage**: Achieve 50% test coverage for core modules
2. **Data Pipeline**: Release data processing scripts OR upload processed data
3. **Verifier**: Resolve all TODOs and update documentation
4. **Documentation**: Add docstrings to all public functions

---

### Medium-term Goals (Next Month)

1. **Testing Coverage**: Achieve 80% test coverage
2. **CI/CD**: Add automated testing to GitHub Actions
3. **Demo**: Create basic Gradio demo
4. **Qwen2.5-VL**: Release training/inference code

---

### Long-term Goals (Next Quarter)

1. **Production Readiness**: Full test coverage, comprehensive docs
2. **Performance**: Optimize inference speed, add batching
3. **Community**: Engage with users, address issues
4. **Research**: Continue improving model architecture

---

## 8. Technical Debt Summary

### High Priority Technical Debt

| Item | Impact | Effort | Risk |
|------|--------|--------|------|
| No test coverage | HIGH | HIGH | HIGH |
| Hardcoded paths | MEDIUM | LOW | MEDIUM |
| Missing training data | HIGH | HIGH | LOW |
| Incomplete verifier | MEDIUM | MEDIUM | LOW |

### Medium Priority Technical Debt

| Item | Impact | Effort | Risk |
|------|--------|--------|------|
| No API docs | MEDIUM | MEDIUM | LOW |
| Limited error handling | MEDIUM | MEDIUM | LOW |
| No type hints | LOW | MEDIUM | LOW |
| Memory management | MEDIUM | HIGH | MEDIUM |

---

## 9. Recommendations

### For Immediate Action

1. **Start with Testing**: This is the most critical gap blocking production use
   - Begin with integration tests for inference pipeline
   - Add unit tests for utility functions
   - Set up CI/CD for automated testing

2. **Improve Configuration**: Make the codebase more flexible
   - Add environment variable support
   - Create configuration validation
   - Document setup for different environments

3. **Complete Verifier Release**: Finish what's started
   - Resolve remaining TODOs
   - Improve documentation
   - Make it a complete feature

### For Development Workflow

1. **Establish Development Guidelines**
   - Require tests for new features
   - Enforce type hints
   - Mandate docstrings for public APIs

2. **Improve CI/CD**
   - Add automated testing
   - Add coverage reporting
   - Add linting checks

3. **Better Documentation**
   - API reference
   - Developer guide
   - Troubleshooting guide

### For Community Engagement

1. **Release Training Resources**
   - Either data or processing scripts
   - Enable community to fine-tune models

2. **Create Demo**
   - Lower barrier to entry
   - Show capabilities
   - Attract users

3. **Engage with Issues**
   - Monitor GitHub issues
   - Provide support
   - Incorporate feedback

---

## 10. Success Metrics

### Code Quality Metrics

- **Test Coverage**: Currently 0% → Target 80%
- **Documentation Coverage**: Currently ~30% → Target 90%
- **Type Hint Coverage**: Currently ~10% → Target 80%

### Project Health Metrics

- **Open Issues**: Track and reduce
- **Community Engagement**: Track stars, forks, citations
- **Model Downloads**: Monitor HuggingFace downloads
- **Performance**: Maintain benchmark leadership

### Development Velocity

- **Time to Setup**: Currently manual → Target automated
- **Time to Train**: Document and optimize
- **Time to Deploy**: Create deployment guides

---

## Conclusion

GUI-Actor is a high-quality research project with state-of-the-art results and clean architecture. The core implementation is solid and demonstrates novel approaches to GUI grounding. However, to transition from research prototype to production-ready system, the project needs:

1. **Comprehensive testing infrastructure** (highest priority)
2. **Public training data or processing pipeline**
3. **Complete verifier implementation**
4. **Better documentation and configuration management**

The technical foundation is excellent—addressing these gaps will enable broader adoption and community contributions while maintaining the project's technical excellence.

---

**Document Status**: Complete
**Next Review**: After addressing high-priority items
**Maintained By**: Development Team
