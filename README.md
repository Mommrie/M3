# RAG-Guided MRI-TRUS Prostate Registration

A RAG (Retrieval-Augmented Generation)-guided three-module framework for MRI-TRUS prostate multi-modal registration, targeting ultrasound-guided biopsy navigation.

## Architecture

```
New patient MRI + TRUS
    ↓
Module 1 (RAG): Retrieve similar historical cases from TCIA 641 cases → Atlas + Prior DDF
    ↓
Module 2 (Feature): Atlas visual prompt + ICL refinement + CorrVol → MRI-TRUS landmark pairs
    ↓
Module 3 (Registration): Residual deformation learning + Instance Optimization → Final DDF
```

## Key Results

### μ-RegPro Challenge Metrics (Test Set, 35 cases)

| Metric | Value |
|--------|-------|
| DSC | 0.921 |
| TRE (vox, L1/3) | 3.749 |
| HD95 (vox) | 3.43 |
| Official Score | 0.658 |

### Clinical Point-Landmark TRE (Test Set)

| Method | TRE (mm) |
|--------|----------|
| **Ours** | **11.22** |
| ConvexAdam v2 | 12.24 |
| DINO-Reg | 13.02 |
| Pre-registration | 14.40 |

## Project Structure

```
├── core/                   # Shared utilities
├── models/
│   ├── module_1_rag/       # RAG retriever (573 TCIA cases indexed)
│   ├── module_2_feature/   # Visual prompt landmark predictor (1.12M params)
│   ├── module_3_reg/       # Registration network (37.75M params, Bidi + IC)
│   └── seg_model.py        # MR segmentation model for predicted masks
├── scripts/                # Training, evaluation, and visualization scripts
├── pipelines/              # Baseline methods (12+ methods)
├── data/
│   └── process/            # Data preprocessing pipeline
└── requirements.txt
```

## Datasets

- **TCIA Prostate-MRI-US-Biopsy**: 641 cases (MRI+TRUS+Mask) → RAG knowledge base
- **μ-RegPro 2023**: 73 cases (65 train + 8 val) with GT landmarks → Training & evaluation

## Key Features

- **Three-module pipeline**: RAG retrieval → Feature matching → Registration
- **Dual-track evaluation**: Clinical point-landmark TRE + Official challenge metrics
- **Instance Optimization (IO)**: Multi-resolution, boundary loss, label Dice
- **Bidirectional training**: with inverse consistency loss
- **12+ baseline comparisons**: ConvexAdam, DINO-Reg, ANTs SyN, SAMmorph, etc.

## Environment

```bash
conda create -n mic python=3.10
conda activate mic
pip install -r requirements.txt
```

## Training

```bash
# Module 2: Feature landmark predictor
python models/module_2_feature/trainer_module2.py \
  --atlas_strategy similar --coord_loss wing

# Module 3: Registration network
python models/module_3_reg/trainer_module3.py \
  --depth 4 --bidirectional --lambda_ic 0.1
```

## Evaluation

```bash
# Pipeline evaluation (Clinical TRE)
python scripts/eval_m2_m3_pipeline.py \
  --split test --posthoc_alpha 0.2 --io_steps 300

# Official μ-RegPro Score
python scripts/eval_official_metrics.py \
  --split test --with_io --blend_before_io
```

## Citation

```
[To be added upon publication]
```

## License

[To be determined]
