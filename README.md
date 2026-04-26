# KTC 2023 Benchmark Framework

Complete evaluation and visualization framework for the **Kuopio Tomography Challenge 2023** (Electrical Impedance Tomography).

---

## Project Structure

```
ktc_framework/
├── run_benchmark.py              # Main entry point
├── configs/
│   └── default.yaml              # Configuration file
├── src/
│   ├── data_loader.py            # KTC dataset loader
│   ├── method_adapter.py         # API adapter for methods
│   ├── methods/
│   │   └── ktc_methods.py        # 3 reconstruction methods
│   ├── metrics/
│   │   └── evaluator.py          # Official + complementary metrics
│   ├── visualization/
│   │   └── dashboard.py          # Charts, overlays, HTML report
│   └── experiment_runner.py      # Orchestrates everything
├── data/
│   └── ktc2023/                  # Put KTC dataset here
├── outputs/                      # Results and figures
└── requirements.txt
```

---

## What Your Professor Asked For

| Requirement | Where to Find | File |
|---|---|---|
| **3 Methods** | Included in framework | `src/methods/ktc_methods.py` |
| Method 1: Linear + Otsu (Baseline) | Organizer's example method | `LinearReconstructor` |
| Method 2: Gauss-Newton + TV | Stronger model-based method | `GaussNewtonTVReconstructor` |
| Method 3: CNN Post-Processing | Deep learning approach | `CNNPostProcessor` |
| **Data Loader** | Reads KTC .mat files | `src/data_loader.py` |
| **API Adapter** | Standardized interface | `src/method_adapter.py` |
| **Evaluation Metrics** | Official SSIM + extras | `src/metrics/evaluator.py` |
| **7 Levels Comparison** | Per-level visualizations + stats | Auto-generated in `outputs/` |

---

## Quick Start

### 1. Install Dependencies

```bash
cd ktc_framework
pip install -r requirements.txt
```

### 2. Get the KTC Dataset

Download from Zenodo: **https://doi.org/10.5281/zenodo.10986692**

Place the data in this structure:
```
data/ktc2023/
├── Training/
│   └── *.mat files
└── Evaluation/
    ├── Level1/
    │   ├── A.mat
    │   ├── B.mat
    │   └── C.mat
    ├── Level2/
    ...
    └── Level7/
```

### 3. Run the Benchmark

```bash
# Run all methods on all levels
python run_benchmark.py --config configs/default.yaml

# Run specific methods and levels
python run_benchmark.py \
    --methods linear_reconstruction gauss_newton_tv cnn_postproc \
    --levels 1 4 7

# Run with debug logging
python run_benchmark.py --debug
```

### 4. View Results

Results are saved in `outputs/`:
- `results.json` - All metrics in JSON
- `results.pkl` - Full results with arrays
- `figures/comparisons/` - Side-by-side reconstructions
- `figures/overlays/` - Error overlays (green=correct, red=FP, blue=FN)
- `figures/level_summaries/` - Per-level grids
- `figures/charts/` - Bar charts and line plots
- `figures/dashboard.html` - Complete HTML report

---

## The 3 Methods Explained

### Method 1: `linear_reconstruction` (Baseline)

**Type:** Model-based, one-step linearized method

**How it works:**
1. Compute voltage difference from homogeneous reference phantom
2. Backproject to create a conductivity image
3. Apply Gaussian smoothing (simulates FEM interpolation)
4. Segment into 3 classes using **Otsu's thresholding method**

**Why use it:** This is the method the KTC organizers provided as an example. It's fast and simple, making it an excellent baseline.

**Reference:** KTC 2023 Instructions, Appendix B

---

### Method 2: `gauss_newton_tv` (Advanced Model-Based)

**Type:** Iterative variational method

**How it works:**
1. Start with linear reconstruction
2. Iteratively refine using **Gauss-Newton** optimization
3. Apply **Total Variation (TV) regularization** to preserve edges while removing noise
4. Segment with adaptive thresholding

**Why use it:** TV regularization is one of the most effective techniques for EIT because it preserves sharp inclusion boundaries (unlike Gaussian smoothing which blurs edges).

**Reference:** Kaipio & Somersalo, Statistical and Computational Inverse Problems

---

### Method 3: `cnn_postproc` (Deep Learning)

**Type:** Learned post-processing network

**How it works:**
1. Generate baseline input (same as Method 1)
2. Pass through a **3-layer convolutional neural network**
3. Network outputs class scores per pixel
4. Argmax gives final segmentation

**Why use it:** Deep learning can learn to remove EIT-specific artifacts (like electrode errors) that traditional methods struggle with. The KTC2023-ABC1 team used this approach successfully.

**Reference:** Gutierrez et al., KTC2023-ABC1 submission

---

## Understanding the 7 Difficulty Levels

| Level | Electrodes | Measurements | Challenge |
|-------|-----------|--------------|-----------|
| 1 | 32 | 2356 | Full data, simple shapes |
| 2 | 30 | ~1920 | Slightly reduced |
| 3 | 28 | ~1540 | More reduction |
| 4 | 24 | 1200 | Half coverage, harder shapes |
| 5 | 20 | ~900 | Significantly reduced |
| 6 | ~24 | ~700 | Very limited data |
| 7 | ~16 | 513 | Minimal measurements, complex shapes |

As levels increase:
- **Fewer measurements** (electrodes removed)
- **Harder shapes** (more inclusions, complex geometry)
- **More ill-posed** inverse problem

---

## Evaluation Metrics

### Official KTC Scoring

The official score combines:
- **SSIM_conductive**: Structural similarity for class 2 (conductive inclusions)
- **SSIM_resistive**: Structural similarity for class 1 (resistive inclusions)
- **Failure detection**: Completely wrong reconstructions get score = 0

```python
official_score = SSIM_conductive + SSIM_resistive
```

**Why SSIM?** Unlike pixel accuracy, SSIM captures structural information (shapes, boundaries) which is more important than exact pixel matching in EIT.

### Complementary Metrics

| Metric | What it Measures |
|--------|-----------------|
| Dice Score | Overlap between predicted and true inclusions (per class) |
| IoU (Jaccard) | Similar to Dice but penalizes false positives more |
| Pixel Accuracy | Overall % of correctly classified pixels |
| Precision | Of predicted inclusions, how many are correct? |
| Recall | Of true inclusions, how many were found? |
| Runtime | Speed in seconds |
| Failure Detection | Boolean: is this reconstruction completely wrong? |

---

## How to Add Your Own Method

```python
from src.method_adapter import BaseReconstructor, register_method

@register_method("my_method")
class MyReconstructor(BaseReconstructor):
    def reconstruct(self, data: KTCData) -> np.ndarray:
        # Your algorithm here
        # Input: data.currents, data.voltages, data.electrode_positions
        # Output: 256×256 array with values {0, 1, 2}
        
        result = my_algorithm(data.voltages, data.currents)
        return result
    
    def postprocess(self, reconstruction: np.ndarray) -> np.ndarray:
        # Ensure 256×256 and labels {0,1,2}
        return super().postprocess(reconstruction)
```

Then run:
```bash
python run_benchmark.py --methods my_method linear_reconstruction
```

---

## Troubleshooting

### "No training data found"
The framework will automatically create **synthetic data** for testing. For real evaluation, download the KTC dataset from Zenodo.

### "MATLAB field names not found"
The loader tries multiple common field names (`U`, `voltages`, `I`, `currents`, etc.). If your .mat files use different names, edit `_parse_mat_data()` in `src/data_loader.py`.

### Import errors
Make sure you're running from the project root:
```bash
cd ktc_framework
python run_benchmark.py
```

---

## Next Steps for Your Project

1. **Week 1-2**: Get real KTC data, verify loader works, understand the format
2. **Week 3-4**: Implement the 3 methods properly (our versions are simplified)
3. **Week 5-6**: Run full benchmark across all 7 levels, collect metrics
4. **Week 7-8**: Analyze results - why does each method fail at harder levels?
5. **Week 9-10**: Improve visualizations, generate per-level failure analysis
6. **Week 11-12**: Write report, prepare presentation

### Where to Find Real Implementations

| Method | Source |
|--------|--------|
| Linear Baseline | KTC 2023 paper, Appendix B |
| Gauss-Newton TV | [OOEIT Matlab](https://github.com/PetriKuusela/OOEIT) |
| CNN Post-Processing | [KTC2023-ABC1](https://github.com/robert-abc/KTC2023-ABC1) |
| FC-UNet | [ktc2023_fcunet](https://github.com/alexdenker/ktc2023_fcunet) |
| Level-Set Methods | [Alghamdi et al. KTC paper](https://doi.org/10.3934/ammc.2024009) |

---

## Key References

1. **KTC 2023 Paper**: Räsänen et al., "Kuopio Tomography Challenge 2023", *Applied Mathematics for Modern Challenges*, 2024. [DOI: 10.3934/ammc.2024009](https://doi.org/10.3934/ammc.2024009)

2. **Dataset**: [Zenodo 10986692](https://doi.org/10.5281/zenodo.10986692)

3. **Deep Learning Review**: Denker et al., "Deep Learning Based Reconstruction Methods for EIT", 2025. [arXiv:2508.06281](https://arxiv.org/abs/2508.06281)

---

## Contact & Support

- KTC Challenge: https://fips.fi/KTC2023.php
- Dataset questions: See Zenodo record page
- Framework issues: Check README troubleshooting section
