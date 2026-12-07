# GTOUQ

Code accompanying the manuscript:

> **Learning 3D aerodynamics with uncertainty quantification based on graph transformer operator and conformal prediction**

## News

- **2026-11-05:** A revised manuscript was submitted to *Theoretical and Applied Mechanics Letters (TAML)*. The manuscript is currently under review.

## Highlights

- An uncertainty-aware 3D graph transformer framework, GTOUQ, is developed.
- Proposed global–local hybrid conformal prediction calibrates spatially heterogeneous errors.
- GTOUQ achieves high pressure prediction accuracy (R² = 0.9576) with near-nominal coverage.
- Frozen-backbone transfer restores coverage with 10% labeled target vehicles.

### Method framework

<p align="center">
  <img src="assets/main_framework.png" alt="GTOUQ pipeline: geometry graph, PatchGTO with IQN heads, conformal calibration, and calibrated output" width="100%">
</p>

<p align="center"><em>GTOUQ framework illustrated with the PatchGTO-IQN model and global, local block, and hybrid conformal calibration.</em></p>

The illustrated pipeline encodes the vehicle surface as a graph, predicts pressure
quantiles with PatchGTO-IQN, and calibrates the resulting intervals. The lower-left
panel shows the physics-dual attention mechanism used by the backbone.

Patch-Solver and the related PatchGTO implementation are available in the
[Transformer-based neural operators for 3D wind field prediction repository](https://github.com/ZjuMachine/Transformer-based-Neural-Operators-for-3D-Wind-Field-Prediction-over-Complex-Mountainous-Terrain).

### Repository structure

```text
variants/       Patch-GTO and AeroGTO training and inference code
conformal/      Global, Block and Hybrid calibration
configs/        Full-data and demonstration configurations
data/          Example VTK files and vehicle split lists
scripts/        End-to-end demonstration script
assets/         Method framework figure
```

## Quick Start

### Environment

Tested with Python 3.10, PyTorch 1.13.1 and CUDA 11.6:

```bash
conda create -n gtouq python=3.10 -y
conda activate gtouq
pip install torch==1.13.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
pip install torch-scatter==2.1.1 -f https://data.pyg.org/whl/torch-1.13.1+cu116.html
pip install -r requirements.txt
```

### Demonstration

Run from the repository root:

```bash
bash scripts/demo.sh patchgto_iqn
```

Available models: `patchgto_iqn`, `patchgto_qr`, `aerogto_iqn`, `aerogto_qr`.
The script performs one training epoch, calibration/test inference, and all three
conformal methods. Results are saved in `outputs/demo_<model>/`. The demonstration
samples 4,096 nodes at runtime and is intended to illustrate the workflow.

## Data

One complete DrivAerNet++ VTK example is provided in each of
`data/examples/{train,cali,test}/`; `cali` is reserved for conformal calibration.
The original 500/100/92 vehicle split lists are included in `data/splits/`.
For full-data experiments, obtain the dataset described in the reference below
and place the listed VTK files in `data/full/{train,cali,test}/`.

## Training and Evaluation

```bash
MODEL=patchgto_iqn
python variants/$MODEL/main_dp.py --config configs/$MODEL.json
for SPLIT in cali test; do
  python variants/$MODEL/infer.py --config configs/$MODEL.json \
    --split "$SPLIT" --checkpoint outputs/$MODEL/nn/${MODEL}_150.nn \
    --output-dir outputs/$MODEL/$SPLIT/output_npy
done
for MODE in global block hybrid; do
  MIN_SCORES=50
  if [ "$MODE" = hybrid ]; then MIN_SCORES=488746; fi
  python conformal/iqn.py --model-label "$MODEL" --mode "$MODE" --alpha 0.05 \
    --cali_dir outputs/$MODEL/cali --test_dir outputs/$MODEL/test \
    --block_shape 5,5,5 --min_scores "$MIN_SCORES" --out_root outputs/$MODEL/conformal
done
```

For QR variants, use `conformal/qr.py`. Hybrid uses gate slope 6 and bias 0.
Full configurations train for 150 epochs; full-surface inference uses vehicle
batch 1. Training monitoring uses training vehicles, leaving calibration and
test sets held out. Evaluation uses the fixed epoch-150 checkpoint above.

During IQN training, each update independently samples `tau ~ Uniform(0,1)`
for each vehicle, with loss `MSE + lambda_q * pinball` (`lambda_q=10`).
Raw IQN endpoints are ordered before calibration. `interval_alpha` sets the
inference endpoints: 0.05 queries tau=0.025 and 0.975 for a 95% interval.
Use `--interval-alpha` to query other levels. QR uses fixed training endpoints;
a different target interval requires changing its training `alpha` and retraining.

## References

- Patch-Solver and PatchGTO: *Transformer-based Neural Operators for 3D Wind Field Prediction over Complex Mountainous Terrain.* [Code](https://github.com/ZjuMachine/Transformer-based-Neural-Operators-for-3D-Wind-Field-Prediction-over-Complex-Mountainous-Terrain) · [Preprint](https://arxiv.org/abs/2605.25679).
- AeroGTO: Liu et al. *AeroGTO: An Efficient Graph-Transformer Operator for Learning Large-Scale Aerodynamics of 3D Vehicle Geometries.* AAAI, 2025. [Paper](https://doi.org/10.1609/aaai.v39i18.34083).
- IQN: Dabney et al. *Implicit Quantile Networks for Distributional Reinforcement Learning.* ICML, 2018. [Paper](https://arxiv.org/abs/1806.06923).
- QR: Koenker and Bassett. *Regression Quantiles.* Econometrica, 1978.
- CQR: Romano et al. *Conformalized Quantile Regression.* NeurIPS, 2019. [Paper](https://arxiv.org/abs/1905.03222).
- MC Dropout: Gal and Ghahramani. *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* ICML, 2016. [Paper](https://arxiv.org/abs/1506.02142).
- Deep ensembles: Lakshminarayanan et al. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS, 2017. [Paper](https://arxiv.org/abs/1612.01474).
- Mean–variance estimation: Nix and Weigend. *Estimating the Mean and Variance of the Target Probability Distribution.* ICNN, 1994.
- Bayesian neural networks: Blundell et al. *Weight Uncertainty in Neural Networks.* ICML, 2015. [Paper](https://arxiv.org/abs/1505.05424).
- Data: Elrefaie et al. *DrivAerNet++: A Large-Scale Multimodal Car Dataset with Computational Fluid Dynamics Simulations and Deep Learning Benchmarks.* NeurIPS, 2024. [Paper](https://arxiv.org/abs/2406.09624). Included examples retain the dataset's [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms.
