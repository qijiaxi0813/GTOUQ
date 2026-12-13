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

## Abstract

Accurate aerodynamic field prediction over complex three-dimensional geometries is a key problem in data-driven computational aerodynamics. However, most existing neural-operator-based surrogate models mainly emphasize deterministic point prediction, while providing limited characterization of predictive uncertainty. To address this issue, this work proposes GTOUQ, an uncertainty-aware graph Transformer-based operator framework for surface pressure prediction on vehicle surface mesh graphs. The proposed framework integrates PatchGTO as the geometric representation backbone, an Implicit Quantile Network (IQN) head for node-wise pressure quantile estimation, and global–local hybrid conformal prediction for post-hoc interval calibration. Experiments on three-dimensional vehicle aerodynamic datasets show that the proposed framework provides accurate point predictions ($R^2 = 0.9576$) and empirical uncertainty calibration (95.00% empirical coverage at the 95% target level and 89.77% empirical coverage at the 90% target level). Frozen-backbone transfer with labeled target-domain calibration using 10% of the target vehicles restores empirical coverage close to the nominal level. These results support uncertainty-aware surrogate modeling for preliminary pressure-related aerodynamic assessment.

## Method Framework

<p align="center">
  <a href="assets/main_framework.pdf"><img src="assets/main_framework.png" alt="GTOUQ pipeline: geometry graph, PatchGTO with IQN heads, conformal calibration, and calibrated output" width="100%"></a>
</p>

<p align="center"><em>GTOUQ framework illustrated with the PatchGTO-IQN model and global, local block, and hybrid conformal calibration.</em></p>

## Main Results

<p align="center">
  <a href="assets/Error_Uncertainty_Coupling_Map_2.pdf"><img src="assets/Error_Uncertainty_Coupling_Map_2.png" alt="Pressure prediction, error, and interval-width maps" width="100%"></a>
</p>
<p align="center"><em>Pressure prediction and uncertainty calibration on a test vehicle.</em></p>

<p align="center">
  <a href="assets/Error_Uncertainty_Coupling_Map_1D.pdf"><img src="assets/Error_Uncertainty_Coupling_Map_1D.png" alt="Pressure profiles and prediction intervals along the left wheel and middle body" width="80%"></a>
</p>
<p align="center"><em>Pressure profiles and prediction intervals along selected surface sections.</em></p>

## Environment and Usage

Tested with Python 3.10, PyTorch 1.13.1 and CUDA 11.6:

```bash
conda create -n gtouq python=3.10 -y
conda activate gtouq
pip install torch==1.13.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
pip install torch-scatter==2.1.1 -f https://data.pyg.org/whl/torch-1.13.1+cu116.html
pip install -r requirements.txt
```

### Run the demonstration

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
For full-data experiments, obtain [DrivAerNet++](https://arxiv.org/abs/2406.09624)
and place the listed VTK files in `data/full/{train,cali,test}/`. The included
examples retain the dataset's [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms.

For full training, inference, calibration commands and references, see [Training and Evaluation](docs/training-and-references.md).

## For the Other Baseline Models

Related code and method references:

- **Patch-Solver and PatchGTO:** [Transformer-based neural operators for 3D wind field prediction](https://github.com/ZjuMachine/Transformer-based-Neural-Operators-for-3D-Wind-Field-Prediction-over-Complex-Mountainous-Terrain)
- **AeroGTO:** [GitHub repository](https://github.com/pengwei07/AeroGTO) · [Paper](https://doi.org/10.1609/aaai.v39i18.34083)
- **MC Dropout:** [Dropout as a Bayesian Approximation](https://arxiv.org/abs/1506.02142)
- **Deep Ensembles:** [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474)
- **Implicit Quantile Networks (IQN):** [Paper](https://arxiv.org/abs/1806.06923)
- **Conformalized Quantile Regression (CQR):** [Paper](https://arxiv.org/abs/1905.03222)
