# Training, Evaluation and References

Run the commands below from the repository root. See the [README](../README.md) for environment setup and data preparation.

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
