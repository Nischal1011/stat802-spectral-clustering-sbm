# Spectral Clustering in Stochastic Block Models

This repository contains simulation code and figures for my STAT 802 final project on spectral clustering in stochastic block models. The project is based mainly on the paper

**Lei, J. and Rinaldo, A. (2015)**  
*Consistency of spectral clustering in stochastic block models*  
Annals of Statistics, 43(1), 215–237.

## Overview

The goal of the project is to understand why spectral clustering can recover hidden communities in the stochastic block model.

The main theoretical picture is the following.

1. The population adjacency matrix has low-rank block structure.
2. Its leading eigenvectors encode the community labels.
3. The observed adjacency matrix stays close to the population matrix in spectral norm.
4. The empirical eigenspace is therefore close to the population eigenspace.
5. Running k-means on the empirical spectral embedding leads to a small misclassification rate.

The simulations in this repository are designed to illustrate that perturbation-based explanation empirically.

## Files

- `sbm_experiments.py`: Main experiment script.
- `requirements.txt`: Python dependencies.
- `figures/`: Output directory for generated PNG figures.

## Requirements

- Python 3.8+
- `numpy`
- `scipy`
- `scikit-learn`
- `matplotlib`

Install requirements with:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run all experiments and save plots to the `figures/` directory:

```bash
python sbm_experiments.py
```

Run a single experiment by name:

```bash
python sbm_experiments.py --exp 1
python sbm_experiments.py --exp 2
python sbm_experiments.py --exp 2b
python sbm_experiments.py --exp 3
python sbm_experiments.py --exp 4
```

## Experiments

1. Misclassification rate vs. graph size `n`
2. Eigengap probe
2b. Davis-Kahan theoretical bound vs empirical rate
3. Regime map over `(a, b)` in the logarithmic regime
4. Degree-corrected SBM robustness

## Description of experiments

### Experiment 1
Misclassification rate versus network size for a balanced two-community stochastic block model. This experiment also reports the fraction of trials with exact recovery.

### Experiment 2
Probe of the role of the population eigengap as the between-community probability changes.

### Experiment 2b
Direct comparison between the empirical error curve and the shape of the Lei–Rinaldo / Davis–Kahan style bound

$$
\frac{K \, \|A-\mathbb{E}A\|_{2}^{2}}
     {n \cdot \mathrm{gap}^{2}}
$$

This is the main diagnostic figure for understanding which part of the bound drives the transition.

### Experiment 3
Regime map in the logarithmic scaling

$$
p = \frac{a \log n}{n},
\qquad
q = \frac{b \log n}{n}
$$

with the exact recovery threshold overlaid.

### Experiment 4
Robustness check under degree heterogeneity using a degree-corrected stochastic block model.

## Notes

- The code is written for clarity and reproducibility rather than maximum efficiency.
- The theoretical paper uses a sharper spectral bound for binary random matrices than a generic matrix Bernstein argument.
- The simulations here are meant to illustrate the perturbation-theoretic picture, not to verify exact constants.

## Reference

Lei, J. and Rinaldo, A. (2015).  
Consistency of spectral clustering in stochastic block models.  
Annals of Statistics, 43(1), 215–237.

## Output

Generated plots are saved as PNG files in `figures/`.
