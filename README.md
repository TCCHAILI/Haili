\# Haili



Candidate-specific reliability assessment for 3-D ellipsoid fitting.



Given a 3-D point cloud and candidate ellipsoids produced by multiple fitters,

Haili outputs a \*\*geometric reliability probability\*\* for each candidate,

allowing one to judge which fit is trustworthy when the true ellipsoid is unknown.



\## Installation



&#x20;   pip install -r requirements.txt



\## Repository structure



| Directory | Content |

|---|---|

| `01\_Source\_Code` | Core source: 12-D diagnostic features, nine fitters, random-forest training, evaluation metrics |

| `02\_Experiments` | Experiment tables: T1 classical baselines, T2 group ablation, T3 within-case ordering, T4 calibration, T5 OOD, T6 runtime stability |

| `03\_Figures` | Paper figures (8 PNG files) |

| `04\_Validation` | Validation records: data integrity, model consistency, reproduction tests |

| `05\_Reproduction` | Reproduction scripts |



\## Quick start



&#x20;   python 05\_Reproduction/verify\_archive.py

&#x20;   python 05\_Reproduction/reproduce\_predictions.py



\## Reproduction scripts



| Script | Purpose |

|---|---|

| `verify\_archive.py` | Verify archive integrity |

| `reproduce\_predictions.py` | Recompute Core12 features and reproduce predictions |

| `reproduce\_experiments.py` | Reproduce the experiment tables |

| `reproduce\_figures.py` | Reproduce the paper figures |

| `retrain\_core12.py` | Optional: retrain from scratch (smoke test by default) |



\## Data



The full 27,000-case dataset (\~0.9 GB) and the trained models are not

distributed with this repository due to size limits. They are available from the corresponding author upon reasonable request.



\## Formal version



\- Method: Haili (internally denoted HAILI-Core12; 12-D diagnostic features: 4 residual consistency,

&#x20; 2 candidate geometry, 4 directional coverage, 2 geometric distance)

\- Probability calibration: Isotonic

\- Model source: `20261127\_190151\_full`

\- Table I uses the 750-tree reference model; the Table II ablation uses 200 trees, so its full-feature row differs from Table I.
- Environment: Python 3.14.0rc3, see `environment.txt`



\## License



See `LICENSE`.

