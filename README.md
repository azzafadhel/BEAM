# Discovery of Feasible 3D Printing Configurations for Metal Alloys via AI-driven Adaptive Experimental Design

This repository contains the code for the paper.

## Structure
```
├── run.py              entry point
├── requirements.txt    pinned dependencies
├── LICENSE             GPL-3.0
├── BEAM/
│   ├── Beam.py         main loop and candidate selection
│   ├── models.py       k-nearest-neighbor surrogate model
│   ├── policies.py     acquisition strategies
│   └── createdata.py   data loading
├── data/
│   ├── points.txt      evaluated configurations
│   └── labels.txt      print outcomes (1 or 0)
└── results/            created by run.py
```

To rank new candidates, add `data/unlabeled_500_laser_power.csv` (not included), which lists the possible configurations for a laser power of 500 W. It can be generated from the ranges in Section 6.1 of the paper.

## Installation
```bash
pip install -r requirements.txt
```
Tested with Python 3.13. NumPy is pinned because the code does not run on NumPy 2.5.

## Usage
Run the algorithm with:
```bash
python run.py
```
This loads training data, applies BEAM to select the most promising candidate, and outputs the next configuration for evaluation.

Outputs are written to `results/`. The candidate file needs a header row and the same 12 columns, in the same order, as `data/points.txt`. If it is missing, `run.py` runs only on the training data and skips candidate selection.

## Data format
Each row of `data/points.txt` is one printed configuration. The matching row of `data/labels.txt` is 1 for a successful print and 0 otherwise. Partially successful prints (rated 0.5 in the lab records) are labeled 0.

| Column | Parameter |
|---|---|
| 1 | Feed (RPM) |
| 2 | Gas flow (L/min) |
| 3 | Laser power (W) |
| 4 | Distance between paths |
| 5 | Length |
| 6 | Width |
| 7 | Interpass wait (s) |
| 8 | Thickness of Inconel |
| 9 | Scan speed (mm/min) |
| 10 | Layer height (mm) |
| 11, 12 | Hatching pattern, encoded as below |

| Hatching | Column 11 | Column 12 |
|---|---|---|
| 45 | 0.5 | 0.5 |
| 0 | 1 | 0 |
| 0*90 | 1 | 1 |
| 0*180 | 1 | 2 |

## Deployment videos
Videos of the deployment are available on [Google Drive](https://drive.google.com/drive/folders/1InvqrAHd2lZzu9StuaUX0jMKihAJc2iW?usp=sharing).

## Citation
```bibtex
@inproceedings{fadhel2026beam,
  title     = {Discovery of Feasible 3D Printing Configurations for Metal Alloys via AI-driven Adaptive Experimental Design},
  author    = {Fadhel, Azza and Zuckschwerdt, Nathaniel W. and Deshwal, Aryan and Bose, Susmita and Bandyopadhyay, Amit and Doppa, Jana},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  pages     = {39939--39948},
  year      = {2026}
}
```

## Our contributions
Our method, BEAM (Bayesian Experimental design for Additive Manufacturing), is inspired by active search and applies it to discovering feasible process parameters for metal alloys. This work provides:

- a formulation of 3D printing parameter discovery as an adaptive experimental design problem;
- batch selection of configurations for lab validation, and ranking of new candidate configurations;
- experimental data for GRCop-42 printed by Directed Energy Deposition;
- deployment in the lab, which found defect-free configurations at 950, 700, 600 and 500 W.

## Acknowledgments
Our implementation builds on [ActiveSearch](https://github.com/MatthewGleeson/ActiveSearch) by Matthew Gleeson, a Python implementation of [Efficient Nonmyopic Active Search](https://proceedings.mlr.press/v70/jiang17d.html) (Jiang et al., ICML 2017). We modified it in 2025 and 2026 for the BEAM application.

## License
Released under the GNU General Public License v3.0, the license declared by ActiveSearch. See [LICENSE](LICENSE).
