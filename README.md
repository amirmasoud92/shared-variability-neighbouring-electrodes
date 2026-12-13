# Shared trial-to-trial variability between neighbouring Utah-array electrodes

Analysis code and figure data for the manuscript "Shared trial-to-trial variability between neighbouring Utah-array electrodes in human motor cortex: implications for correlation analyses and electrode selection".

## Overview

Electrodes of a Utah array are 0.4 mm apart. Neighbouring electrodes may therefore share trial-to-trial variability that does not arise from distinct neurons. This matters in two settings:
- correlation analyses of array recordings;
- implants that read only some of their electrodes.

The study measures this sharing in public intracortical recordings from people with tetraplegia (BrainGate). It then tests possible recording-system sources in raw recordings from three macaques. It asks:

- how much more trial-to-trial variability electrodes 0.4 mm apart share than distant electrodes, once direction tuning and trial covariates are removed;
- whether electrode effects, the tuning and read-out subspaces, or array-wide components explain this excess;
- how the layout of a subset of electrodes (contiguous, random or spread) affects offline linear decoding, and how much of the difference comes from noise correlations;
- whether mixing between channels, referencing or connector-bank wiring accounts for the excess in raw macaque recordings.

This repository contains the methods behind these analyses. For each data-driven figure panel, it also contains the plotted values and a script that draws the panel. It is a methods library, not a pipeline that regenerates the paper.

## Methods

| Area | Implemented methods |
|---|---|
| Sessions and trials | Development and held-out session sets; trial selection, movement-direction label, onset distance and trial covariates; contiguous cross-validation folds |
| Residuals | Tuning model of direction harmonics 1–6 crossed with log onset distance, plus trial covariates, fitted by cross-fitting; cosine and 16-bin variants; a test with an added third harmonic |
| Distance profiles | Residual pair correlations by exact inter-electrode distance, within and between arrays; local excess, the correlation at 0.4 mm minus that at ≥ 2.4 mm |
| Models | Pair model with distance classes, electrode effects and tuning similarity; tuning and read-out subspaces; persistence of electrode and pair terms |
| Array-wide components | Removal of the array mean or the leading principal components; interior electrodes; per-array characteristics, including the spike-tail fraction |
| Synchronous events | Detection of synchronous threshold crossings from a Poisson-binomial tail criterion (K*), and their exclusion |
| Decoding | Ridge decoders; decoding signal-to-noise ratio (dSNR); random, compact, checkerboard and stride-2 layouts of 16–48 electrodes; trial shuffle within direction × onset-distance strata; power-law electrode-equivalents and fit-free log dSNR ratios; interleaved versus contiguous halves |
| Statistics | DerSimonian–Laird random effects with Hartung–Knapp intervals and prediction intervals; participant t summaries and sign tests; session, 30-s block and trial bootstraps |
| Macaque source tests | 10-ms spiking-band power and −3σ/−4.5σ counts; no software reference, common average and regression referencing; ZCA whitening; spike-triggered neighbour amplitudes; zero-lag coincidence index; simulation of instantaneous mixing at the measured strength; connector-bank and interior-electrode contrasts; residuals of grasp trials |

## Repository structure

```
├── preprocessing/
│   ├── braingate_sessions.py    session sets, trials, labels, covariates, folds
│   └── macaque_recordings.py    readers for the macaque broadband data and electrode metadata
├── feature_extraction/
│   ├── residuals.py             tuning and covariate models, cross-fitted residuals
│   ├── spiking_features.py      spiking band, referencing, ZCA whitening, 10-ms features, spike-triggered averages
│   └── spike_tail.py            spike-tail indices from threshold-crossing rates
├── modeling/
│   ├── pair_model.py            pair model of residual correlations, persistence
│   ├── subspaces.py             tuning and read-out subspaces
│   └── mixing.py                simulation of channel mixing and its removal by whitening
├── decoding/
│   ├── ridge.py                 ridge decoder, dSNR, interleaved and contiguous halves
│   └── layouts.py               electrode layouts, stratified shuffle, electrode-equivalents
├── statistical_analysis/
│   ├── distance_profile.py      pair correlations by distance, local excess
│   ├── meta_analysis.py         random effects, participant summaries
│   ├── bootstrap.py             session, block and trial bootstraps
│   ├── array_wide.py            array-wide components, interior electrodes, array characteristics
│   ├── synchronous_events.py    synchronous threshold-crossing events
│   └── source_tests.py          macaque tests of signal sources
├── utils/
│   └── release_utils.py         helpers from the BrainGate data release (MIT licence)
├── figures/
│   ├── style.py                 shared colours, fonts and axis helpers
│   └── figure_N/panel_x/        plotted data (CSV) and plot.py for each data-driven panel
├── requirements.txt
├── LICENSE
└── README.md
```

Each module begins with a short description of its procedure and parameters. The defaults are the values used in the study.

## Figures

`figures/` holds one folder per data-driven panel. Each folder contains the values plotted in the paper, as CSV files, and a `plot.py` that draws that panel alone. The panels are:

| Figure | Panels | Content |
|---|---|---|
| 1 | b | Residual correlation against inter-electrode distance |
| 2 | a–c | Local excess per participant; tuning and read-out subspaces; pair models with electrode effects |
| 3 | a–c | Example correlation maps; array-wide component shares; local excess after component removal |
| 4 | b–d | Electrode-equivalents of the layouts; noise component; fit-free noise component |
| 5 | a–c | Macaque grasp-trial local excess; coincidence index; spike-triggered neighbour amplitude |
| 6 | a–c | Whitening of real recordings; mixing simulation; connector banks and interior electrodes |

Figs 1a and 4a are schematics and have no plotting code. Participants are identified by their dataset codes. Macaque sessions are labelled N, L and Indy 1–3.

## Data

All recordings are public and are not redistributed here.

| Data | Source |
|---|---|
| BrainGate intracortical recordings (participants T2, T3, T5–T11) | Hahn et al., Dryad, [doi:10.5061/dryad.x0k6djj1h](https://doi.org/10.5061/dryad.x0k6djj1h) |
| Monkeys N and L, reach-to-grasp recordings | Brochier et al., *Sci. Data* 5:180055 (2018), [doi:10.1038/sdata.2018.55](https://doi.org/10.1038/sdata.2018.55) |
| Monkey Indy, broadband reaching recordings | O'Doherty et al., Zenodo, [doi:10.5281/zenodo.583331](https://doi.org/10.5281/zenodo.583331) |

## Requirements

- Python 3.10.
- Analyses: numpy 2.2.6, pandas 2.3.3, scipy 1.15.3.
- Broadband files of monkey Indy: h5py.
- Figure scripts: numpy, pandas and matplotlib 3.10.8 only.

All versions are listed in `requirements.txt`.

## License

Released under the [MIT License](LICENSE). `utils/release_utils.py` contains code from the BrainGate data release, which keeps its own MIT notice. The datasets are subject to the terms of their own repositories.

## Author

Amirmasoud Ahmadi<br>
Max Planck Institute for Biological Intelligence<br>
Amirmasoud.Ahmadi@bi.mpg.de
