# SeisFacies

**Version 2.7 · 17 December 2026**

SeisFacies is a Streamlit application for exploring 3D seismic data, calculating seismic attributes and mapping unsupervised classes. It is developed in the context of **DeepLab — Geophysics Laboratory, Institute of Geosciences, University of Campinas (UNICAMP), Brazil**.

This repository contains the v2.7 distribution prepared for Marcela Liberato's master's project, its operational documentation and synthetic examples. The application and Portuguese guides are preserved from that distribution.

## Quick start

Use a Python environment compatible with the dependencies listed in `requirements.txt`. In a Windows terminal opened in this directory:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run seismic_facies_app_v2_7.py
```

On macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run seismic_facies_app_v2_7.py
```

The Windows launcher `iniciar_v2_7.bat` is also available when the required Python environment is already active. Start with a small representative seismic subvolume and confirm its geometry and vertical coordinates before computing attributes.

## Documentation

- [One-page quick guide in Portuguese](Guia_Rapido_SeisFacies_v2_7.pdf)
- [Full installation and operating guide in Portuguese](README_V2_7.md)
- [Start here in Portuguese](LEIA_PRIMEIRO.md)
- [Release changes](CHANGELOG.md)
- [Verification scope and limitations](TEST_REPORT_V2_7.md)

## Capabilities

- Import and inspect 3D SEG-Y volumes and horizons.
- Calculate and cache seismic attributes, and import external attributes after geometry checks.
- Classify a local volume with K-Means, Gaussian mixtures (GMM), SOM or autoencoder plus K-Means.
- Save a fitted **K-Means or GMM** model from area A, including its scaler, ordered features and calculation parameters, then apply it to compatible data in area B without refitting.
- Export class volumes and check SEG-Y geometry. Exported classes use `0` for unclassified samples and `1..K` for valid classes.

SOM and autoencoder plus K-Means are available for local classification; model transfer is limited to K-Means and GMM in v2.7. Evaluate spatial transfer on samples outside any overlap between A and B. Mathematical clusters require geological interpretation before they can be described as facies.

## Added attributes in v2.7

| Attribute | Calculation |
| --- | --- |
| Cosine Instantaneous Phase | Cosine of the analytic-signal phase |
| Quadrature Trace | Imaginary component of the analytic trace, calculated as envelope times sine of phase |
| Vertical Trace Derivative | First derivative along the vertical axis, using its configured sample spacing |
| Mean Absolute Amplitude (windowed) | Moving mean of absolute amplitude over an odd-length vertical window |

These attributes use explicit mathematical definitions inspired by familiar Hampson-Russell workflows. Their filters, parameters and numerical results have **not** been demonstrated to reproduce proprietary HRS implementations.

For depth-domain PSDM data, instantaneous vertical wavenumber is expressed in cycles/m. Temporal sweetness and the time-integral attribute labelled `log(AI) centralizada` are disabled in that domain. The existing amplitude-Hessian `Curvedness` attribute is distinct from HRS structural principal-curvature measures such as Kmax/Kmin.

## Verification

The accompanying release report records **82 passing automated tests** and one expected convergence warning from a short MLP test. This is the verification recorded for the supplied v2.7 distribution; preparing this repository did not add a new numerical validation campaign.

Coverage combines synthetic numerical cases, SEG-Y export checks, model serialization and transfer tests, inherited simulated-interface tests, and v2.7 attribute and widget-state checks. Some inherited interface tests execute the retained v2.6 application; the archived v2.3 file also supports regression tests. Launch **v2.7** for current use.

A full visual test in a real Streamlit session, import of the actual SEAP/HRS volumes and numerical comparison against HRS still require local validation. The bundled `sample_data/` files and `examples/synthetic_walkthrough.py` are synthetic demonstrations, not geological results from SEAP.

To run the supplied automated suite in a configured environment:

```bash
python -m pip install -r requirements-tests.txt
python -m pytest
```

`SHA256SUMS.txt` records the files in this repository snapshot, excluding the checksum file itself.
