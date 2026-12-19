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

## Available seismic attributes

The v2.7 interface provides **18 calculated attributes in the time domain** and **16 in the depth domain**. The tables below cover the full catalogue, including attributes retained from the development versions. Release-specific additions are recorded in the [changelog](CHANGELOG.md).

Names match the attribute selector. All entries are available in both domains unless marked time only; frequency and wavenumber have domain-specific labels and units. `Seismic (raw)` is the input seismic volume and is excluded from these counts. Imported attributes and classification outputs are described separately below.

### Amplitude and local statistics

| Attribute in the interface | Calculation and output | Main parameter |
| --- | --- | --- |
| Instantaneous Amplitude | Envelope: magnitude of the analytic trace obtained with a Hilbert transform along the vertical axis. Same amplitude units as the input. | None |
| RMS Amplitude | Square root of the moving mean of squared amplitude along each trace. Same amplitude units as the input. | Vertical window: 4–64 samples, default 16 |
| Mean Absolute Amplitude (windowed) | Moving mean of absolute amplitude along each trace. Same amplitude units as the input. | Odd vertical window: 3–63 samples, default 15 |
| Sweetness | Envelope divided by the square root of instantaneous frequency. **Time only**; amplitude/√Hz. The active v2.7 routine requires finite envelope and frequency, with frequency ≥ 1 Hz; other samples become `NaN`. | Fixed frequency floor: 1 Hz |

### Phase and vertical variation

| Attribute in the interface | Calculation and output | Main parameter |
| --- | --- | --- |
| Instantaneous Phase (rad) | Phase of the analytic trace, in radians. | None |
| Cosine Instantaneous Phase | Cosine of the instantaneous phase; dimensionless, from −1 to 1. | None |
| Quadrature Trace | Imaginary component of the analytic trace, computed as envelope × sine of phase. Same amplitude units as the input. | None |
| Instantaneous Frequency (Hz) / Instantaneous Vertical Wavenumber (cycles/m) | Vertical difference of unwrapped phase divided by 2π and the vertical sample interval (seconds for frequency; metres for wavenumber). The selector shows frequency in **Hz for time data**, or vertical wavenumber in **cycles/m for depth data**. This is one domain-dependent calculation in the counts above. | Uses the confirmed vertical sample interval |
| Vertical Trace Derivative | First vertical derivative of amplitude using the physical sample interval. **Amplitude/ms** for time data in milliseconds; **amplitude/m** for depth data in metres. | Uses the confirmed vertical sample interval |

### Local similarity and orientation

| Attribute in the interface | Calculation and output | Main parameter |
| --- | --- | --- |
| Semblance | Local amplitude-sum similarity proxy, clipped to 0–1. See the implementation note below for its specific formula. | Vertical window: 4–64 samples, default 12; odd IL/XL windows: 1–11 traces, default 3 × 3 |
| Local Flatness | Absolute vertical gradient divided by the magnitude of the 3D gradient, with a small stabilizer. Dimensionless, from 0 to 1, measured in the sample grid. | Gaussian σ, default 1 |
| 3D Dip Azimuth (deg) | Experimental azimuth output of the structure-tensor routine, in degrees. **The v2.7 eigenvector-selection defect described below prevents quantitative use.** | Gaussian σ, default 1; odd tensor window: 3–11, default 5 |
| 3D Dip Magnitude (deg) | Inclination derived from the structure tensor relative to the vertical grid axis, in degrees. Uses sample-grid coordinates. | Gaussian σ, default 1; odd tensor window: 3–11, default 5 |
| Inline Slope (p) | Negative inline-gradient / vertical-gradient ratio, with the implementation's signed stabilizer. Vertical samples per inline step. | Gaussian σ, default 1 |
| Xline Slope (q) | Negative crossline-gradient / vertical-gradient ratio, with the implementation's signed stabilizer. Vertical samples per crossline step. | Gaussian σ, default 1 |

### Spatial derivatives and relative impedance descriptor

| Attribute in the interface | Calculation and output | Main parameter |
| --- | --- | --- |
| Laplacian (∇²) | Discrete 3D Laplacian of the amplitude volume after optional Gaussian smoothing. Derivatives use grid-index spacing. | Gaussian σ, default 1; σ = 0 skips smoothing |
| Curvedness (\|\|H\|\|_F) | Frobenius norm of the amplitude Hessian, including second and mixed Gaussian derivatives. Derivatives use grid-index spacing. | Gaussian σ, default 1 |
| log(AI) centralizada | Cumulative time integral of amplitude, multiplied by `k`, with the mean removed separately from each trace. **Time only**; a relative amplitude-derived descriptor. | `k`: 0.05–0.80, default 0.30 |

Vertical windows are specified in **samples**, including for depth data. Spatial windows are specified in inline/crossline grid steps. The tensor window covers all three array axes; a value of 5 means 5 × 5 × 5 grid samples. Gaussian σ is also expressed in grid samples. The interface exposes σ from 0 to 3, but use **σ > 0** for Gaussian gradient and Hessian calculations; see the implementation notes.

Source definitions: [v2.7 selector and parameter controls](seismic_facies_app_v2_7.py#L1711-L1769), [calculation dispatch](seismic_facies_app_v2_7.py#L1805-L1887), [core attribute routines](seismic_facies_app_v2_7.py#L387-L900) and [additional v2.7 routines](attributes_extra_v27.py).

### Domain and implementation notes

- **Time versus depth.** Confirm the vertical domain and sample interval before calculation. PSDM data sampled in metres produce vertical wavenumber in cycles/m. Sweetness and `log(AI) centralizada` are available only in time, accounting for the two fewer options in depth.
- **Grid coordinates.** Local Flatness, slopes, dip outputs, Laplacian and Curvedness use inline/crossline/sample indices without physical IL/XL/vertical spacing corrections. Their geometry therefore depends on sampling. Physical geological dip and geographic azimuth require calibrated coordinates and conventions.
- **Semblance formula.** The implemented proxy is `clip((Σ A)² / (Nsp × Σ A² + 1e-8), 0, 1)`, where both sums cover the whole vertical/spatial window and `Nsp` is the number of spatial traces. Vertical cancellation and clipping affect its response. This differs from conventional semblance formulations that sum the squared spatial stack over time; comparisons must use the actual implemented definition.
- **Known azimuth defect in v2.7.** The [tensor routine](seismic_facies_app_v2_7.py#L870-L877) selects a row of the eigenvector matrix, whereas [NumPy returns eigenvectors in columns](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html). The azimuth output needs correction and numerical validation before interpretation. Dip magnitude remains subject to the sample-grid limitation above.
- **Derivative edge cases.** The Gaussian derivative routines have no finite-difference fallback for σ = 0; select a positive σ for Local Flatness, slopes, dip and Curvedness. For slopes, a zero vertical gradient can still produce `NaN` or infinite values because of the signed denominator. Check the finite-value mask before using these volumes.
- **Interpretation and HRS comparisons.** Curvedness measures the Frobenius norm of the seismic-amplitude Hessian. It does not implement structural principal curvatures such as HRS Kmax/Kmin. The integrated `log(AI)` descriptor provides no calibrated absolute acoustic impedance. Numerical equivalence between these SeisFacies routines and proprietary HRS implementations has not been established.

### Input volumes, external attributes and classification products

The original `Seismic (raw)` volume is available for inspection and export; it is kept as `Seismic` and excluded from the calculated-attribute count and the classification feature selector.

The **Importar atributo externo (SEG-Y)** panel accepts externally calculated properties, such as absolute acoustic impedance inverted in HRS, Jason or another application. The [importer](external_attribute.py) checks volume dimensions, inline/crossline geometry, vertical coordinates and valid-bin coverage. Optional strict X/Y checking uses a configurable tolerance, default 5 m. There is no automatic resampling. These imports extend the feature set but are separate from the built-in calculations above.

Class labels, GMM maximum posterior probability, GMM normalized entropy and A→B transfer-QC scores are downstream classification products. They are separate from the seismic-attribute catalogue.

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
