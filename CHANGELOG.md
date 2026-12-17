# Changelog

## 2.7 — 2026-12-17

### Fixed

- The external-attribute file picker now applies pending path changes before creating the Streamlit text-input widget. This addresses the `EXT_ATTR_PATH_INPUT` session-state exception encountered when selecting or clearing a file.
- Depth-domain labels and available calculations distinguish vertical wavenumber in cycles/m from temporal frequency in Hz. Temporal sweetness and the time-integral `log(AI) centralizada` calculation are disabled for PSDM depth data.

### Added

- Cosine Instantaneous Phase.
- Quadrature Trace.
- Vertical Trace Derivative with configured vertical spacing.
- Mean Absolute Amplitude with a configurable odd-length vertical window.
- Updated Portuguese operational guide and verification report.

### Retained

- K-Means and GMM model save/load and application from area A to compatible area B without refitting, introduced in v2.6.
- Local K-Means, GMM, SOM and autoencoder plus K-Means classification.
- Attribute caching, external-attribute geometry checks, horizon import and class export with SEG-Y checks.
- Historical application files required by the supplied regression suite.

### Validation scope

The distribution records 82 passing automated tests on synthetic and simulated cases. Actual SEAP input, a full Streamlit GUI session and numerical equivalence to HRS remain outside that recorded validation. The new attributes do not imply equivalence to proprietary HRS implementations.

### Repository packaging

Added this changelog and an English landing-page README; expanded `.gitignore` for local environments, credentials, seismic data, models and generated outputs. Application code, tests, synthetic examples and the Portuguese guides are unchanged from the released v2.7 package. No new license terms are introduced.
