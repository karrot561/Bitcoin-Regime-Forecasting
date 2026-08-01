# Data and Output Availability

## Original data

The complete raw Binance, FRED, and ALFRED caches are not redistributed in this repository. The source records remain subject to their providers' access conditions and terms of use.

The repository includes:

- acquisition and parsing code;
- source series and endpoint identifiers;
- release-aware alignment rules;
- raw-file hashes and market-data audit information;
- processed-data and feature manifests;
- exact frozen configurations.

These materials support reconstruction of the analytical dataset, subject to continued source availability. A private FRED API key is required for publication-grade macroeconomic retrieval and must never be committed or shared.

## Frozen outputs

`artifacts/bitcoin_regime_paper_artifacts_v1.1.0.zip` contains the predictions, filtered regime probabilities, model-selection records, fold diagnostics, paired forecast comparisons, multiplicity-adjusted tests, economic summaries, resolved configurations, run manifests, and audit materials used to verify the manuscript.

The software inside this repository and the code snapshot inside the archive are licensed under the MIT License. Original third-party data remain governed by the original providers' terms. Copyrightable documentation and researcher-generated tabular outputs may be reused under the Creative Commons Attribution 4.0 International license, with attribution to Jian Lee and a citation to the associated repository release.
