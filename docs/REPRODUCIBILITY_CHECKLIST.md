# Reproducibility Checklist

- [ ] Install the declared environment without substituting package versions.
- [ ] Run the environment checker, test suite, and synthetic smoke test.
- [ ] Confirm that `macro.strict_vintage` is enabled for the reported configuration.
- [ ] Keep the FRED API key outside files and version control.
- [ ] Use `config/research.yaml` and `config/holdout_confirmation.yaml` unchanged.
- [ ] Confirm the exact sample dates and quarterly fold boundaries.
- [ ] Confirm that training and validation labels are purged at fold boundaries.
- [ ] Confirm that all fold-local transformations are fitted only on admissible training rows.
- [ ] Confirm that generated training probabilities use prior-only regime fits.
- [ ] Preserve the raw-file, macro, data, and feature manifests.
- [ ] Preserve every fold directory and completion marker.
- [ ] Compare configuration, origin-set, and output hashes with the archived bundle.
- [ ] Do not treat optional or disabled code paths as completed empirical analyses.
- [ ] Keep statistical claims aligned with the prespecified paired comparisons and adjusted tests.
