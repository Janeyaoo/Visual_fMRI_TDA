# StudyForrest direction calibration follow-up

The calibration target is the pre-existing three-neighbour held-out angle prediction. Two alternatives and both comparators were fixed in PROTOCOL.md before scoring the new methods.

Run from this folder with Python 3. The fit and test scripts use only the standard library. The optional independent numerical verifier uses NumPy.

```sh
python3 calibrate.py fit inputs/discovery5_predictions.csv.gz
python3 calibrate.py score inputs/replication10_predictions.csv.gz
python3 verify.py
```

The inputs are identical copies from the previous calibration archive, validated against pinned SHA-256 hashes. `fit.json` contains fixed parameters in radians for both decoders and both test rotation directions, and hashes for the fit code, protocol and discovery input. `scoring_manifest.json` records the evaluation input and fit hashes. No additional participant or scan was collected.

`heldout_scores.csv` gives overall and direction-level results. `heldout_subject_scores.csv` gives participant scores overall and by direction. `frame_predictions.csv.gz` contains 1,600 unique test frames, each represented once per decoder and calibration rule (12,800 records). `discovery_fit_descriptive.csv` shows only how the fitted calibration rules performed on the data used to fit them. Although the original discovery angles were out-of-fold decoder predictions, these summary scores reuse the calibration targets and do not assess generalization of the calibrators.

The four identifiers are `raw` (original), `mean` (existing direction offset), `accuracy_grid` (candidate A, one discovery accuracy-oriented offset) and `phase_harmonic` (candidate B, one smooth correction per direction as a function of the originally predicted position). No change to the fitted loop, template neighbours or their weights is involved. A transfer analysis can apply the same saved coefficients with `transform(raw_angle_rad, fit_dict["parameters"][model][target_rotation], method_id)` from `calibrate.py`.
