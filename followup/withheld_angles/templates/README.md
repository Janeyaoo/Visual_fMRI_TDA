# Hidden-angle refit of the 16 StudyForrest phase templates

## Question and scope

The input for each rotation is a frozen 16-by-162 matrix of regional response templates. The five discovery participants, cycle alignment, phase-specific repetition averaging and cross-participant averaging have already been used in creating these matrices. The experiment asks whether a fresh fit requires a numerical stimulus angle or row order once these templates exist. It does not test raw single-frame discovery and does not test new participants.

## Independent fit and scoring

1. `prepare.py` reads only the `templates` field of the two source archives (neither the saved coordinates nor sign/intercept), scrambles each matrix using the fixed generator seeded 20261204, and writes anonymous numeric files `A.npy` and `B.npy`. The separate `evaluation/key.csv` can only be useful at evaluation.
2. `fit_blind.py` receives only the numeric matrices. For ten additional permutations per matrix (seeds 0–9, all reported) it recomputes Euclidean distances, Vietoris–Rips persistent cohomology over F47, the longest finite one-dimensional interval, and the original least-squares cocycle coordinate on the graph at the interval midpoint. It saves the raw coordinate before any angle alignment. There are no phase labels, stimulus direction metadata or temporal adjacency edges in this stage.
3. `evaluate.py` restores identities and scores the coordinate up to one global reflection and rotation per matrix and permutation. Alignment maximizes the mean resultant magnitude with the physical angle; the argument of that resultant supplies the intercept. The raw angle fit and the persistence diagram use no labels. The physical order is used to count positive steps, tied adjacent steps (1e−6° tolerance) and reversals around the entire circle. Post-hoc aligned errors describe these same group templates, not cross-validated position decoding. Permuting rows is an invariance diagnostic, not a permutation test of a chance null.
4. `verify.py` independently reruns fitting with only the anonymized matrices and fitting code present in a temporary working directory, then checks all permutations after unlocking labels.

## Results

| Training template set | Longest H1 interval lifetime | Post-hoc aligned average angular error | Positive / tied / reversed adjacent steps | Winding |
|---|---:|---:|---:|---:|
| Clockwise | 0.95728 | 15.78° | 16 / 0 / 0 | 1 |
| Counterclockwise | 0.88185 | 10.07° | 15 / 1 / 0 | 1 |

Each matrix has just one nonzero H1 interval in this analysis. The distance scale here belongs to the five-person normalized decoding templates. It differs from the scaled group distance matrix used in the ten-person geometry and cycle-shift test. In the counterclockwise template set, stimulus anchors at 213.75° and 236.25° coincide to numerical precision on this coordinate. The fitted coordinate cannot distinguish their order. Across all ten row permutations, life spans are unchanged and pairwise circular distances agree to within 1.3e−12°. The same templates are reused across permutations.

## Reproduction

From this directory use Python, NumPy, SciPy and ripser. The archived blinded matrices and evaluation key are sufficient.

```sh
python fit_blind.py
python evaluate.py
python verify.py
```

To regenerate the blinded inputs and key, run `python prepare.py ../../../visual/replication15/results/unified/source_models` before running the commands above. File hashes are recorded in `evaluation/source.json`.
