# Hidden-phase diagnostic on individual fMRI frames

The blinded fitting program can be rerun from the archived shuffled matrices. No key, angle array, temporal order or cycle grouping is read by the fit stage. Each cloud contains the 80 retained frames of **one scan**, coded by an opaque identifier. It fits each run independently. No alignment between people is learned. The 15 people previously contributed data to the paper, so this is a retrospective diagnostic.

All 30 clouds had at least one finite H₁ interval. The midpoint graph was disconnected in 13; these could not yield a whole-cloud circular coordinate under the original decoding rule. A disconnected graph does not imply absence of a loop. Of 30 planned scans, 17 yielded a coordinate (6/10 in discovery and 11/20 in the other ten people). Their median circular recovery score R was 0.748. Across the 30 planned scans, within-run phase association survived Holm correction in 15 (5/10 and 10/20 respectively). No participant-pooled p-value is implied. All 30 scans and all failures are retained in the CSV.

R is the larger of the circular mean resultant lengths of label minus learned phase and label plus learned phase. Values near 1 mean near agreement after a global rotation and possibly a reflection. The orientation and origin are unidentifiable from distances alone. R measures correspondence on the original run after fitting; it is not an accuracy in new people. The CSV's optional aligned MAE is also an in-sample descriptive statistic using the best common orientation and offset, not an independently predicted absolute angle. The original task window and BOLD lag were retained. Stimulus labels and the 16-frame cycle structure enter only during evaluation of the learned phases, including 999 within-cycle label shifts. Relabelling does not perturb the unordered response geometry and hence cannot serve as a null test of H₁ lifetimes.

Reproduction (Python 3 with NumPy, SciPy and ripser; the original environment used ripser 0.6.14):

    python frame_probe.py fit
    python frame_probe.py reveal
    python verify.py

To regenerate the blinded input, run `python frame_probe.py prepare --regional PATH_TO_REGIONAL` first. This requires the 30 original regional NPZs listed with SHA-256 in `scan_provenance.csv`, but not the images. The native-space visual parcels, nuisance regression over 90 volumes and crop to volumes 6–85 match the source preprocessing. Use only valid visual parcels. Each frame was centred and scaled, then shuffled. The original scan ordering is kept outside the fit in `unblind_key.csv`. The blind fit used no stimulus-position templates, cross-repetition frame averages, time indices or cycle identifiers. Each vector already represents regional averages within the original atlas parcels. The independent verifier repeats fitting in a directory that contains no label table.
