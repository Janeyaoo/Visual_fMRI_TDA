# Periodic drive and haemodynamic filtering

This supplement gives a feedforward example in which a radial sweep with a discontinuous reset yields a persistent response loop. No human measurements enter the simulation. The model is illustrative and does not estimate a participant's haemodynamic response function (HRF). The human findings were known when the example was designed. See [the design](DESIGN.md) and [results](RESULTS.md).

## Reproduction

Use Python 3.11 with the packages in ../requirements.txt. The distributed outputs were produced under Python 3.11.15. From this folder, use a fresh directory for the new output. Leave assertions enabled.

    python simulate.py --out rerun
    python verify.py rerun --export-bounds rerun/bounds.csv
    python verify.py rerun

The archived run can also be checked directly.

    python verify.py data

No downloads, MRI files or trained models are required. The default run includes every noise draw. For a quick check of the reference values alone, run the simulation with the optional --noiseless-only flag. The verifier expects a full run.

## Model

At each 2 s step, position j drives 16 channels with unit-peak responses exp(−d(i,j)²/(2σ²)). Channel centres i and input positions j take the integer values 0 through 15. The interval uses d = |i−j| and the circle uses d = min(|i−j|, 16−|i−j|). One run visits positions in ascending order, the other in descending order. Each repeats every 32 s. The channel bank spans exactly the sampled positions. End channels in the interval have no neighbours beyond the sampled range. All channels receive only the input.

Three observation rules use the same piecewise constant drive. The direct observation preserves it. The delay shifts it by exactly three steps. The HRF observation convolves it in periodic steady state with a stylized response h(t) proportional to g₆(t) − g₁₆(t)/6, where gₖ(t) = exp(−t) t^(k−1)/(k−1)! for time in seconds. The response is zero outside [0,32] and has unit integral on that interval. At each step midpoint the coefficient of the input k steps back is the integral of h from max(0,2k−1) to min(32,2k+1), for k from 0 through 16. The simulation evaluates these weights by gamma cumulative probabilities. Periodic indexing includes responses to the preceding sweep.

After observation, independent Gaussian noise is added per frame, direction and channel. For each of 64 draws, the same standard normal array is scaled and used across settings, so conditions are paired. Each setting uses the same trace for all timing offsets. The generator is NumPy default_rng with seed 20261219. Standard deviations 0.10 and 0.25 refer to the peak of the original drive. Each noiseless setting has one deterministic calculation. Noise draws characterize a model and do not represent subjects.

## Timing and measurements

The windows contain 80 observations from the ongoing periodic response. The assumed lag aligns step j with the sample at time 2j + 1 + lag seconds from the start of the first cycle. A true 6 s delay and an assumed lag of 6 s exactly align the input and output. The correct lag for direct observation is zero. Applying a positive lag to direct observation deliberately misaligns the series. For the noise-free model, changing lag in whole steps rotates the centroid sequence, so L is invariant. The endpoint pair and physical matches depend on the labels assigned to that sequence.

Within each direction subtract the channel mean from each frame, average the five repeats at each step, and divide centroid distances by the median distance between distinct frames among the 80. The scale includes all pairs with distinct frame indices even when the response vectors coincide. L is the longest finite Vietoris–Rips H₁ lifetime over the field with two elements. E is the last-to-first distance minus the median of the other 15 successive distances, divided by the median over the 120 centroid pairs. Average the two directional scores. No lag, width or response type was selected by the results.

For reversal, calculate the mean Euclidean distance from each ascending centroid j to descending centroid j (time) or 15−j (position) and divide by the mean of the two run scales. Positive time minus position favours position. This check uses the original channels and remains defined even when L is zero. The manuscript's human reversal analysis instead measures arc distances after projection. The two diagnostics have different units.

## Data dictionary

* data/kernel.csv gives the integrated haemodynamic weights.
* data/centroids.csv.gz contains all noiseless centred templates in raw channel units. Use x0 through x15, sorted by step within each direction. Divide distances by scale. The position field is the nominal input index after assumed lag correction.
* data/draws.csv.gz contains 7,740 paired-direction measurements, covering 60 deterministic settings and 120 settings with 64 noise draws each. The noise field distinguishes the deterministic calculation from replicate zero. data/noiseless.csv is the deterministic subset. The scale, L, E, adj_max and other_min columns average the two directional values. The delta column gives time minus position.
* data/sensitivity.csv contains medians across draws, positive counts and selected 5th and 95th percentiles. The quantiles refer to draws. They do not estimate population confidence intervals.
* data/bounds.csv contains each noiseless direction separately. A is the largest distance over cyclic neighbours, including the reset. B2 and B6 are the smallest distances at cyclic step separations of at least 2 and at least 6. The simple bound lower2 = max(0,B2−A) only checks the range where the bare cycle has no chords. The auxiliary bound lower6 = max(0,B6−A) allows short chords. In draws.csv.gz and noiseless.csv, adj_max = A, other_min = B2 and gap = B2−A before clipping, averaged over directions. In sensitivity.csv, gap is the median of those differences. Use bounds.csv for the auxiliary bound.

The verifier uses numerical quadrature for the kernel, reconstructs both directional trajectories and reduces the filtered boundary matrix through triangles directly over the field with two elements. It independently checks all 120 noiseless directional lifetimes against the Ripser outputs, both lower bounds, scales, endpoint scores and reversal distances. For noisy measurements it checks completeness and recomputes the aggregate summaries. Ripser uses single precision for the filtration values. The direct reduction uses double precision, with an absolute comparison tolerance of 0.0000003.
