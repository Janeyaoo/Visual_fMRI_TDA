# Calibration of frozen three-neighbour predictions

This exploratory protocol was specified before scoring the two candidate methods. Prior results for the uncorrected and direction-calibrated decoders in these participants are known. The exercise reuses those participants and is not a new independent replication. The two candidates will both be reported with no further tuning on the test data.

## Inputs and split

Use the previous calibration archive's original discovery predictions, one leave-one-participant-out prediction per frame from five people (01, 03, 14, 15, 19), and original held-out predictions in ten other people (02, 04, 05, 06, 09, 10, 16, 17, 18, 20). Angles are in radians; a frame belongs to quadrant floor((degrees modulo 360)/90). Fit independently within each decoder (H1_coordinate or ROI_template) and target rotation (retmapclw or retmapccw). All discovery subjects have 80 frames per direction, so pooled estimation gives each participant equal weight. No fits use the target participants, target frame order, target frame times, or target stimulus angles. The direction of each test run is available as metadata.

## Models

All methods start with the identical per-frame prediction p from the original three-neighbour readout.

- raw: uncorrected prediction.
- mean: add delta = arg mean exp(i*(true-p)) over discovery frames. A vanishing resultant (<1e-12 in average magnitude) gives delta = 0.
- accuracy_grid: choose one constant shift per decoder/direction from −11.25° to +11.25° in 0.25° increments inclusive. Maximize discovery quadrant accuracy; ties use the closest candidate to delta, then smallest absolute shift, then the smallest signed shift. The maximum shift is half a stimulus spacing. No grid is selected or changed using the target data.
- phase_harmonic: hold delta fixed. Regress sin(true-p-delta) onto cos(p) and sin(p) after subtracting each regressor's discovery mean. Use ordinary least squares with no intercept (subtracting the response mean is equivalent with centered inputs). If the Euclidean length of the two fitted coefficients exceeds 0.5, multiply them by 0.5 divided by that length. The correction added to p is delta + beta_cos*(cos(p)-mean_cos) + beta_sin*(sin(p)-mean_sin), all in radians. Its derivative added to the identity cannot reverse circular order. No harmonics, penalties, or other settings are searched.

## Evaluation

Save rounded-for-display-free model coefficients and record SHA-256 of code, protocol and discovery input before target evaluation. For each method calculate the number of correct quadrants, percent correct and mean shortest-arc absolute error in degrees on the same 1,600 target frames. Report scores by person, by target direction and overall. All ten people contribute the same number of frames; frames are not independent replicates. Matched ROI-template controls receive identical fitting rules. Primary incremental comparisons are each new method versus the existing discovery-mean direction calibration. Parent analysis handles participant-level paired inference.
