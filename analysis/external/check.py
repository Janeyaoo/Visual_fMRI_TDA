"""Check the lag-specific denominators and aggregate data in a fresh results folder."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

d = Path(sys.argv[1])


def read(name):
    return pd.read_csv(d / (name + ".csv"), dtype={"person": str, "session": str})


runs = read("runs")
assert len(runs) == 22 and runs.groupby("person").size().tolist() == [6, 6, 5, 5]
assert (runs.volumes == 202).all() and (runs.flips == 3360).all()
align = read("alignment")
fits = read("fits")
assert len(fits) == 132 and fits.h1_status.eq("ok").all()
assert not align.duplicated(["person", "session", "lag", "volume_zero_based"]).any()
assert align.groupby("lag").size().tolist() == [3317, 3343, 3344]
assert fits.groupby("lag").n.sum().tolist() == [3317, 3343, 3344]
for row in fits.itertuples():
    expected = set(runs[runs.person == row.person].session) - {row.session}
    assert set(row.training_sessions.split("|")) == expected
    idx = align[
        (align.person == row.person)
        & (align.session == row.session)
        & (align.lag == row.lag)
        & (align.test_direction == row.test_direction)
    ]
    assert len(idx) == row.n
    tb = idx.flip_within_sweep_zero_based.to_numpy() // 30
    assert np.array_equal(
        idx.radius_bin_zero_based, tb if row.test_direction == "expansion" else 13 - tb
    )
score = read("scores")
assert len(score) == 528
for group in read("summary").itertuples():
    sub = score[(score.lag == group.lag) & (score.method == group.method)]
    check = []
    for person, p in sub.groupby("person"):
        assert len(p) == 2 * sum(runs.person == person)
        matched = p[["radius", "time"]].mean().to_numpy()
        check.append(matched)
    assert len(check) == 4
    np.testing.assert_allclose(np.mean(check, 0), [group.radius, group.time], atol=1e-9)
    assert sum(b > a for a, b in check) == group.positive
print(
    "22 runs, 132 opposite-direction fits, 528 direction scores and 12 participant-weighted summaries verified."
)
