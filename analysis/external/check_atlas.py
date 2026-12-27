"""Optional atlas and wedge cross-check with the original local atlas files."""

from pathlib import Path
import subprocess, sys, nibabel as nib, numpy as np, pandas as pd

reg = Path(sys.argv[1]) / "inputs"
base = Path(sys.argv[2]) / "visual/cneuromod_retinotopy_external/regional"
out = Path(sys.argv[3])
out.mkdir(exist_ok=True, parents=True)
a = pd.read_csv(reg / "cneuro_atlas_qc_1000.tsv", sep="\t")
vis = a.loc[a.name.str.contains("_Vis_")]
assert np.array_equal(vis["index"].to_numpy() - 1, np.r_[0:81, 500:581])
assert not (out / "test.bin").exists()
rows = []
for sid in ("01", "02", "03", "05"):
    dseg = next(reg.glob("sub-" + sid + "*.nii.gz"))
    assert np.array_equal(
        np.unique(np.asarray(nib.load(dseg).dataobj)), np.arange(1001)
    )
    h = next(reg.glob("sub-" + sid + "*.h5"))
    for s in sorted(base.glob(sid + "_*.npz")):
        key = s.stem.split("_")[1]
        path = "ses-" + key + "/ses-" + key + "_task-wedges_timeseries"
        subprocess.run(
            ["h5dump", "-d", path, "-b", "LE", "-o", str(out / "test.bin"), str(h)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        x = np.fromfile(str(out / "test.bin"), dtype="<f4").reshape(202, 1000)[
            :, np.r_[0:81, 500:581]
        ]
        orig = np.load(s)
        assert np.array_equal(orig["x"], x)
        assert np.array_equal(orig["labels"], vis.name.to_numpy())
        rows.append([sid, key, x.shape[1], np.max(abs(orig["x"] - x))])
pd.DataFrame(
    rows,
    columns=["person", "wedge_session", "n_visual_columns", "max_absolute_difference"],
).to_csv(out / "column_audit.csv", index=False)
(out / "test.bin").unlink()
print(len(rows), "matched")
