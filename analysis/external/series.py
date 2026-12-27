"""Fetch the four CC0 CNeuroMod Schaefer ROI time series from the CONP RIA store."""

import argparse
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

REPOSITORY = "https://github.com/courtois-neuromod/retinotopy.timeseries"
COMMIT = "59594f9b3a9a2a5bf02d129572509dde16b6bb13"
STORE = "https://sftp.conp.ca/users/cneuromod/ria-conp/e75/98ae4-d9f3-4a64-842a-f33b0d735a2d/annex/objects"
OBJECTS = [
    ("01", "KK/xf", 13582785, "1bdbefd62d2c07d288dd3994b395c889"),
    ("02", "zg/QF", 13581592, "b1833a6a578984840b5ba64f4e161306"),
    ("03", "5k/ZZ", 11295871, "41474452c599259180afbdadf2c8a890"),
    ("05", "vg/Fq", 12078738, "e2b9a9f64297fbd637a1453d8229e2a1"),
]
PREP = "https://raw.githubusercontent.com/courtois-neuromod/retinotopy.fmriprep/06ff96de2247b09fa1764311d7e409fe456ecb1e"
PREP_STORE = "https://sftp.conp.ca/users/cneuromod/ria-conp/483/98cbc-de88-4e06-ad53-09fec11fe65b/annex/objects"


def verify(path, size, md5):
    if path.stat().st_size != size:
        raise ValueError(f"Wrong size: {path}")
    digests = (hashlib.md5(), hashlib.sha256())
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(1 << 20), b""):
            for digest in digests:
                digest.update(block)
    if digests[0].hexdigest() != md5:
        raise ValueError(f"Mismatch with author annex key: {path}")
    return digests[1].hexdigest()


def fetch(root):
    folder = root / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject, directories, size, md5 in OBJECTS:
        filename = f"sub-{subject}_task-retinotopy_space-MNI152NLin2009cAsym_atlas-Schaefer18_desc-1000Parcels7Networks_timeseries.h5"
        path = folder / filename
        key = f"MD5E-s{size}--{md5}.h5"
        url = f"{STORE}/{directories}/{key}/{key}"
        if not path.exists():
            with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as tmp:
                partial = Path(tmp.name)
            try:
                subprocess.run(
                    [
                        "curl",
                        "-fLsS",
                        "--retry",
                        "3",
                        "--max-time",
                        "240",
                        url,
                        "--output",
                        str(partial),
                    ],
                    check=True,
                )
                verify(partial, size, md5)
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        sha = verify(path, size, md5)
        print(subject, size, sha, flush=True)
        source = f"{REPOSITORY}/blob/{COMMIT}/timeseries/schaefer1000/sub-{subject}/{filename}"
        rows.append(
            dict(
                subject=subject,
                relative_path=str(path.relative_to(root)),
                bytes=size,
                md5=md5,
                sha256=sha,
                source=source,
                url=url,
            )
        )
    with (root / "inputs.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_metadata(url):
    return subprocess.check_output(
        ["curl", "-fLsS", "--retry", "3", "--max-time", "120", url]
    )


def check_clock(run):
    subject, session = run
    stem = f"{PREP}/sub-{subject}/ses-{session}/func/sub-{subject}_ses-{session}_task-rings"
    sidecar = json.loads(
        read_metadata(
            stem + "_space-MNI152NLin2009cAsym_desc-preproc_part-mag_bold.json"
        )
    )
    pointer = (
        read_metadata(stem + "_desc-confounds_part-mag_timeseries.tsv").decode().strip()
    )
    key = pointer.split("/")[-1]
    data_url = PREP_STORE + "/" + pointer.split("/objects/")[1]
    table = read_metadata(data_url)
    size, ref = key.removeprefix("MD5E-s").removesuffix(".tsv").split("--")
    if len(table) != int(size) or hashlib.md5(table).hexdigest() != ref:
        raise ValueError(stem)
    records = list(csv.DictReader(io.StringIO(table.decode()), delimiter="\t"))
    cols = [c for c in records[0] if c.startswith("non_steady_state_outlier")]
    removed = [i for i, r in enumerate(records) if any(float(r[c]) != 0 for c in cols)]
    return dict(
        subject=subject,
        session=session,
        repetition_time=sidecar["RepetitionTime"],
        start_time=sidecar["StartTime"],
        slice_timing_corrected=sidecar["SliceTimingCorrected"],
        original_volumes=len(records),
        dropped_raw_indices="|".join(map(str, removed)),
        retained_volumes=len(records) - len(removed),
        md5=ref,
        confounds_url=data_url,
    )


def audit_clock(root):
    runs = [
        (subject, f"{j:03d}")
        for subject, *_ in OBJECTS
        for j in range(1, 7)
        if (subject, j) not in [("03", 1), ("05", 2)]
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check_clock, runs))
    with (root / "source_clock_metadata.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Verified author timing metadata for", len(rows), "ring scans")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external_dataset_directory", type=Path)
    parser.add_argument("--audit-clock", action="store_true")
    args = parser.parse_args()
    args.external_dataset_directory.mkdir(exist_ok=True, parents=True)
    if args.audit_clock:
        audit_clock(args.external_dataset_directory)
    else:
        fetch(args.external_dataset_directory)
