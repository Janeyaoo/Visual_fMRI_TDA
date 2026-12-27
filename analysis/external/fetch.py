"""Get public CNeuroMod display files from pinned records. Run before analysis."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256, md5
import json, subprocess, re, sys

BIDS = "960dc54c889811acbbaa23191bf2a33692434bf2"
STIM = "eaa320e38556ec2dc7358227b1d7bd56bd1822ba"
BASE = "https://raw.githubusercontent.com/courtois-neuromod/"
CONP = "https://sftp.conp.ca/users/cneuromod/ria-conp/"
root = Path(sys.argv[1] if len(sys.argv) > 1 else "raw")
root.mkdir(exist_ok=True, parents=True)


def curl(url):
    return subprocess.check_output(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "45", url]
    )


def get(spec):
    url, store = spec
    src = url
    name = url.split("/")[-1]
    out = root / name
    record = root / (name + ".source.json")
    if record.exists() and out.exists():
        meta = json.loads(record.read_text())
        assert (
            meta["source"] == src
            and meta["sha256"] == sha256(out.read_bytes()).hexdigest()
        )
        return meta
    if store:
        link = curl(url).decode().strip().split("/annex/objects/")[1]
        key = link.split("/")[-1]
        assert link.split("/")[-2] == key
        alg, n, digest = re.fullmatch(
            r"(SHA256|MD5)E-s(\d+)--([0-9a-f]+)\.[a-z]+", key
        ).groups()
        url = CONP + store + "/annex/objects/" + link
    data = curl(url)
    if store:
        assert (
            len(data) == int(n)
            and (md5 if alg == "MD5" else sha256)(data).hexdigest() == digest
        )
    else:
        assert json.loads(data)["RepetitionTime"] == 1.49
    out.write_bytes(data)
    meta = dict(
        name=name, source=src, url=url, bytes=len(data), sha256=sha256(data).hexdigest()
    )
    record.write_text(json.dumps(meta))
    print(name, len(data), flush=True)
    return meta


specs = [
    (
        BASE + f"retino.stimuli/{STIM}/apertures_ring.npz",
        "521/40b46-63c8-45a7-a03f-2f2cab0db23f",
    )
]
for s in ("01", "02", "03", "05"):
    for i in range(1, 7):
        if (s, i) in [("03", 1), ("05", 2)]:
            continue
        pre = (
            BASE
            + f"retinotopy/{BIDS}/sub-{s}/ses-{i:03d}/func/sub-{s}_ses-{i:03d}_task-rings"
        )
        specs += [
            (pre + "_events.tsv", "df9/6e39c-55e0-4862-a5c4-66145afcff6a"),
            (pre + "_part-mag_bold.json", None),
        ]
with ThreadPoolExecutor(6) as pool:
    records = list(pool.map(get, specs))
(root / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
