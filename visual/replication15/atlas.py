"""Get the versioned CBIG atlas and FSL-space 1 mm reference mask."""
import argparse
import hashlib
import json
from pathlib import Path
import requests
import nibabel as nib
import numpy as np


def main(dest):
    base = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/"
            "v0.14.3-Update_Yeo2011_Schaefer2018_labelname/stable_projects/brain_parcellation/"
            "Schaefer2018_LocalGlobal/Parcellations/MNI/")
    prefix = "Schaefer2018_1000Parcels_7Networks_order"
    urls = {fname:base+fname for fname in [prefix+"_FSLMNI152_1mm.nii.gz", prefix+".txt"]}
    mask = "tpl-MNI152NLin6Asym_res-01_desc-brain_mask.nii.gz"
    urls[mask] = ("https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/"+mask+
                  "?versionId=NrTjeufazpyuZm_OD1NIUQeWkaVWM4hr")
    dest.mkdir(parents=True,exist_ok=True)
    manifest = []
    for name, url in urls.items():
        path = dest/name
        if not path.is_file():
            ans = requests.get(url,timeout=45)
            ans.raise_for_status()
            part=dest/(name+".part")
            part.write_bytes(ans.content)
            part.replace(path)
        payload=path.read_bytes()
        manifest.append(dict(file=name,source=url,sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload)))
    for row in manifest:
        if row["file"].endswith(".gz"):
            im=nib.load(dest/row["file"])
            row.update(shape=im.shape,affine=im.affine.tolist())
    names=(dest/(prefix+".txt")).read_text().splitlines()
    assert len(names)==1000 and sum("_Vis_" in label for label in names)==162
    (dest/"atlas_provenance.json").write_text(json.dumps(manifest,indent=2))
    print([(row["file"],row.get("shape"),row.get("affine")) for row in manifest])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dest",type=Path);main(p.parse_args().dest)
