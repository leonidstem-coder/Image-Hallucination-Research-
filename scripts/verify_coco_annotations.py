from pathlib import Path
import json, zipfile, urllib.request
import pandas as pd
path = Path("annotations/instances_val2017.json")
if not path.exists():
    print("Downloading official COCO annotations (large archive); this optional cell requires internet.")
    urllib.request.urlretrieve("https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip", "annotations_trainval2017.zip")
    with zipfile.ZipFile("annotations_trainval2017.zip") as z:
        z.extract("annotations/instances_val2017.json")
coco = json.loads(path.read_text())
selected = pd.read_csv("selected_images.csv")
ann = pd.DataFrame(coco["annotations"])
counts = ann[ann.iscrowd == 0].groupby("image_id").size()
selected["noncrowd_annotations"] = selected.id.map(counts)
assert selected.id.nunique() == len(selected) == 10
assert selected.noncrowd_annotations.ge(2).all(), selected
selected.to_csv("annotation_verification.csv", index=False)
print(selected.to_string(index=False))
