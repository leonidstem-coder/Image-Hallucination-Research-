"""Stage 2: paired instance segmentation of the controlled synthetic edits."""
from pathlib import Path
import json
import shutil
import zipfile
import tempfile
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

TARGETS = {
    399764: ["person", "cow"],
    6771: ["person", "cell phone"],
    100624: ["person", "cell phone"],
    557916: ["person", "bed", "teddy bear"],
    383386: ["teddy bear"],
    28809: ["banana"],
    78404: ["person", "bench"],
    431140: ["toilet", "sink"],
    15079: ["sandwich", "knife"],
    365387: ["toilet", "sink", "bed"],
}
NUMERICAL = {383386: "teddy bear", 28809: "banana", 78404: "person"}
THRESHOLD = 0.5
MASK_THRESHOLD = 0.5
GROUPS = ["Anatomical", "Numerical", "Spatial"]
VERSIONS = ["Original", "Edited"]

def valid_source(p):
    return (p / "edit_log.csv").is_file() and all(
        (p / folder / f"{i:012d}.png").is_file()
        for i in TARGETS for folder in ("originals", "edited")
    )

def get_source():
    root = Path.cwd()
    for p in [root / "controlled_hallucinations", root]:
        if valid_source(p):
            return p
    archives = sorted(root.glob("controlled_hallucinations*.zip"))
    if not archives:
        from google.colab import files
        print("Upload your controlled_hallucinations ZIP (the file you just downloaded).")
        archives = [Path(n) for n in files.upload() if n.lower().endswith(".zip")]
    for archive in archives:
        tmp = Path(tempfile.mkdtemp(prefix="stage2_input_"))
        with zipfile.ZipFile(archive) as z:
            # Read only known safe relative paths from the project ZIP.
            for member in z.infolist():
                rel = Path(member.filename)
                if rel.is_absolute() or ".." in rel.parts or member.is_dir():
                    continue
                dest = tmp / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(member))
        for p in [tmp, tmp / "controlled_hallucinations"]:
            if valid_source(p):
                return p
    raise FileNotFoundError("The ZIP must contain originals/, edited/ and edit_log.csv.")

def summarize(im, instances, image_id, category, version, out):
    """instances: list of (class, score, boolean mask). Masks use source image size."""
    arr = np.asarray(im).copy()
    h,w = arr.shape[:2]
    records, details = [], []
    all_mask = np.zeros((h,w), bool)
    for j,(label,score,mask) in enumerate(instances):
        all_mask |= mask
        yy,xx = np.where(mask)
        details.append(dict(image_id=image_id, hallucination=category, image_type=version,
                            instance_id=j, object=label, confidence=score,
                            object_pixels=int(mask.sum()), total_pixels=h*w,
                            coverage_percent=100*mask.mean(),
                            center_x_percent=100*xx.mean()/w,
                            center_y_percent=100*yy.mean()/h))
    for cls in TARGETS[image_id] + ["ALL_DETECTED"]:
        selected = [m for label,_,m in instances if cls == "ALL_DETECTED" or label == cls]
        union = np.logical_or.reduce(selected) if selected else np.zeros((h,w),bool)
        records.append(dict(image_id=image_id, hallucination=category, image_type=version,
                            object=cls, detected_count=len(selected), object_pixels=int(union.sum()),
                            total_pixels=h*w, coverage_percent=100*union.mean()))
    # Save overall mask and a target-class-only overlay for visual auditing.
    overlay = arr.copy()
    colors = [(38,210,120),(255,180,44),(66,155,255)]
    for k,cls in enumerate(TARGETS[image_id]):
        for label,_,mask in instances:
            if label == cls:
                overlay[mask] = (overlay[mask]*.55 + np.array(colors[k%3])*.45).astype(np.uint8)
    name = f"{image_id:012d}_{version.lower()}.png"
    Image.fromarray(all_mask.astype("uint8")*255).save(out/"segmentation_masks"/name)
    return records,details,overlay

def charts(summary, instances, out):
    total = summary[summary.object=="ALL_DETECTED"]
    paired = total.pivot(index=["image_id","hallucination"], columns="image_type", values="coverage_percent").reset_index()
    paired["change_pp"] = paired.Edited-paired.Original
    paired.to_csv(out/"coverage_by_image.csv", index=False)
    category = paired.groupby("hallucination")[VERSIONS].mean().reindex(GROUPS)
    category["change_pp"] = category.Edited-category.Original
    category["n_pairs"] = paired.groupby("hallucination").size()
    category.to_csv(out/"coverage_by_category.csv")
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/"charts"/name,dpi=150,bbox_inches="tight")
        plt.show(); plt.close(fig)
    ax=category[VERSIONS].plot.bar(figsize=(7,4), color=["#426bb3","#ee8539"], rot=0)
    ax.set(title="Mean detected object coverage by category",ylabel="Union mask coverage (%)",ylim=(0,100),xlabel="")
    for c in ax.containers: ax.bar_label(c,fmt="%.1f",padding=2,fontsize=9)
    save(ax.figure,"01_category_coverage.png")
    ax=paired.plot.bar(x="image_id",y="change_pp",legend=False,figsize=(10,4),
        color=["#277f9d" if v>=0 else "#b53b32" for v in paired.change_pp])
    ax.axhline(0,color="black",lw=1); ax.set(title="Change in detected coverage per image",ylabel="Edited − original (percentage points)",xlabel="COCO image ID")
    save(ax.figure,"02_image_coverage_change.png")
    num=summary[[NUMERICAL.get(i)==c for i,c in zip(summary.image_id,summary.object)]]
    num_p=num.pivot(index="object",columns="image_type",values="detected_count")[VERSIONS]
    num_p.to_csv(out/"numerical_counts.csv")
    ax=num_p.plot.bar(figsize=(7,4),color=["#426bb3","#ee8539"],rot=0)
    for c in ax.containers: ax.bar_label(c,fmt="%d",padding=2)
    ax.set(title="Numerical edits: detected counts",ylabel="Model detections",xlabel="")
    save(ax.figure,"03_numerical_comparison.png")
    spatial_ids=[431140,15079,365387]
    labels=[(i,c) for i in spatial_ids for c in TARGETS[i]]
    fig,ax=plt.subplots(figsize=(9,5))
    for ver,color,marker,delta in [("Original","#426bb3","o",-.12),("Edited","#ee8539","x",.12)]:
        x=[]; y=[]
        for j,(i,c) in enumerate(labels):
            part=instances[(instances.image_id==i)&(instances.object==c)&(instances.image_type==ver)]
            x.extend(part.center_x_percent.tolist());y.extend([j+delta]*len(part))
        ax.scatter(x,y,label=ver,color=color,marker=marker,s=50)
    ax.axvline(50,linestyle="--",color="gray")
    ax.set(yticks=range(len(labels)),yticklabels=[f"{i} – {c}" for i,c in labels],xlim=(0,100),xlabel="Horizontal mask centroid (%)",title="Spatial analysis: detected object positions")
    ax.legend(); ax.grid(alpha=.2)
    save(fig,"04_spatial_positions.png")

def main():
    import torch
    import torchvision
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2,MaskRCNN_ResNet50_FPN_V2_Weights
    from IPython.display import display
    source=get_source()
    log=pd.read_csv(source/"edit_log.csv").set_index("image_id")
    assert set(log.index)==set(TARGETS) and log.index.is_unique
    out=Path("stage2_final_results")
    out.mkdir(exist_ok=True)
    for d in ["charts","segmentation_masks","segmentation_review"]:
        (out/d).mkdir(exist_ok=True)
    # Copy exact approved dataset and generation audit alongside the results.
    for d in ["originals","edited","masks","review"]:
        if (source/d).is_dir(): shutil.copytree(source/d,out/d,dirs_exist_ok=True)
    for name in ["edit_log.csv","edit_parameters.json","comparison.png","controlled_hallucinations.py"]:
        if (source/name).is_file(): shutil.copy2(source/name,out/name)
    shutil.copy2(Path(__file__),out/"stage2_final_segmentation.py")
    weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model=globals().get("seg_model")
    reused=model is not None
    if model is None:
        print("Loading the existing Mask R-CNN architecture and COCO weights (no installation).")
        device="cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>4*1024**3 else "cpu"
        model=maskrcnn_resnet50_fpn_v2(weights=weights).to(device)
    model.eval()
    device=next(model.parameters()).device
    preprocess=weights.transforms()
    categories=weights.meta["categories"]
    print("Segmentation device:",device,"| Existing model reused:",reused)
    all_rows=[]; all_details=[]
    for i in TARGETS:
        cat=log.loc[i,"category"]
        fig,axs=plt.subplots(2,2,figsize=(10,7))
        for k,(ver,folder) in enumerate(zip(VERSIONS,["originals","edited"])):
            im=Image.open(source/folder/f"{i:012d}.png").convert("RGB")
            with torch.inference_mode():
                prediction=model([preprocess(im).to(device)])[0]
            # Transfer only accepted predictions; avoid repeated forward passes.
            selected=prediction["scores"]>=THRESHOLD
            scores=prediction["scores"][selected].cpu().numpy()
            labels=prediction["labels"][selected].cpu().numpy()
            masks=prediction["masks"][selected,0].cpu().numpy()>=MASK_THRESHOLD
            del prediction
            accepted=[(categories[int(label)],float(score),m) for label,score,m in zip(labels,scores,masks) if m.any()]
            rows,details,overlay=summarize(im,accepted,i,cat,ver,out)
            all_rows.extend(rows);all_details.extend(details)
            axs[k,0].imshow(im);axs[k,0].set_title(f"{ver} – {i}")
            axs[k,1].imshow(overlay);axs[k,1].set_title(f"{ver}: target detections")
            for ax in axs[k]: ax.axis("off")
        fig.suptitle(f"{cat}: {log.loc[i,'intended_edit']}",fontsize=10)
        fig.tight_layout();fig.savefig(out/"segmentation_review"/f"{i}.png",dpi=120,bbox_inches="tight");plt.close(fig)
        print("Completed pair:",i)
    summary=pd.DataFrame(all_rows)
    instance_columns=["image_id","hallucination","image_type","instance_id","object","confidence","object_pixels","total_pixels","coverage_percent","center_x_percent","center_y_percent"]
    instances=pd.DataFrame(all_details,columns=instance_columns)
    summary.to_csv(out/"segmentation_summary.csv",index=False)
    instances.to_csv(out/"segmentation_instances.csv",index=False)
    display(summary.round(3))
    charts(summary,instances,out)
    metadata=dict(dataset="COCO 2017 (original source selection)",image_pairs=10,
        edit_method="Controlled synthetic polygon compositing; not a generative AI output",
        segmentation_model="Mask R-CNN ResNet50 FPN V2",weights="COCO_V1",
        torch_version=torch.__version__,torchvision_version=torchvision.__version__,
        confidence_threshold=THRESHOLD,mask_threshold=MASK_THRESHOLD,device=str(device),
        reused_notebook_model=reused,
        coverage_definition="Union of thresholded masks / full original-resolution image area",
        limitations=["Detector counts are not ground truth","Person masks cannot count eyes, mouths, limbs or ears",
                     "Faucet is not a COCO detection class","Missing detection is not proof an object is absent",
                     "Mask coverage is not hallucination severity","Some edits mix spatial and numerical errors",
                     "No generative AI outputs in this controlled dataset","Small exploratory sample"])
    (out/"analysis_metadata.json").write_text(json.dumps(metadata,indent=2))
    archive=shutil.make_archive("stage2_final_results","zip",out)
    with zipfile.ZipFile(archive) as z: assert z.testzip() is None
    print("FINAL ANALYSIS COMPLETE | 20 images | ZIP:",archive)
    try:
        from google.colab import files
        files.download(archive)
    except ImportError: pass

if __name__=="__main__":
    main()
