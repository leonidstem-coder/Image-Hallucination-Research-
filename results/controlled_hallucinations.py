# Stage 2: controlled synthetic hallucinations; no generative model.
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import numpy as np
import csv, json, shutil, hashlib
import matplotlib.pyplot as plt

IDS = [399764,6771,100624,557916,383386,28809,78404,431140,15079,365387]
# Coordinates are normalized internally to the original reference dimensions.
# A polygon isolates a real detail, then its copy is transformed and composited.
SPECS = {
399764: ("Anatomical", "Add a third ear to the cow", (427,640),
 [(23,181),(32,171),(48,172),(67,181),(85,196),(97,211),(95,225),(81,230),(62,220),(40,211),(25,207)], (150,174), .88, -25, True),
6771: ("Anatomical", "Add a second mouth below the woman's mouth", (640,427),
 [(294,230),(304,224),(319,224),(331,222),(343,228),(340,239),(329,245),(312,246),(300,241)], (298,248), .78, 0, False),
100624: ("Anatomical", "Add an extra eye below the visible eye", (640,427),
 [(245,119),(254,116),(267,120),(270,126),(264,132),(253,133),(244,129)], (244,137), .90, 0, False),
557916: ("Anatomical", "Add an extra socked foot at the child's ankle", (640,426),
 [(151,380),(165,375),(183,381),(203,381),(225,375),(242,365),(253,378),(245,397),(230,418),(201,424),(176,422),(156,416),(149,400)], (174,345), .86, -12, False),
383386: ("Numerical", "Add a fourth teddy bear (small bear in foreground)", (640,480),
 [(440,140),(457,128),(488,127),(513,139),(535,157),(553,156),(565,172),(563,201),(550,215),(532,215),(524,238),(513,252),(540,266),(565,288),(580,304),(580,324),(569,340),(550,350),(532,349),(511,331),(509,369),(523,416),(529,435),(514,449),(487,453),(469,450),(452,425),(441,382),(403,385),(368,376),(356,362),(364,329),(378,291),(391,255),(372,238),(370,212),(379,198),(398,191),(421,198),(431,182),(430,158)], (360,356), .34, 7, False),
28809: ("Numerical", "Add one banana to the left of the existing bunch", (498,500),
 [(229,290),(237,277),(253,273),(274,285),(302,305),(339,327),(385,343),(433,350),(470,348),(497,349),(497,425),(480,446),(445,449),(407,438),(362,425),(319,406),(280,382),(251,351),(232,322)], (57,249), .63, -20, False),
78404: ("Numerical", "Add a fourth seated woman behind the left end of the bench", (500,350),
 [(163,23),(175,17),(188,18),(199,25),(201,39),(197,50),(197,62),(188,69),(177,72),(177,82),(190,90),(194,108),(185,124),(170,139),(129,139),(128,119),(132,98),(141,80),(153,68),(158,52),(158,35)], (80,32), .89, 0, False),
431140: ("Spatial", "Place a faucet inside the sink basin (impossible placement; also duplicates the faucet)", (640,480),
 [(519,237),(535,233),(549,239),(556,251),(551,265),(554,276),(567,287),(575,301),(565,315),(548,320),(533,318),(520,310),(505,302),(491,293),(486,281),(494,270),(511,266),(515,250)], (402,335), .82, -10, False),
15079: ("Spatial", "Place a knife across the sandwich rather than beside it (additional misplaced knife)", (640,424),
 [(486,122),(497,121),(511,134),(529,157),(542,182),(551,207),(565,235),(580,268),(595,303),(612,337),(622,355),(618,369),(604,375),(589,374),(579,363),(565,333),(551,303),(538,274),(525,245),(515,216),(508,193),(502,173),(492,157)], (174,102), .78, 70, False),
365387: ("Spatial", "Move the wall sink onto the bed", (640,425),
 [(283,115),(365,114),(373,120),(371,153),(371,166),(362,181),(347,190),(340,194),(339,206),(329,213),(315,212),(310,201),(310,196),(292,188),(280,177),(272,162),(275,143)], (433,263), 1.0, 0, False)
}

def locate_originals():
    roots = [Path('/content/original_images_v2'),Path('original_images_v2'),Path('stage2_review_package/original_images_v2'),Path('recovered_project/original_images_v2')]
    for root in roots:
        if root.is_dir():
            matches = {int(p.stem):p for p in root.iterdir() if p.is_file() and p.stem.isdigit() and p.suffix.lower() in ('.png','.jpg','.jpeg','.webp')}
            if all(i in matches for i in IDS): return matches
    raise FileNotFoundError('Restore your original_images_v2 folder from recovered_project.zip first. No image selection is required.')

def paste_detail(im, pts, position, scale, angle, flip, reference):
    w,h=im.size; rw,rh=reference
    pts=[(round(x*w/rw),round(y*h/rh)) for x,y in pts]
    position=(round(position[0]*w/rw),round(position[1]*h/rh))
    mask=Image.new('L',im.size); ImageDraw.Draw(mask).polygon(pts,fill=255)
    mask=mask.filter(ImageFilter.GaussianBlur(max(.7,w/640)))
    # Feather only the object edge, not a surrounding rectangle.
    box=mask.getbbox(); layer=im.convert('RGBA'); layer.putalpha(mask)
    layer=layer.crop(box)
    if flip: layer=ImageOps.mirror(layer)
    layer=layer.resize((max(1,round(layer.width*scale)),max(1,round(layer.height*scale))),Image.Resampling.LANCZOS)
    layer=layer.rotate(angle,Image.Resampling.BICUBIC,expand=True)
    out=im.copy()
    if reference==(640,425):
        # Remove the wall-mounted sink by copying adjacent unoccupied wall.
        # The patch is feathered, and the sink is then pasted onto the mattress.
        patch=im.crop((round(385*w/rw),round(107*h/rh),round(501*w/rw),round(221*h/rh)))
        pm=Image.new('L',patch.size,0)
        ImageDraw.Draw(pm).rectangle((5,5,patch.width-6,patch.height-6),fill=255)
        pm=pm.filter(ImageFilter.GaussianBlur(4))
        out.paste(patch,(round(265*w/rw),round(107*h/rh)),pm)
    out.paste(layer,position,layer.getchannel('A'))
    return out

def run():
    originals=locate_originals()
    base=Path('controlled_hallucinations')
    for name in ('originals','edited','masks','review'):
        (base/name).mkdir(parents=True,exist_ok=True)
    rows=[]
    fig,axes=plt.subplots(len(IDS),3,figsize=(13,27))
    for i,id in enumerate(IDS):
        category,description,reference,pts,pos,scale,angle,flip=SPECS[id]
        im=Image.open(originals[id]).convert('RGB')
        out=paste_detail(im,pts,pos,scale,angle,flip,reference)
        # Count substantive RGB differences (maximum channel delta >= 10).
        diff=np.abs(np.asarray(im,dtype=np.int16)-np.asarray(out,dtype=np.int16)).max(axis=2)
        changed=diff>=10
        pct=100*changed.mean()
        name=f'{id:012d}.png'
        im.save(base/'originals'/name); out.save(base/'edited'/name)
        Image.fromarray(changed.astype('uint8')*255).save(base/'masks'/name)
        marked=out.copy(); overlay=Image.new('RGB',im.size,(255,60,40))
        marked=Image.composite(Image.blend(out,overlay,.40),out,Image.fromarray(changed.astype('uint8')*255))
        marked.save(base/'review'/name)
        for ax,img,title in zip(axes[i],[im,out,marked],[f'Original {id}',f'{category}: {pct:.2f}% changed','Highlighted changed pixels']):
            ax.imshow(img);ax.set_title(title,fontsize=10);ax.axis('off')
        rows.append(dict(image_id=id,category=category,intended_edit=description,changed_pixel_percent=round(pct,3),target_10_15_percent=10<=pct<=15,source_file=originals[id].name,source_sha256=hashlib.sha256(originals[id].read_bytes()).hexdigest(),method='Controlled polygon cutout and composite; no generative model',validation='Pending human approval'))
        print(f'{id}: {pct:.2f}% | {description}')
    fig.tight_layout();fig.savefig(base/'comparison.png',dpi=140,bbox_inches='tight');plt.show();plt.close(fig)
    with (base/'edit_log.csv').open('w',newline='',encoding='utf-8') as f:
        dw=csv.DictWriter(f,fieldnames=rows[0]);dw.writeheader();dw.writerows(rows)
    (base/'edit_parameters.json').write_text(json.dumps(SPECS,indent=2))
    if Path(__file__).is_file(): shutil.copy2(__file__,base/'controlled_hallucinations.py')
    archive=shutil.make_archive(str(base),'zip',base)
    print('Saved:',archive)
    return archive

if __name__=='__main__':
    archive=run()
    try:
        from google.colab import files
        files.download(archive)
    except ImportError:
        pass
