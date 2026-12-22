"""Optional human-seeded water segmentation. Not a pretrained water detector.
Only suggested corrections from observed color and texture; not physical immersion.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

def _features(rgb):
    x=np.asarray(rgb,dtype=np.float32)/255
    x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
    xyz=x@np.array([[.4124564,.2126729,.0193339],[.3575761,.7151522,.1191920],[.1804375,.0721750,.9503041]],np.float32)
    xyz/=np.array([.95047,1,1.08883],np.float32)
    f=np.where(xyz>.008856,np.cbrt(xyz),7.787*xyz+16/116)
    lab=np.stack((116*f[:,:,1]-16,500*(f[:,:,0]-f[:,:,1]),200*(f[:,:,1]-f[:,:,2])),axis=-1)
    lum=lab[:,:,0]
    texture=np.sqrt(np.maximum(0,ndi.uniform_filter(lum**2,5)-ndi.uniform_filter(lum,5)**2))
    return np.concatenate([lab/np.array([16,9,9],np.float32),texture[:,:,None]/6],axis=2)

def _samples(f,seeds):
    h,w=f.shape[:2];out=[];points=[]
    for x,y in seeds:
        if not (np.isfinite(x) and np.isfinite(y) and 0<=x<=1 and 0<=y<=1):raise ValueError('Seed must be normalized x,y in [0,1]')
        ix,iy=round(x*(w-1)),round(y*(h-1));points.append((iy,ix))
        cut=f[max(0,iy-3):iy+4,max(0,ix-3):ix+4].reshape(-1,f.shape[2])
        out.append(np.median(cut,axis=0))
    return np.array(out,np.float32),points

def refine_water(rgb,mask,positive,negative,*,radius=1.65,margin=.40):
    """Learn scene-specific color/texture prototypes from water and nonwater clicks.
    Keep only plausible connected patches; preserve original labels elsewhere.
    Requires explicit positive and negative clicks; no hidden scene coordinates.
    """
    if not positive or not negative:raise ValueError('Provide both water and dry seeds')
    if not 0<radius<=4 or not 0<=margin<=2:raise ValueError('Invalid calibration settings')
    mask=np.asarray(mask)
    if mask.ndim!=2 or not np.issubdtype(mask.dtype,np.integer) or mask.min()<0 or mask.max()>7:raise ValueError('Expected canonical mask')
    h,w=mask.shape
    im=np.asarray(Image.fromarray(np.asarray(rgb,dtype=np.uint8)).resize((w,h),Image.Resampling.BILINEAR))
    f=_features(im);pos,pts=_samples(f,positive);neg,_=_samples(f,negative)
    def distance(protos):
        d=np.full((h,w),np.inf,np.float32)
        for p in protos:d=np.minimum(d,np.square(f-p).sum(2))
        return np.sqrt(d)
    dp,dn=distance(pos),distance(neg)
    candidates=(dp<radius)&(dp+margin<dn)
    candidates=ndi.binary_opening(candidates,iterations=1)
    candidates=ndi.binary_closing(candidates,iterations=1)
    labels,n=ndi.label(candidates)
    # Only retain connected areas large enough for a region and supported by
    # seed or a close color prototype. No automatic fill of holes or roofs.
    sizes=np.bincount(labels.ravel()); strong=(dp<radius*.66)&(dp+margin<dn)&candidates
    support=np.bincount(labels[strong],minlength=len(sizes))
    keep=(sizes>=max(15,round(h*w*.00035)))&(support>=np.maximum(3,sizes*.07))
    for y,x in pts:
        if labels[y,x]:keep[labels[y,x]]=True
    keep[0]=False
    water=keep[labels]
    result=mask.copy();result[water]=1
    return result,{'added_water_pixels':int((water&(mask!=1)).sum()),'suggested_water_pct':round(float(water.mean())*100,2),'method':'operator-seeded color/texture (unverified)'}


def detection_guided_seeds(rgb_shape, mask, detections, *, max_per_class=4):
    """Derive calibration seeds from the image itself (no operator, no hidden coordinates).

    Positive (water) seeds: pixels just below the feet of detected people and around detected boats,
    kept only where the automatic mask does not already say tree/building. Negative seeds: interior
    points of confidently predicted tree and building regions.
    Returns (water, nonwater) normalized (x, y) lists, or None when evidence is insufficient.
    This is a heuristic hint, NOT verified: people can stand on roofs. Declare it as 'detection-guided'.
    """
    mask = np.asarray(mask); mh, mw = mask.shape; H, W = rgb_shape[:2]
    sx, sy = (mw - 1) / max(W - 1, 1), (mh - 1) / max(H - 1, 1)
    pos = []
    for d in detections:
        name = d.get('class_name')
        if name not in ('person', 'boat'):
            continue
        if float(d.get('conf', 1.0)) < (.55 if name == 'boat' else .25):
            continue
        x1, y1, x2, y2 = [float(v) for v in d['bbox']]; bw, bh = x2 - x1, y2 - y1
        if bw < 3 or bh < 5:
            continue
        cand = [((x1 + x2) / 2, y2 + .12 * bh)] if name == 'person' else [((x1 + x2) / 2, y2 + .20 * bh)]
        for x, y in cand:
            ix, iy = int(round(x * sx)), int(round(y * sy))
            if 0 <= ix < mw and 0 <= iy < mh and mask[iy, ix] not in (2, 4, 7):
                pos.append((ix / max(mw - 1, 1), iy / max(mh - 1, 1)))
    # When few/no people or boats are detected (e.g. high-altitude nadir shots), also sample
    # interior points of FloodNet's own flooded_road (6) regions so muddy floodwater still calibrates.
    if len(pos) < 2:
        dist_fr = ndi.distance_transform_edt(mask == 6)
        for _ in range(3):
            iy, ix = np.unravel_index(int(np.argmax(dist_fr)), dist_fr.shape)
            if dist_fr[iy, ix] < 4:
                break
            pos.append((ix / max(mw - 1, 1), iy / max(mh - 1, 1)))
            yy, xx = np.ogrid[:mh, :mw]
            dist_fr[(yy - iy) ** 2 + (xx - ix) ** 2 <= (max(8, dist_fr[iy, ix] * 1.5)) ** 2] = 0
    neg = []
    for cls in (4, 2, 7):
        dist = ndi.distance_transform_edt(mask == cls)
        for _ in range(max_per_class):
            iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
            if dist[iy, ix] < 4:
                break
            neg.append((ix / max(mw - 1, 1), iy / max(mh - 1, 1)))
            yy, xx = np.ogrid[:mh, :mw]
            dist[(yy - iy) ** 2 + (xx - ix) ** 2 <= (max(8, dist[iy, ix] * 1.5)) ** 2] = 0
    if len(pos) < 2 or len(neg) < 2:
        return None
    return pos, neg
