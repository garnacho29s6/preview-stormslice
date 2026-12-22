"""Budget-adaptive SS-TXT-2 encoder; no modifications to the wire schema."""
import math,time
import numpy as np
from PIL import Image,ImageDraw
from core.semantic_scene_v2 import Q, wire, validate, encode, infer_water_contact

def _integrals(mask):
    return [np.pad((mask==c).astype(np.int32),((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32) for c in range(8)]

def majority_grid(mask,w,h,integrals=None):
    # Exact area counts over non-overlapping integer bins.
    H,W=mask.shape
    xs=np.rint(np.linspace(0,W,w+1)).astype(int);ys=np.rint(np.linspace(0,H,h+1)).astype(int)
    counts=[]
    for a in (_integrals(mask) if integrals is None else integrals):
        counts.append(a[ys[1:,None],xs[None,1:]]-a[ys[:-1,None],xs[None,1:]]-a[ys[1:,None],xs[None,:-1]]+a[ys[:-1,None],xs[None,:-1]])
    return np.argmax(counts,axis=0).astype('uint8')

def rasterize(p,shape):
    h,w=shape
    if 'g' in p:
        gw,gh,g=p['g'];a=np.array(list(g),np.uint8).reshape(gh,gw)
        # same continuous cell semantics as the dashboard
        return a[np.minimum(gh-1,((np.arange(h)+.5)*gh/h).astype(int))[:,None],
                 np.minimum(gw-1,((np.arange(w)+.5)*gw/w).astype(int))[None,:]]
    im=Image.new('L',(w,h));d=ImageDraw.Draw(im)
    for c,flat in p.get('r',[]):
        pts=[(round(x/Q*(w-1)),round(y/Q*(h-1))) for x,y in zip(flat[::2],flat[1::2])]
        d.polygon(pts,fill=c)
    return np.array(im)

def metrics(mask,p):
    dec=rasterize(p,mask.shape)
    ious={}; weights=[]
    for c in range(1,8):
        union=np.count_nonzero((mask==c)|(dec==c))
        if union:
            iou=float(np.count_nonzero((mask==c)&(dec==c))/union);ious[str(c)]=iou
            weights.append((iou,2 if c in (1,6,7) else 1))
    return {'codec_miou':float(np.mean(list(ious.values()))) if ious else None,
            'pixel_agreement':float((mask==dec).mean()),'water_iou':ious.get('1'),
            'weighted_iou':sum(v*w for v,w in weights)/sum(w for _,w in weights) if weights else float((mask==dec).mean()),
            'per_class_iou':ious}

def _boundaries(grid,c):
    H,W=grid.shape;edges={}
    def add(a,b):edges.setdefault(a,set()).add(b)
    for y,x in zip(*np.where(grid==c)):
        x,y=int(x),int(y)
        if y==0 or grid[y-1,x]!=c:add((x,y),(x+1,y))
        if x==W-1 or grid[y,x+1]!=c:add((x+1,y),(x+1,y+1))
        if y==H-1 or grid[y+1,x]!=c:add((x+1,y+1),(x,y+1))
        if x==0 or grid[y,x-1]!=c:add((x,y+1),(x,y))
    dirs={(1,0):0,(0,1):1,(-1,0):2,(0,-1):3}
    while edges:
        start=min(edges);cur=start;prev=None;path=[]
        while cur in edges:
            opts=edges[cur]
            if prev is None:nxt=min(opts)
            else:
                k=dirs[(cur[0]-prev[0],cur[1]-prev[1])]
                nxt=min(opts,key=lambda q:({1:0,0:1,3:2,2:3}[(dirs[(q[0]-cur[0],q[1]-cur[1])]-k)%4],q))
            opts.remove(nxt)
            if not opts:del edges[cur]
            path.append(cur);prev,cur=cur,nxt
            if cur==start:break
        if cur==start and len(path)>=4:
            v=np.array(path,float)
            area=.5*np.sum(v[:,0]*np.roll(v[:,1],-1)-v[:,1]*np.roll(v[:,0],-1))
            if area>0:yield area,v

def _rdp(a,eps):
    if len(a)<=2:return a
    ab=a[-1]-a[0];norm=np.dot(ab,ab)
    if norm==0:d=np.linalg.norm(a-a[0],axis=1)
    else:d=np.linalg.norm(a-a[0]-np.clip((a-a[0])@ab/norm,0,1)[:,None]*ab,axis=1)
    i=int(np.argmax(d))
    if d[i]<=eps:return a[[0,-1]]
    return np.concatenate((_rdp(a[:i+1],eps)[:-1],_rdp(a[i:],eps)))

def polygon_candidates(grid,eps):
    h,w=grid.shape;regions=[]
    for c in range(1,8):
        for area,v in _boundaries(grid,c):
            if area<2:continue
            # split closed loop into two open paths for simplification
            k=int(np.argmax(np.linalg.norm(v-v[0],axis=1)))
            if not k:continue
            v=np.concatenate((_rdp(v[:k+1],eps)[:-1],_rdp(np.concatenate((v[k:],v[:1])),eps)[:-1]))
            q=np.rint(np.clip(v/[w,h],0,1)*Q).astype(int)
            if not 3<=len(q)<=128:continue
            regions.append((float(area),[c,q.ravel().tolist()]))
    # Large exterior regions first; small enclosed regions painted afterward.
    return sorted(regions,key=lambda x:-x[0])

def encode_adaptive(base,mask,budget):
    mask=np.asarray(mask)
    if mask.ndim!=2 or not np.issubdtype(mask.dtype,np.integer) or mask.min()<0 or mask.max()>7:raise ValueError('Invalid canonical mask')
    h,w=mask.shape
    best=base;bm=metrics(mask,base);best_vector=None;vm=None
    def consider(p):
        nonlocal best,bm,best_vector,vm
        if len(wire(p))>budget:return
        m=metrics(mask,p)
        if "r" in p and (vm is None or m["weighted_iou"]>vm["weighted_iou"]):
            best_vector,vm=p,m
        # Water-weighted fidelity primary. Prefer smaller payload for near ties.
        old=bm['weighted_iou'];new=m['weighted_iou']
        if new>old+1e-8 or (abs(new-old)<=1e-8 and (m['pixel_agreement']>bm['pixel_agreement']+1e-8 or (abs(m['pixel_agreement']-bm['pixel_agreement'])<=1e-8 and len(wire(p))<len(wire(best))))):
            best,bm=p,m
    remaining=budget-len(wire(base))
    if remaining<16:return validate(best,budget),bm
    integrals=_integrals(mask)
    # Choose candidates up to the full remaining budget, rather than fixed four grids.
    for gw in range(2,min(64,w)+1):
        gh=min(64,h,max(1,round(gw*h/w)))
        if gw*gh>remaining-10:continue
        g=majority_grid(mask,gw,gh,integrals)
        consider({**base,'g':[gw,gh,''.join(map(str,g.ravel()))]})
    # Candidate polygons at multiple spatial scales/approximation levels.
    # Also try dominant-class base polygon so large background classes cost only 4 vertices.
    for gw in (12,20,32,48):
        if gw>w:continue
        gh=min(h,64,max(2,round(gw*h/w)));g=majority_grid(mask,gw,gh,integrals)
        vals,cnts=np.unique(g[g>0],return_counts=True)
        dom=int(vals[int(np.argmax(cnts))]) if len(vals) else 0
        for eps in (.35,.75,1.25,1.85):
            rs=polygon_candidates(g,eps)
            # Try complete set and budgeted subset; never imply omitted areas are dry.
            allr=[r for _,r in rs]
            if allr:consider({**base,'r':allr})
            chosen=[]
            for area,r in sorted(rs,key=lambda x:-(x[0]*(2 if x[1][0] in (1,6,7) else 1))):
                trial=sorted(chosen+[(area,r)],key=lambda x:-x[0])
                if len(wire({**base,'r':[a for _,a in trial]}))<=budget:chosen=trial
            if chosen:consider({**base,'r':[r for _,r in chosen]})
            if dom and (g==dom).mean()>=.28:
                base_poly=[dom,[0,0,Q,0,Q,Q,0,Q]]
                rest=[(area,r) for area,r in rs if r[0]!=dom]
                chosen_d=[]
                for area,r in sorted(rest,key=lambda x:-(x[0]*(2.4 if x[1][0] in (1,6,7) else 1.5 if x[1][0]==2 else 1))):
                    trial=sorted(chosen_d+[(area,r)],key=lambda x:-x[0])
                    cand=[base_poly]+[a for _,a in trial]
                    if len(wire({**base,'r':cand}))<=budget:chosen_d=trial
                if chosen_d:consider({**base,'r':[base_poly]+[r for _,r in chosen_d]})
    # Prefer compact vectors when their fidelity is practically equivalent.
    if best_vector is not None and len(wire(best_vector))<=len(wire(best)) and vm["weighted_iou"]>=bm["weighted_iou"]-.04 and vm["pixel_agreement"]>=bm["pixel_agreement"]-.04 and (bm["water_iou"] is None or (vm["water_iou"] is not None and vm["water_iou"]>=bm["water_iou"]-.04)):
        best,bm=best_vector,vm
    # Do not send very coarse or misleading terrain just to fill unused bytes.
    if bm["weighted_iou"]<.25 or (bm["water_iou"] is not None and bm["water_iou"]<.40):
        best,bm=base,metrics(mask,base)
    return validate(best,budget),bm

def deduplicate(detections,threshold=.75):
    def good(d):
        try:
            b=np.asarray(d['bbox'],float);c=float(d['conf'])
            return b.shape==(4,) and np.isfinite(b).all() and math.isfinite(c) and b[2]>b[0] and b[3]>b[1]
        except (KeyError,TypeError,ValueError):return False
    out=[]
    for d in sorted((d for d in detections if good(d)),key=lambda x:float(x['conf']),reverse=True):
        a=np.asarray(d['bbox'],float)
        duplicate=False
        for e in out:
            if e.get('class_name')!=d.get('class_name'):continue
            b=np.asarray(e['bbox'],float);inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
            union=np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter
            if union>0 and inter/union>=threshold:duplicate=True;break
        if not duplicate:out.append(d)
    return out

def build_v5_packet(rgb,detections,mask,*,seq=1,budget=1200,timestamp_ms=None):
    h,w=rgb.shape[:2];classes={'person':1,'boat':2,'car':3,'truck':3,'bus':3,'vehicle':3};objects=[]
    det=deduplicate(detections)
    for d in det:
        c=classes.get(d.get('class_name'))
        if c is None:continue
        b=np.array(d['bbox'],float);x,y,x2,y2=np.rint(np.clip(b/[w,h,w,h],0,1)*Q).astype(int).tolist()
        if x2<=x or y2<=y:continue
        o=[len(objects)+1,c,x,y,x2-x,y2-y,round(np.clip(float(d['conf']),0,1)*100),0]
        if c==1:
            on_boat=any(e.get('class_name')=='boat' and e['bbox'][0]<=(b[0]+b[2])/2<=e['bbox'][2] and e['bbox'][1]<=b[3]<=e['bbox'][3] for e in det)
            # Feet are treated as visible only if the box is not cut by the image bottom and is tall enough.
            feet_visible=bool(o[3]+o[5]<=int(Q*.97) and o[5]*h/Q>=12 and o[4]*w/Q>=4)
            o.append(infer_water_contact(mask,o[2:6],feet_visible=feet_visible) if mask is not None and not on_boat else 0)
        objects.append(o)
    base=encode(seq=seq,timestamp_ms=int(time.time()*1000) if timestamp_ms is None else timestamp_ms,image_size=(w,h),objects=objects,budget=budget)
    if mask is None:return base,{},det
    p,m=encode_adaptive(base,mask,budget)
    return p,m,det
