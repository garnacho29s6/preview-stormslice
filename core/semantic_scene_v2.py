"""SS-TXT-2: compact image-plane scene representation. No image bytes on the wire.
Coordinates are integers 0..1023 in the *image plane*, not geographic coordinates.
"""
from __future__ import annotations
import json
import math
from typing import Any

VERSION = 'SS-TXT-2'
LIMIT = 1200
Q = 1023
TERRAIN = ('unknown','water','building','road','vegetation','ground','flooded_road','flooded_building')
OBJECTS = ('unknown','person','boat','vehicle','hazard')
# Optional person-only ninth field. Ordinal apparent waterline, NOT metric depth or urgency.
WATER_CONTACT = ('unknown','no_visible_contact','possible_contact','below_waist','waist_to_chest','chest_or_above')
# Separate optional metric depth grid. 0 = observed no inundation, ? = unknown.
DEPTH_SOURCE = {1:'measured',2:'calibrated_estimate',3:'synthetic'}


def wire(packet: dict) -> bytes:
    return json.dumps(packet, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _int(v, lo, hi):
    return type(v) is int and lo <= v <= hi


def validate(p: dict, budget: int = LIMIT) -> dict:
    """Strict schema: reject extra fields, unsafe numbers, unknown types, oversized payload."""
    if not isinstance(p, dict) or set(p) - {'v','s','t','a','o','r','g','z','n','d'}:
        raise ValueError('Unexpected packet fields')
    if p.get('v') != VERSION or not _int(p.get('s'),0,2**31-1) or not _int(p.get('t'),0,2**53-1):
        raise ValueError('Invalid header')
    a=p.get('a')
    if not isinstance(a,list) or len(a)!=2 or not all(_int(i,1,8192) for i in a):
        raise ValueError('Invalid image dimensions')
    if not _int(p.get('n',0),0,100000): raise ValueError('Invalid omitted count')
    objs=p.get('o')
    if not isinstance(objs,list): raise ValueError('Objects required')
    seen=set()
    for o in objs:
        if not isinstance(o,list) or len(o) not in (8,9) or not _int(o[0],0,65535) or o[0] in seen or not _int(o[1],1,4): raise ValueError('Invalid object')
        seen.add(o[0]); x,y,w,h,c,u=o[2:8]
        if not all(_int(i,0,Q) for i in (x,y,w,h)) or not w or not h or x+w>Q or y+h>Q or not _int(c,0,100) or not _int(u,0,4): raise ValueError('Invalid object properties')
        if len(o)==9 and (o[1]!=1 or not _int(o[8],0,5)): raise ValueError('Invalid person water contact')
    if 'r' in p and 'g' in p: raise ValueError('One terrain representation per snapshot')
    if 'r' in p:
        if not isinstance(p['r'],list): raise ValueError('Invalid regions')
        for r in p['r']:
            if not isinstance(r,list) or len(r)!=2 or not _int(r[0],1,7) or not isinstance(r[1],list) or not 6<=len(r[1])<=256 or len(r[1])%2 or not all(_int(i,0,Q) for i in r[1]): raise ValueError('Invalid polygon')
    if 'g' in p:
        g=p['g']
        if not isinstance(g,list) or len(g)!=3 or not _int(g[0],1,64) or not _int(g[1],1,64) or not isinstance(g[2],str) or len(g[2])!=g[0]*g[1] or any(c not in '01234567' for c in g[2]): raise ValueError('Invalid grid')
    if 'z' in p:
        z=p['z']
        if not isinstance(z,list) or len(z)!=3 or not _int(z[0],1,64) or not _int(z[1],1,64) or not isinstance(z[2],str) or len(z[2])!=z[0]*z[1] or any(c not in '0123456789?' for c in z[2]): raise ValueError('Invalid relative elevation grid')
    if 'd' in p:
        d=p['d']
        if not isinstance(d,list) or len(d)!=4 or not _int(d[0],1,64) or not _int(d[1],1,64) or not isinstance(d[2],str) or len(d[2])!=d[0]*d[1] or any(c not in '01234?' for c in d[2]) or not _int(d[3],1,3): raise ValueError('Invalid depth grid or source')
    if len(wire(p))>budget: raise ValueError('Packet exceeds budget')
    return p


def encode(*,seq:int, timestamp_ms:int, image_size:tuple[int,int], objects:list, regions:list|None=None, grids:list|None=None, elevation:list|None=None, depth:list|None=None, budget:int=LIMIT) -> dict:
    """Objects first; retain higher-priority reviewed alerts and people/boats.
    grids: candidates in decreasing fidelity; regions: preferred vector candidate.
    Terrain is dropped, never invented, if no candidate fits. All fields are precomputed.
    """
    if not _int(budget,128,LIMIT): raise ValueError('budget must be 128..1200')
    base={'v':VERSION,'s':seq,'t':timestamp_ms,'a':list(image_size),'o':[],'n':len(objects)}
    if len(wire(base))>budget: raise ValueError('Budget too small for header')
    # Validate candidates even if the byte budget would drop them. No fabricated evidence.
    for o in objects: validate({**base,'o':[o]}, budget=10**9)
    if depth is not None: validate({**base,'d':depth},budget=10**9)
    ordered=sorted(objects,key=lambda o:(o[7] in (2,3),o[7] if o[7] in (2,3) else 0,o[1]==1 and len(o)==9 and o[8]>=2,o[1] in (1,2),o[6]),reverse=True)
    for o in ordered:
        trial={**base,'o':base['o']+[o],'n':base['n']-1}
        if len(wire(trial))<=budget: base=trial
    if depth is not None:
        trial={**base,'d':depth}
        if len(wire(trial))<=budget: base=trial
    candidates=[]
    if regions: candidates.append(('r',regions))
    candidates.extend(('g',g) for g in (grids or []))
    for key,value in candidates:
        trial={**base,key:value}
        if len(wire(trial))<=budget:
            base=trial; break
    if elevation is not None:
        trial={**base,'z':elevation}
        if len(wire(trial))<=budget: base=trial
    return validate(base,budget)


def from_mask(mask, *, grid_sizes=((32,18),(24,14),(16,9),(8,5)), epsilon=0.012, min_area=24):
    """Convert an already-predicted canonical semantic mask (H,W, class 0..7).
    Polygon candidates are accepted only if rasterized agreement >= 0.90 overall
    and >= 0.65 IoU for every present non-unknown class. Otherwise use grids.
    No AI model is bundled; OpenCV is already a StormSlice dependency.
    """
    import cv2
    import numpy as np
    m=np.asarray(mask)
    if m.ndim!=2 or not m.size or not np.issubdtype(m.dtype,np.integer) or m.min()<0 or m.max()>7: raise ValueError('Expected canonical integer class mask 0..7')
    h,w=m.shape
    if min(h,w)<2: raise ValueError('Mask too small')
    m=m.astype('uint8'); polys=[]
    decoded=np.zeros_like(m)
    for cls in range(1,8):
        contours,_=cv2.findContours((m==cls).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c)<min_area: continue
            points=cv2.approxPolyDP(c,epsilon*cv2.arcLength(c,True),True).reshape(-1,2)
            if not 3<=len(points)<=128: continue
            q=np.rint(points / [w-1,h-1] * Q).astype(int)
            polys.append([cls,q.reshape(-1).tolist()])
            cv2.fillPoly(decoded,[np.rint(q / Q * [w-1,h-1]).astype('int32')],cls)
    if (decoded==m).mean()<.90 or any(((decoded==c)&(m==c)).sum()/max(1,((decoded==c)|(m==c)).sum())<.65 for c in range(1,8) if (m==c).any()): polys=[]
    grids=[]
    for gw,gh in grid_sizes:
        counts=np.stack([cv2.resize((m==c).astype('float32'),(gw,gh),interpolation=cv2.INTER_AREA) for c in range(8)])
        grid=counts.argmax(0); grids.append([gw,gh,''.join(map(str,grid.ravel()))])
    return polys,grids


def from_legacy(packet:dict) -> dict:
    """Legacy adapter: HSV terrain/brightness intentionally NOT trusted as semantic/elevation.
    IDs are snapshot-local; existing urgency is not assumed human-verified.
    """
    if packet.get('v')!='SS-TXT-1': raise ValueError('Not SS-TXT-1')
    objs=[]
    for i,o in enumerate(packet.get('obj',[])):
        if not isinstance(o,list) or len(o)<7 or o[1] not in ('P','B','V'): continue
        vals=o[2:6]
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in vals): continue
        x,y,w,h=[round(max(0,min(1,v))*Q) for v in vals]; w=min(w,Q-x); h=min(h,Q-y)
        if w and h and isinstance(o[6],(int,float)) and math.isfinite(o[6]): objs.append([i+1,{'P':1,'B':2,'V':3}[o[1]],x,y,w,h,round(max(0,min(100,o[6]))),0])
    return encode(seq=int(packet['seq']),timestamp_ms=int(packet['ts'])*1000,image_size=(1280,720),objects=objs)


def infer_water_contact(mask, bbox, *, feet_visible=False):
    """Preliminary image-plane water adjacency cue, not physical immersion detection.
    bbox = normalized integer [x,y,w,h] 0..1023; canonical semantic mask 0..7.
    Return 2 (possible contact) only for visible water around lower box; 1 (no
    visible contact) only when feet visibility is externally supplied and dry
    ground/road dominates. Otherwise unknown. Never infer a waterline level.
    Flooded buildings/roads alone do not establish contact with a person.
    """
    import numpy as np
    m=np.asarray(mask)
    if m.ndim!=2 or not m.size or not np.issubdtype(m.dtype,np.integer) or m.min()<0 or m.max()>7: raise ValueError('Expected canonical mask')
    if not isinstance(bbox,(list,tuple)) or len(bbox)!=4 or not all(_int(v,0,Q) for v in bbox): raise ValueError('Invalid bbox')
    x,y,w,h=bbox
    if not w or not h or x+w>Q or y+h>Q: raise ValueError('Invalid bbox')
    H,W=m.shape
    if min(w*W/Q,h*H/Q)<6 or y+h>=Q: return 0
    # Use a narrow patch around the bottom edge, not overlap of the whole box.
    # This is only a cue; perspective, occlusion and boats can confound it.
    x0=max(0,int((x-w*.20)*W/Q)); x1=min(W,math.ceil((x+w*1.20)*W/Q))
    y0=max(0,int((y+h*.75)*H/Q)); y1=min(H,math.ceil((y+h*1.15)*H/Q))
    patch=m[y0:y1,x0:x1]
    if not patch.size: return 0
    if (patch==1).mean()>=.60 or np.isin(patch,(1,6)).mean()>=.60: return 2
    # Dry only when feet are explicitly visible, dry ground/road dominates AND almost no water-like pixels.
    if feet_visible and np.isin(patch,(3,5)).mean()>=.85 and np.isin(patch,(1,6,7)).mean()<=.03: return 1
    return 0
