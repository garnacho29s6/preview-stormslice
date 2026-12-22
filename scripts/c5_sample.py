"""Synthetic test fixture generator, NOT AI inference or field data."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.semantic_scene_v2 import encode,wire
R=[
 [1,[0,0,1023,0,1023,1023,0,1023]],
 [5,[0,0,280,0,320,205,240,320,0,280]],
 [4,[0,0,190,0,205,140,110,230,0,150]],
 [4,[770,0,1023,0,1023,320,880,290,740,145]],
 [3,[0,355,210,305,480,410,700,455,1023,350,1023,430,700,540,470,490,200,385,0,440]],
 [6,[470,410,700,455,820,414,845,493,700,540,470,490]],
 [2,[300,180,495,170,510,360,315,375]],
 [7,[580,120,730,110,745,260,590,270]],
 [2,[95,570,245,540,270,690,120,720]],
 [4,[0,850,170,810,320,890,310,1023,0,1023]],
 [5,[865,760,1023,720,1023,1023,855,1023]],
]
O=[[1,1,364,220,24,52,94,0,1],[2,1,419,610,24,52,87,0,4],[3,2,640,650,120,48,92,0],[4,3,150,324,70,30,82,0],[5,1,612,157,24,52,76,0,2]]
def sample(budget=1200):
    import cv2
    import numpy as np
    from core.semantic_scene_v2 import from_mask
    mask=np.zeros((360,640),dtype='uint8')
    for cls,flat in R:
        pts=np.rint(np.array(flat).reshape(-1,2)/1023*[639,359]).astype('int32')
        cv2.fillPoly(mask,[pts],cls)
    _,grids=from_mask(mask)
    # Synthetic, non-measured metric depth bins, independent of RGB brightness.
    # Dry classes do not imply known depth here; leave them unknown.
    dw,dh=12,7
    depth=[]
    for j in range(dh):
        for i in range(dw):
            cy=int((j+.5)*mask.shape[0]/dh);cx=int((i+.5)*mask.shape[1]/dw)
            cls=int(mask[cy,cx]); depth.append(str(min(4,1+(i+j)//4)) if cls in (1,6,7) else '?')
    return encode(seq=1,timestamp_ms=1796550000000,image_size=(1280,720),objects=O,regions=R,grids=grids,elevation=[8,5,'5544333344554433334433222222112222111122'],depth=[dw,dh,''.join(depth),3],budget=budget)

if __name__=='__main__':
    for b in (1200,600,300,160):
        p=sample(b); path=Path(__file__).resolve().parents[1]/f'web/c5/sample-{b}.json'; path.write_bytes(wire(p)); print(b,len(wire(p)),path)
