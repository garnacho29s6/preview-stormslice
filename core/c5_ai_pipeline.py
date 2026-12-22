"""C5 edge-only inference and SS-TXT-2 adapter. Never transmits an image.
No dependence on the demo hybrid detector, fake GPS or HSV terrain.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import cv2
import numpy as np
from core.semantic_scene_v2 import Q, encode, from_mask, infer_water_contact, wire

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'assets/models/c5_segmentation'
FLOODNET_CLASSES = ['background','building_flooded','building_non_flooded','road_flooded','road_non_flooded','water','tree','vehicle','pool','grass']
# Background, vehicles and pools are NOT automatically flood/terrain evidence.
CANONICAL = np.array([0,7,2,6,3,1,4,0,0,5], dtype=np.uint8)
MEAN = np.array([.485,.456,.406],dtype=np.float32)
STD = np.array([.229,.224,.225],dtype=np.float32)


def preprocess(rgb, size):
    x = cv2.resize(rgb, (size,size), interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
    return np.ascontiguousarray(((x-MEAN)/STD).transpose(2,0,1)[None])


def decode_logits(logits, confidence=.60):
    a=np.asarray(logits,dtype=np.float32)
    if a.ndim!=4 or a.shape[:2]!=(1,10) or not np.isfinite(a).all():
        raise ValueError('Expected finite FloodNet logits [1,10,H,W]')
    a=a[0]; idx=a.argmax(axis=0)
    prob=1/np.exp(a-a.max(axis=0,keepdims=True)).sum(axis=0)
    m=CANONICAL[idx].copy(); m[prob<confidence]=0
    return m


class TerrainModel:
    def __init__(self, path=MODEL_DIR/'model.onnx', confidence=.60):
        import onnxruntime as ort
        path=Path(path); metadata=json.loads(path.with_name('classes.json').read_text())
        if metadata.get('smoke'): raise ValueError('Smoke-test weights are not a trained model; export the full run')
        if metadata.get('classes')!=FLOODNET_CLASSES or metadata.get('preprocess')!='rgb-square-imagenet-v1':
            raise ValueError('Wrong model class order or preprocessing contract')
        self.size=int(metadata['input_size']); self.confidence=float(confidence)
        if self.size not in (256,384,512,640,768): raise ValueError('Unexpected input size')
        if not 0<=self.confidence<=1: raise ValueError('confidence must be 0..1')
        opts=ort.SessionOptions(); opts.intra_op_num_threads=2; opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        inp=self.session.get_inputs()[0]; self.name=inp.name
        if inp.shape!=[1,3,self.size,self.size] or inp.type!='tensor(float)': raise ValueError('ONNX input does not match classes.json')
    def predict(self,rgb):
        raw=self.session.run(None,{self.name:preprocess(rgb,self.size)})[0]
        # Restore aspect ratio, keeping the native low-resolution prediction budget.
        m=decode_logits(raw,self.confidence); h,w=rgb.shape[:2]; scale=min(1,384/max(h,w))
        return cv2.resize(m,(max(2,round(w*scale)),max(2,round(h*scale))),interpolation=cv2.INTER_NEAREST)


class Detector:
    def __init__(self,profile='sar_uav_3class',confidence=.25):
        from core import edge_vision_codec as yolo
        self.yolo=yolo; self.profile=profile; self.confidence=confidence
        if profile=='sar_sahi_fusion':
            sess,info=yolo._get_profile_session('sar_uav_3class')
            if sess is None: raise RuntimeError('No YOLO ONNX model available')
            self.info={**info,'profileId':'sar_sahi_fusion','modelName':'YOLO11s-SAHI-Fusion-v4'}
        else:
            sess,info=yolo._get_profile_session(profile)
            if sess is None: raise RuntimeError('No YOLO ONNX model available')
            self.info=info
    def predict(self,rgb):
        if self.profile=='sar_sahi_fusion':
            detections,_=self.yolo.run_sahi_dual_fusion(rgb,fast_live=False)
            return detections
        detections,_=self.yolo.run_yolo11n_onnx(rgb,conf_thresh=self.confidence,model_profile=self.profile)
        return detections


def build_packet(rgb,detections,mask=None,*,seq=1,budget=1200,timestamp_ms=None):
    h,w=rgb.shape[:2]
    if min(h,w)<2: raise ValueError('Image too small')
    if max(h,w)>8192: raise ValueError('Image dimensions exceed SS-TXT-2 limit')
    classes={'person':1,'boat':2,'car':3,'truck':3,'bus':3,'vehicle':3}
    objects=[]
    for det in detections:
        cls=classes.get(det.get('class_name'))
        if cls is None: continue
        vals=np.asarray(det['bbox'],dtype=float)
        conf=float(det['conf'])
        if vals.shape!=(4,) or not np.isfinite(vals).all() or not math.isfinite(conf): continue
        x1,y1,x2,y2=np.rint(np.clip(vals/[w,h,w,h],0,1)*Q).astype(int).tolist()
        if x2<=x1 or y2<=y1: continue
        o=[len(objects)+1,cls,x1,y1,x2-x1,y2-y1,round(max(0,min(1,conf))*100),0]
        if cls==1:
            # If a boat overlaps the feet region, water contact is ambiguous.
            on_boat=False
            for b in detections:
                if b.get('class_name')!='boat': continue
                box=b.get('bbox',[])
                if len(box)==4 and box[0]<=float(vals[0]+vals[2])/2<=box[2] and box[1]<=vals[3]<=box[3]: on_boat=True
            o.append(infer_water_contact(mask,o[2:6]) if mask is not None and not on_boat else 0)
        objects.append(o)
    regions,grids=from_mask(mask,min_area=12) if mask is not None else ([],[])
    # No elevation or metric flood depth inferred from RGB. IDs are snapshot-local.
    return encode(seq=seq,timestamp_ms=int(time.time()*1000) if timestamp_ms is None else timestamp_ms,image_size=(w,h),objects=objects,regions=regions,grids=grids,budget=budget)


def rasterize(packet,shape):
    h,w=shape; m=np.zeros((h,w),np.uint8)
    if 'g' in packet:
        gw,gh,s=packet['g']; return cv2.resize(np.array(list(s),dtype=np.uint8).reshape(gh,gw),(w,h),interpolation=cv2.INTER_NEAREST)
    for cls,pts in packet.get('r',[]):
        xy=np.rint(np.asarray(pts).reshape(-1,2)/Q*[w-1,h-1]).astype(np.int32)
        cv2.fillPoly(m,[xy],cls)
    return m


def codec_metrics(mask,packet):
    decoded=rasterize(packet,mask.shape); scores={}
    for c in range(1,8):
        union=((decoded==c)|(mask==c)).sum()
        if union: scores[str(c)]=float(((decoded==c)&(mask==c)).sum()/union)
    return {'bytes':len(wire(packet)), 'codec_miou':float(np.mean(list(scores.values()))) if scores else None,'pixel_agreement':float((mask==decoded).mean()),'per_class_iou':scores,'omitted_objects':packet['n']}
