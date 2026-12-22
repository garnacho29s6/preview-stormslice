"""Doodleverse FloodNet v13 FP32 ONNX adapter for C5, independent of old models."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from core.c5_ai_pipeline import FLOODNET_CLASSES, CANONICAL

MODEL_DIR = Path(__file__).resolve().parents[1] / 'assets/models/c5_floodnet'
PALETTE = np.array([[70,80,88],[45,143,221],[211,164,117],[174,180,186],
                    [48,140,100],[184,180,99],[36,91,175],[184,102,75]], np.uint8)
LABELS = ['Unknown','Water','Building','Road','Tree','Grass','Flooded road','Flooded building']

def preprocess(rgb):
    # Per-image global standardization, then resize to the model's native dimensions.
    # RGB channels; no ImageNet normalization. FP32 for Intel CPU.
    x=np.asarray(rgb,dtype=np.float32)
    if x.ndim!=3 or x.shape[2]!=3 or not x.size or not np.isfinite(x).all():
        raise ValueError('Expected finite RGB HWC image')
    x=(x-x.mean())/max(float(x.std()),1/np.sqrt(x.size))
    return np.ascontiguousarray(np.stack([
        np.asarray(Image.fromarray(x[:,:,i]).resize((768,512),Image.Resampling.BILINEAR))
        for i in range(3)
    ])[None],dtype=np.float32)

def decode_probabilities(raw,confidence=.60):
    a=np.asarray(raw,dtype=np.float32)
    if a.shape!=(1,10,512,768) or not np.isfinite(a).all():
        raise ValueError('Invalid FloodNet output shape or values')
    if a.min()<-1e-5 or a.max()>1.00001 or not np.allclose(a.sum(axis=1),1,atol=1e-3):
        raise ValueError('FloodNet output must be softmax probabilities (not logits)')
    if not 0<=confidence<=1: raise ValueError('Invalid confidence threshold')
    cls=a[0].argmax(0); mask=CANONICAL[cls].copy()
    mask[a[0].max(0)<confidence]=0
    return mask

class FloodNetTerrain:
    def __init__(self,path=MODEL_DIR/'model.onnx',confidence=.60,threads=2):
        import onnxruntime as ort
        self.path=Path(path); self.confidence=float(confidence)
        if not 0<=self.confidence<=1: raise ValueError('confidence must be 0..1')
        metadata=json.loads(self.path.with_name('classes.json').read_text())
        if (metadata.get('classes')!=FLOODNET_CLASSES or
            metadata.get('preprocess')!='rgb-global-standardize-512x768-v1' or
            metadata.get('output')!='nchw-softmax'):
            raise ValueError('Invalid FloodNet model contract')
        opts=ort.SessionOptions(); opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(self.path),sess_options=opts,providers=['CPUExecutionProvider'])
        inp=self.session.get_inputs()[0]; out=self.session.get_outputs()[0]
        if inp.shape!=[1,3,512,768] or out.shape!=[1,10,512,768] or inp.type!='tensor(float)' or out.type!='tensor(float)':
            raise ValueError('Invalid FloodNet ONNX shape/type')
        self.name=inp.name; self.output=out.name
    def predict(self,rgb):
        raw=self.session.run([self.output],{self.name:preprocess(rgb)})[0]
        mask=decode_probabilities(raw,self.confidence)
        h,w=rgb.shape[:2]; scale=min(1,768/max(h,w))
        return np.asarray(Image.fromarray(mask).resize((max(2,round(w*scale)),max(2,round(h*scale))),Image.Resampling.NEAREST))

def preview_image(rgb,mask,path,detections=()):
    """Local visual QA; never included in the network packet."""
    im=Image.fromarray(np.asarray(rgb,dtype=np.uint8)).convert('RGB')
    im.thumbnail((800,600))
    mask=np.asarray(Image.fromarray(mask).resize(im.size,Image.Resampling.NEAREST))
    color=Image.fromarray(PALETTE[mask]); overlay=Image.blend(im,color,.55)
    draw=ImageDraw.Draw(overlay);h,w=rgb.shape[:2]
    for d in detections:
        if d.get('class_name') not in ('person','boat','car','truck','bus','vehicle'):continue
        x1,y1,x2,y2=d['bbox'];box=(x1*im.width/w,y1*im.height/h,x2*im.width/w,y2*im.height/h)
        draw.rectangle(box,outline='#fff1a3',width=2)
        draw.text((box[0],max(0,box[1]-11)),d['class_name'],fill='white')
    out=Image.new('RGB',(im.width*2,im.height+85),'#14232c')
    out.paste(im,(0,24));out.paste(overlay,(im.width,24))
    draw=ImageDraw.Draw(out);draw.text((8,5),'Original image',fill='white')
    draw.text((im.width+8,5),'AI prediction (unverified)',fill='white')
    for i,label in enumerate(LABELS):
        x=8+(i%4)*(out.width//4);y=im.height+32+(i//4)*22
        draw.rectangle((x,y,x+13,y+13),fill=tuple(PALETTE[i]))
        draw.text((x+19,y),label,fill='white')
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);out.save(p)
