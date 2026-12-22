"""Optional relative inverse-depth model; output stays local, never metric flood depth."""
from pathlib import Path
import numpy as np
from PIL import Image
class RelativeDepth:
    def __init__(self,path,threads=2):
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        inp=self.session.get_inputs()[0]
        if len(inp.shape)!=4 or inp.shape[1]!=3 or inp.type!='tensor(float)':raise ValueError('Expected FP32 NCHW depth model')
        self.name=inp.name;self.shape=inp.shape
    def predict(self,rgb):
        h,w=rgb.shape[:2];a,b=self.shape[2:]
        # Depth Anything V2 Small: dimensions divisible by 14; keep aspect for dynamic axes.
        scale=518/min(h,w)
        nh=a if isinstance(a,int) else max(14,round(h*scale/14)*14)
        nw=b if isinstance(b,int) else max(14,round(w*scale/14)*14)
        if max(nh,nw)>1536:raise ValueError('Depth input too large; crop extreme aspect image')
        x=np.asarray(Image.fromarray(rgb).resize((nw,nh),Image.Resampling.BICUBIC),np.float32)/255
        x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        raw=np.asarray(self.session.run(None,{self.name:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0]).squeeze()
        if raw.ndim!=2 or not np.isfinite(raw).all():raise ValueError('Invalid depth output')
        lo,hi=np.percentile(raw,[2,98])
        if hi<=lo:raise ValueError('Relative depth has no contrast')
        norm=np.clip((raw-lo)/(hi-lo),0,1)
        return np.asarray(Image.fromarray(np.uint8(norm*255)).resize((w,h),Image.Resampling.BILINEAR))
    def save_preview(self,rgb,path):
        d=self.predict(rgb);p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(d).save(p)
        return str(p)
