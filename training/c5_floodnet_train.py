"""Train SegFormer-B0 on indexed FloodNet masks. Run in Kaggle GPU notebook.
No automatic random split: official train/val/test remain isolated.
"""
from pathlib import Path
import json, random, time, zipfile
import numpy as np
from PIL import Image

CLASSES=['background','building_flooded','building_non_flooded','road_flooded','road_non_flooded','water','tree','vehicle','pool','grass']
MEAN=np.array([.485,.456,.406],dtype=np.float32)
STD=np.array([.229,.224,.225],dtype=np.float32)

def pair_dirs(images,masks):
    images,masks=Path(images),Path(masks)
    lookup={}
    for p in sorted(masks.glob('*.png')):
        k=p.stem.removesuffix('_lab').removesuffix('_label').removesuffix('_mask')
        if k in lookup: raise ValueError(f'Duplicate mask: {k}')
        lookup[k]=p
    result=[]; missing=[]
    for p in sorted(images.iterdir()):
        if p.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
        if p.stem in lookup: result.append((p,lookup[p.stem]))
        else: missing.append(p.name)
    if missing: raise ValueError(f'{len(missing)} unpaired images in {images}: {missing[:5]}')
    if not result: raise ValueError(f'No pairs in {images} / {masks}')
    return result

def discover(root,split):
    root=Path(root)
    alias={'train':['train'],'val':['val','valid','validation'],'test':['test']}[split]
    matches=[]
    for name in alias:
        for d in root.rglob(f'{name}-org-img'):
            m=d.with_name(f'{name}-label-img')
            if d.is_dir() and m.is_dir(): matches.append((d,m))
        for d in root.rglob('org-img'):
            if d.parent.name.lower()==name:
                for mn in ('label-img-dec','label-img'):
                    m=d.with_name(mn)
                    if m.is_dir(): matches.append((d,m)); break
    if len(matches)!=1: raise ValueError(f'{split}: expected one dataset layout, found {matches}. Narrow DATA_ROOT or specify DIRS.')
    return pair_dirs(*matches[0])

def read_mask(path):
    with Image.open(path) as im: m=np.asarray(im)
    if m.ndim!=2 or not np.issubdtype(m.dtype,np.integer) or not np.isin(m,list(range(10))+[255]).all():
        raise ValueError(f'{path}: expected indexed labels 0..9 (255 ignore), not RGB palette visualization')
    return m.astype(np.uint8)

def assert_disjoint(parts):
    for i,a in enumerate(parts):
        for b in parts[i+1:]:
            overlap={p.stem for p,_ in a}&{p.stem for p,_ in b}
            if overlap: raise ValueError(f'Split overlap: {sorted(overlap)[:5]}')

def report(cm):
    tp=np.diag(cm); union=cm.sum(0)+cm.sum(1)-tp
    iou=np.divide(tp,union,out=np.zeros_like(tp,dtype=float),where=union>0)
    return {'miou':float(iou[union>0].mean()) if (union>0).any() else None,'per_class_iou':{n:(float(iou[i]) if union[i] else None) for i,n in enumerate(CLASSES)},'pixel_accuracy':float(tp.sum()/max(1,cm.sum()))}

def train(DATA_ROOT, OUT, *, DIRS=None, SIZE=512, BATCH=4, EPOCHS=30, LR=6e-5, SEED=42, SMOKE=False, RESUME=False, PRETRAINED='nvidia/mit-b0'):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset,DataLoader
    from transformers import SegformerForSemanticSegmentation
    from tqdm.auto import tqdm
    if not torch.cuda.is_available(): raise RuntimeError('Enable GPU accelerator on Kaggle')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    device='cuda'; OUT=Path(OUT); OUT.mkdir(parents=True,exist_ok=True)
    splits={s:(pair_dirs(*DIRS[s]) if DIRS else discover(DATA_ROOT,s)) for s in ('train','val','test')}
    assert_disjoint(list(splits.values()))
    print({k:len(v) for k,v in splits.items()})
    if SMOKE:
        splits={k:v[:min(8,len(v))] for k,v in splits.items()}; EPOCHS=1
        if RESUME: raise ValueError('Do not resume a smoke test')
    # Inspect masks up front. Class distribution from TRAIN only.
    hist=np.zeros(10,dtype=np.int64)
    for _,p in tqdm(splits['train'],desc='Check train labels'):
        m=read_mask(p); hist+=np.bincount(m[m<10],minlength=10)
    print('Train class pixels',dict(zip(CLASSES,hist.tolist())))
    if not SMOKE and (hist==0).any(): raise ValueError('Missing train classes; verify dataset/labels')
    weights=np.sqrt(hist.sum()/np.maximum(hist,1)); weights=np.clip(weights/np.median(weights[hist>0]),.35,4)
    weights=torch.tensor(weights,dtype=torch.float32,device=device)
    class Data(Dataset):
        def __init__(self, pairs, aug=False): self.pairs=pairs; self.aug=aug
        def __len__(self): return len(self.pairs)
        def __getitem__(self,i):
            import cv2
            p,q=self.pairs[i]
            with Image.open(p) as im: rgb=np.asarray(im.convert('RGB'))
            m=read_mask(q)
            if rgb.shape[:2]!=m.shape: raise ValueError(f'Image/mask shape mismatch: {p}')
            rgb=cv2.resize(rgb,(SIZE,SIZE),interpolation=cv2.INTER_LINEAR); m=cv2.resize(m,(SIZE,SIZE),interpolation=cv2.INTER_NEAREST)
            if self.aug and random.random()<.5: rgb=rgb[:,::-1]; m=m[:,::-1]
            x=((rgb.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1).copy()
            return torch.from_numpy(x),torch.from_numpy(m.astype(np.int64))
    loaders={k:DataLoader(Data(v,k=='train'),batch_size=BATCH,shuffle=k=='train',num_workers=0,pin_memory=True) for k,v in splits.items()}
    model=SegformerForSemanticSegmentation.from_pretrained(PRETRAINED,num_labels=10,id2label=dict(enumerate(CLASSES)),label2id={n:i for i,n in enumerate(CLASSES)},ignore_mismatched_sizes=True).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda'); sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=EPOCHS)
    history=[]; best=-1.; start=0
    last=OUT/'last.pt'; best_path=OUT/'best.pt'
    if RESUME:
        ck=torch.load(last,map_location='cpu',weights_only=False); model.load_state_dict(ck['model']); optim.load_state_dict(ck['optim']); sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler']); start=ck['epoch']+1; best=ck['best']; history=ck['history']
    @torch.no_grad()
    def evaluate(split):
        model.eval(); cm=np.zeros((10,10),np.int64)
        for x,y in tqdm(loaders[split],desc=split,leave=False):
            x=x.to(device); y=y.to(device)
            with torch.autocast(device_type='cuda',dtype=torch.float16): z=model(pixel_values=x).logits
            pred=F.interpolate(z.float(),size=y.shape[-2:],mode='bilinear',align_corners=False).argmax(1)
            keep=y<10; cm+=torch.bincount((y[keep]*10+pred[keep]),minlength=100).reshape(10,10).cpu().numpy()
        return report(cm)
    for epoch in range(start,EPOCHS):
        model.train(); losses=[]
        for x,y in tqdm(loaders['train'],desc=f'Epoch {epoch+1}/{EPOCHS}'):
            if not (y<10).any(): continue
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True); optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.float16): z=model(pixel_values=x).logits
            z=F.interpolate(z.float(),size=y.shape[-2:],mode='bilinear',align_corners=False)
            loss=F.cross_entropy(z,y,weight=weights,ignore_index=255)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            scaler.scale(loss).backward(); scaler.unscale_(optim); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); scaler.step(optim); scaler.update(); losses.append(loss.item())
        sched.step(); val=evaluate('val'); row={'epoch':epoch+1,'train_loss':float(np.mean(losses)),**val}; history.append(row); print(row)
        if val['miou'] is not None and val['miou']>best:
            best=val['miou']; torch.save(model.state_dict(),best_path)
        torch.save({'epoch':epoch,'model':model.state_dict(),'optim':optim.state_dict(),'sched':sched.state_dict(),'scaler':scaler.state_dict(),'best':best,'history':history},last)
        (OUT/'history.json').write_text(json.dumps(history,indent=2))
    model.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=True)); test=evaluate('test')
    metrics={'model':'SegFormer-B0','smoke':SMOKE,'input_size':SIZE,'train_count':len(splits['train']),'val_count':len(splits['val']),'test_count':len(splits['test']),'best_val_miou':best,'test':test}
    print(metrics); (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    # Export CPU static FP32 model. Validate ONNX using actual validation image.
    import onnx, onnxruntime as ort
    class Export(torch.nn.Module):
        def __init__(self,m): super().__init__(); self.m=m
        def forward(self,x): return self.m(pixel_values=x).logits
    wrapper=Export(model.cpu().eval()); x=next(iter(loaders['val']))[0][:1].contiguous()
    dest=OUT/'model.onnx'
    with torch.no_grad(): ref=wrapper(x).numpy()
    torch.onnx.export(wrapper,x,str(dest),input_names=['pixel_values'],output_names=['logits'],opset_version=17,dynamo=False)
    onnx.checker.check_model(str(dest)); sess=ort.InferenceSession(str(dest),providers=['CPUExecutionProvider']); actual=sess.run(None,{'pixel_values':x.numpy()})[0]
    np.testing.assert_allclose(ref,actual,atol=2e-4,rtol=2e-3)
    (OUT/'classes.json').write_text(json.dumps({'classes':CLASSES,'input_size':SIZE,'preprocess':'rgb-square-imagenet-v1','smoke':SMOKE},indent=2))
    bundle=OUT/('SMOKE_ONLY.zip' if SMOKE else 'StormSlice-C5-SegFormer-Model.zip')
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['model.onnx','classes.json','metrics.json','history.json']: z.write(OUT/name,'assets/models/c5_segmentation/'+name)
        for ext in OUT.glob('model.onnx.*'): z.write(ext,'assets/models/c5_segmentation/'+ext.name)
    print('Export:',bundle); return metrics
