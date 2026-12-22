"""C5 v5: same receiver, optional operator-guided water mask and adaptive codec."""
from pathlib import Path
import argparse, gzip, hashlib, json, sys, time, urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from core.c5_floodnet import FloodNetTerrain,MODEL_DIR,preprocess,decode_probabilities,preview_image,LABELS
from core.c5_ai_pipeline import Detector
from core.c5_water_refine import refine_water,detection_guided_seeds
from core.c5_codec_v5 import build_v5_packet
from core.semantic_scene_v2 import wire

def terrain_mask(model,rgb,tta=False):
    a=model.session.run([model.output],{model.name:preprocess(rgb)})[0]
    if tta:
        flipped=model.session.run([model.output],{model.name:preprocess(rgb[:,::-1])})[0]
        a=(a+flipped[:,:,:,::-1])*.5
    mask=decode_probabilities(a,model.confidence)
    h,w=rgb.shape[:2];s=min(1,768/max(h,w))
    return np.asarray(Image.fromarray(mask).resize((max(2,round(w*s)),max(2,round(h*s))),Image.Resampling.NEAREST))

def preview(rgb,mask,path,det,label):
    preview_image(rgb,mask,path,det)
    with Image.open(path) as im: annotated=im.copy()
    d=ImageDraw.Draw(annotated);x=annotated.width//2;d.rectangle((x,0,annotated.width,23),fill="#14232c");d.text((x+8,5),label,fill="white");annotated.save(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True)
    p.add_argument('--model',type=Path,default=MODEL_DIR/'model.onnx')
    p.add_argument('--profile',choices=['default','sar_uav_int8','sar_uav_3class','sar_uav_v3','sar_sahi_fusion'],default='sar_sahi_fusion')
    p.add_argument('--confidence',type=float,default=.6);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--tta',action='store_true',help='Optional horizontal flip soft voting; doubles terrain inference')
    p.add_argument('--seeds',type=Path,help='Explicit operator annotation JSON, same image SHA256 required')
    p.add_argument('--detection-guided',action='store_true',help='Calibrate water from people/boat detections + confident tree/building regions (unverified, no operator input)')
    p.add_argument('--water-radius',type=float,default=2.1);p.add_argument('--water-margin',type=float,default=.25)
    p.add_argument('--budget',type=int,choices=[160,300,600,1200],default=1200)
    p.add_argument('--server',default='http://127.0.0.1:8765/api/scene');p.add_argument('--no-send',action='store_true');p.add_argument('--no-compress',action='store_true',help='Send uncompressed JSON instead of HTTP gzip')
    p.add_argument('--output',type=Path,default=Path('outputs/c5/v5'))
    p.add_argument('--depth-model',type=Path,help='Optional local Depth Anything V2 Small ONNX; saves only local inverse depth preview')
    a=p.parse_args()
    if not 0<=a.confidence<=1 or not 1<=a.threads<=16:p.error('Invalid confidence or threads')
    if not a.model.is_file():p.error('FloodNet ONNX missing; install v4 or the included model.')
    if a.depth_model and not a.depth_model.is_file():p.error('Depth ONNX missing; download separately or omit --depth-model.')
    seed=None
    if a.seeds:
        seed=json.loads(a.seeds.read_text())
        if seed.get('sha256')!=hashlib.sha256(a.image.read_bytes()).hexdigest():p.error('Seed file belongs to a different image. Select the exact image again.')
    with Image.open(a.image) as im:rgb=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
    h,w=rgb.shape[:2];s=min(1,1920/max(h,w))
    if s<1:rgb=np.asarray(Image.fromarray(rgb).resize((round(w*s),round(h*s)),Image.Resampling.BILINEAR))
    a.output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();detector=Detector(a.profile);model=FloodNetTerrain(a.model,a.confidence,a.threads)
    t=time.perf_counter();det=detector.predict(rgb);det_ms=(time.perf_counter()-t)*1000
    t=time.perf_counter();baseline=terrain_mask(model,rgb,a.tta);seg_ms=(time.perf_counter()-t)*1000
    mask=baseline;ref={};kind='floodnet-tta' if a.tta else 'floodnet'
    t=time.perf_counter()
    if seed:
        mask,ref=refine_water(rgb,baseline,seed['water'],seed['nonwater'],radius=a.water_radius,margin=a.water_margin)
        kind='operator-assisted'
    elif a.detection_guided:
        g=detection_guided_seeds(rgb.shape,baseline,det)
        if g is None:print('detection-guided: not enough people/boat/tree/building evidence; keeping automatic FloodNet mask',file=sys.stderr)
        else:
            mask,ref=refine_water(rgb,baseline,g[0],g[1],radius=a.water_radius,margin=a.water_margin);kind='detection-guided';ref['seeds']={'water':len(g[0]),'nonwater':len(g[1])}
    ref_ms=(time.perf_counter()-t)*1000
    t=time.perf_counter();packet,quality,filtered=build_v5_packet(rgb,det,mask,budget=a.budget);enc_ms=(time.perf_counter()-t)*1000
    raw=wire(packet);(a.output/'latest.json').write_bytes(raw)
    gz=gzip.compress(raw,compresslevel=9,mtime=0)
    use_gz=(not a.no_compress) and len(gz)<len(raw)
    wire_body=gz if use_gz else raw
    wire_enc='gzip' if use_gz else 'identity'
    preview(rgb,baseline,a.output/'baseline.png',filtered,'FloodNet automatic (unverified)')
    preview(rgb,mask,a.output/'terrain.png',filtered,kind+' (unverified)')
    from core.c5_codec_v5 import rasterize
    preview(rgb,rasterize(packet,mask.shape),a.output/'reconstructed.png',filtered,'Decoded packet / '+kind)
    stats={'terrain_source':kind,'bytes':len(raw),'wire_bytes':len(wire_body),'wire_encoding':wire_enc,'wire_saving_pct':round((1-len(wire_body)/len(raw))*100,1) if raw else 0.0,'objects':len(packet['o']),'duplicates_removed':len(det)-len(filtered),'omitted':packet['n'],
      'terrain_encoding':'vector' if 'r' in packet else 'grid' if 'g' in packet else 'omitted',
      'grid_size':packet['g'][:2] if 'g'in packet else None,'det_ms':round(det_ms,1),'seg_ms':round(seg_ms,1),'refine_ms':round(ref_ms,1),'encode_ms':round(enc_ms,1),
      'terrain_pixel_pct':{LABELS[i]:round(float((mask==i).mean())*100,2) for i in range(8)},**quality,**ref}
    if a.depth_model:
        from core.c5_depth_v5 import RelativeDepth
        t=time.perf_counter();stats['relative_inverse_depth_preview']=RelativeDepth(a.depth_model,a.threads).save_preview(rgb,a.output/'relative-inverse-depth.png')
        stats['depth_ms']=round((time.perf_counter()-t)*1000,1)
    if not a.no_send:
        hdrs={'Content-Type':'application/json','X-C5-Terrain-Source':kind}
        if use_gz: hdrs['Content-Encoding']='gzip'
        req=urllib.request.Request(a.server,data=wire_body,headers=hdrs,method='POST')
        with urllib.request.urlopen(req,timeout=5) as r:ack=json.load(r)
        if ack.get('receivedBytes')!=len(wire_body) or ack.get('seq')!=packet['s']:raise RuntimeError('Invalid ACK')
        stats['ack_bytes']=ack['receivedBytes']
    stats['total_ms']=round((time.perf_counter()-start)*1000,1)
    (a.output/'stats.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False))
    print(json.dumps(stats,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
