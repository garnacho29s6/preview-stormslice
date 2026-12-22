"""Separate edge process; sends only SS-TXT-2 JSON to the scene receiver."""
from pathlib import Path
import argparse, json, sys, time, urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image, ImageOps
from core.c5_ai_pipeline import Detector,build_packet,codec_metrics
from core.c5_floodnet import FloodNetTerrain,MODEL_DIR,preview_image,LABELS
from core.semantic_scene_v2 import wire


def main():
    ap=argparse.ArgumentParser(); src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--image',type=Path); src.add_argument('--video',type=Path); src.add_argument('--camera',type=int)
    ap.add_argument('--terrain-confidence',type=float,default=.60); ap.add_argument('--preview',type=Path,default=Path('outputs/c5/floodnet-preview.png')); ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--model',type=Path,default=MODEL_DIR/'model.onnx'); ap.add_argument('--objects-only',action='store_true',help='Explicitly skip terrain model; no fake terrain')
    ap.add_argument('--profile',choices=['default','sar_uav_int8','sar_uav_3class','sar_uav_v3'],default='sar_uav_int8')
    ap.add_argument('--budget',type=int,choices=[160,300,600,1200],default=1200); ap.add_argument('--fps',type=float,default=1)
    ap.add_argument('--server',default='http://127.0.0.1:8765/api/scene'); ap.add_argument('--no-send',action='store_true'); ap.add_argument('--out',type=Path,default=Path('outputs/c5/latest.json')); ap.add_argument('--max-frames',type=int,default=0)
    a=ap.parse_args();
    if not 0<a.fps<=5 or a.max_frames<0: ap.error('fps must be >0 and <=5; max-frames >=0')
    if not a.objects_only and not a.model.is_file(): ap.error('FloodNet model missing. Extract the complete patch or use --objects-only.')
    if not 0<=a.terrain_confidence<=1 or not 1<=a.threads<=16: ap.error("Invalid terrain confidence or threads")
    terrain=None if a.objects_only else FloodNetTerrain(a.model,a.terrain_confidence,a.threads); detector=Detector(a.profile)
    print('Detector:',detector.info,flush=True); print('Terrain:',a.model if terrain else 'disabled (objects only)',flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    cap=None
    def frames():
        nonlocal cap
        if a.image:
            with Image.open(a.image) as im: yield np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
            return
        from core.video_io import open_video
        cap=open_video(str(a.video) if a.video else a.camera)
        if not cap.isOpened(): raise RuntimeError('Cannot open capture')
        source_fps=cap.get(cv2.CAP_PROP_FPS) or 25
        stride=max(1,round(source_fps/a.fps)) if a.video else 1
        while True:
            ok,bgr=cap.read()
            if not ok: break
            yield cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            for _ in range(stride-1):
                if not cap.grab(): return
    try:
        for seq,rgb in enumerate(frames(),1):
            started=time.perf_counter(); h,w=rgb.shape[:2]; scale=min(1,1920/max(h,w))
            if scale<1: rgb=cv2.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
            t=time.perf_counter(); det=detector.predict(rgb); dms=(time.perf_counter()-t)*1000
            t=time.perf_counter(); mask=terrain.predict(rgb) if terrain else None; sms=(time.perf_counter()-t)*1000
            t=time.perf_counter(); p=build_packet(rgb,det,mask,seq=seq,budget=a.budget); raw=wire(p); ems=(time.perf_counter()-t)*1000
            a.out.write_bytes(raw); stats={'frame':seq,'bytes':len(raw),'objects':len(p['o']),'omitted':p['n'],'det_ms':round(dms,1),'seg_ms':round(sms,1),'encode_ms':round(ems,1)}
            if mask is not None:
                stats.update(codec_metrics(mask,p))
                stats['terrain_encoding']='polygon' if 'r' in p else ('grid' if 'g' in p else 'omitted')
                stats['terrain_pixel_pct']={LABELS[i]:round(float((mask==i).mean())*100,1) for i in range(8)}
                preview_image(rgb,mask,a.preview,det)
            if not a.no_send:
                req=urllib.request.Request(a.server,data=raw,headers={'Content-Type':'application/json'},method='POST')
                try:
                    with urllib.request.urlopen(req,timeout=3) as r: ack=json.load(r)
                    if ack.get('receivedBytes')!=len(raw) or ack.get('seq')!=seq: raise RuntimeError('Receiver ACK mismatch')
                    stats['ack_bytes']=ack['receivedBytes']
                except Exception as exc: stats['send_error']=str(exc)
            print(json.dumps(stats,ensure_ascii=False),flush=True)
            if a.max_frames and seq>=a.max_frames: break
            if not a.image: time.sleep(max(0,1/a.fps-(time.perf_counter()-started)))
    finally:
        if cap is not None: cap.release()
if __name__=='__main__': main()
