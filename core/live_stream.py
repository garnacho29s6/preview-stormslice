"""Isolated live UAV pipeline. One latest-frame slot, one AI worker, independent viewer.
The phone is a camera; AI/traffic shaping run on the laptop. No RF/GTP-U claim.
"""
from __future__ import annotations
import collections
import json
import logging
import math
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

LOG = logging.getLogger(__name__)
MAX_FRAME = 1024 * 1024
AI_INTERVAL = .18


def now_ms():
    return time.time() * 1000


def finite(value, lo, hi):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and lo <= value <= hi


def clean_gps(data):
    if not isinstance(data, dict) or not finite(data.get('lat'), -90, 90) or not finite(data.get('lon'), -180, 180):
        return None
    if not finite(data.get('accuracy'), 0, 100000):
        return None
    return {**{k: data[k] for k in ('lat', 'lon', 'accuracy')}, 'receivedAt': now_ms(),
            'altitude': data.get('altitude') if finite(data.get('altitude'), -500, 20000) else None,
            'heading': data.get('heading') if finite(data.get('heading'), 0, 360) else None,
            'speed': data.get('speed') if finite(data.get('speed'), 0, 500) else None}


def packet(header, body=b''):
    head = json.dumps(header, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    return struct.pack('>I', len(head)) + head + body


@dataclass(frozen=True)
class Frame:
    seq: int
    jpeg: bytes
    arrived: float
    capture_ms: float | None
    gps: dict | None


class LiveEngine:
    def __init__(self, detector=None):
        self.detector = detector
        self.cv = threading.Condition()
        self.frame = None
        self.result = None
        self.seq = 0
        self.generation = 0
        self.owner = None
        self.gps = None
        self.gps_version = 0
        self.settings = {'fps': 10, 'width': 1280, 'quality': .75, 'gpsInterval': 10}
        self.ack_rtt = None
        self.ingress = collections.deque(maxlen=600)
        self.inference = collections.deque(maxlen=120)
        self.skipped = 0
        self.error = None
        self.worker = None
        self.profile = 'lan'
        self.lab = None
        self.lab_at = None
        self.tracks = {}
        self.track_id = 0
        self.backlog = collections.deque(maxlen=120)
        self.backlog_dropped = 0

    def attach(self, owner):
        with self.cv:
            if self.owner is not None:
                return False
            self.owner = owner
            self.generation += 1
            self.frame = self.result = self.gps = None
            self.gps_version += 1
            self.ingress.clear(); self.inference.clear(); self.tracks.clear(); self.backlog.clear()
            self.skipped = 0; self.error = None; self.ack_rtt = None; self.backlog_dropped = 0
            if self.worker is None:
                self.worker = threading.Thread(target=self._work, daemon=True, name='stormslice-live-ai')
                self.worker.start()
            self.cv.notify_all()
            return True

    def detach(self, owner):
        with self.cv:
            if self.owner == owner:
                self.owner = None
                self.cv.notify_all()

    def configure(self, data):
        with self.cv:
            for k, lo, hi in [('fps', 1, 20), ('width', 320, 1920), ('quality', .2, .95)]:
                if finite(data.get(k), lo, hi): self.settings[k] = data[k]
            if data.get('gpsInterval') in (5, 10, 30, 60): self.settings['gpsInterval'] = data['gpsInterval']
            if finite(data.get('ackRttMs'), 0, 60000): self.ack_rtt = data['ackRttMs']

    def set_gps(self, data):
        with self.cv:
            # Null is an explicit opt-out. Invalid coordinates never erase a valid fix.
            fix = clean_gps(data)
            if data is not None and fix is None: return False
            if fix is None and self.gps is None: return True
            self.gps = fix
            self.gps_version += 1
            return True

    def gps_snapshot(self, expected_generation=None):
        with self.cv:
            if expected_generation is not None and expected_generation != self.generation:
                return None, None, False
            return self.gps_version, self.gps, self.owner is not None

    def ingest(self, raw, captured):
        if not 4 <= len(raw) <= MAX_FRAME or not raw.startswith(b'\xff\xd8'):
            raise ValueError('JPEG không hợp lệ hoặc vượt 1 MiB')
        with self.cv:
            self.seq += 1
            self.frame = Frame(self.seq, raw, time.monotonic(), captured if finite(captured, now_ms()-30000, now_ms()+2000) else None, self.gps)
            self.ingress.append((self.frame.arrived, len(raw)))
            self.cv.notify_all()
            return self.seq

    def set_lab(self, metrics):
        with self.cv:
            self.lab = {k: metrics[k] for k in ('operating_mode','sar_uplink_mbps','e2e_latency_ms','packet_loss_pct')}
            self.lab_at = now_ms()

    def set_profile(self, name):
        if name not in ('lan','lab','good','weak','critical','offline'): raise ValueError('profile')
        with self.cv: self.profile = name

    def network(self):
        with self.cv:
            p, lab = self.profile, self.lab
            caps = {'lan': 20., 'good': 5., 'weak': .46, 'critical': .06, 'offline': 0.}
            if p == 'lab':
                cap = float(lab['sar_uplink_mbps']) if lab else 0.
                if lab and lab['operating_mode'] == 'OFFLINE_STORE_FORWARD': cap = 0.
            else: cap = caps[p]
            return {'profile': p, 'budgetMbps': max(0.,cap), 'lab': lab, 'labAt': self.lab_at,
                    'scope': 'application_payload_budget', 'labReady': lab is not None}

    def snapshot(self):
        with self.cv:
            t = time.monotonic(); recent = [(a,b) for a,b in self.ingress if t-a <= 2]
            ai = [a for a in self.inference if t-a <= 2]
            active = self.owner is not None and self.frame is not None and t-self.frame.arrived < 3
            # Use interval counts only after a full observation window, avoid initial spikes.
            fps = len(recent)/2; bitrate = sum(b for _,b in recent)*8/2/1e6
            return self.frame, self.result, {'active': active, 'connected': self.owner is not None,
                'generation': self.generation, 'gpsReceived': self.gps is not None, 'gpsVersion': self.gps_version, 'sourceFps': round(fps,2), 'sourceMbps': round(bitrate,3),
                'aiFps': round(len(ai)/2,2), 'ackRttMs': self.ack_rtt, 'aiSkipped': self.skipped,
                'settings': dict(self.settings), 'error': self.error, 'network': self.network(),
                'backlogCount': len(self.backlog), 'backlogDropped': self.backlog_dropped}

    def _work(self):
        last = 0
        next_at = 0.
        last_gen = None
        while True:
            with self.cv:
                while self.owner is None or self.frame is None or self.frame.seq == last:
                    self.cv.wait()
                remaining = next_at-time.monotonic()
                if remaining > 0:
                    self.cv.wait(remaining)
                    continue
                f, gen = self.frame, self.generation
                if last and last_gen == gen: self.skipped += max(0,f.seq-last-1)
                last = f.seq; last_gen = gen
            next_at = time.monotonic()+AI_INTERVAL
            try:
                result = self._infer(f)
                with self.cv:
                    if gen != self.generation or self.owner is None: continue
                    result['objects'] = self._track(result['objects'])
                    self.result = result; self.error = None; self.inference.append(time.monotonic())
                    if self.network()['budgetMbps'] <= 0 and result['objects']:
                        if len(self.backlog) == self.backlog.maxlen: self.backlog_dropped += 1
                        self.backlog.append({'seq': f.seq, 'capturedAt': f.capture_ms, 'gps': f.gps,
                                             'objects': result['objects']})
            except Exception as exc:
                LOG.exception('Live inference failed')
                with self.cv:
                    if gen == self.generation: self.error = str(exc)[:250]

    def _infer(self, f):
        from PIL import Image
        import io
        # Reject oversized dimensions before allocating decoded image.
        with Image.open(io.BytesIO(f.jpeg)) as im:
            if im.width*im.height > 1920*1080 or im.width < 1 or im.height < 1:
                raise ValueError('Khung hình vượt 1920×1080 pixels')
        rgb = cv2.imdecode(np.frombuffer(f.jpeg,np.uint8),cv2.IMREAD_COLOR)
        if rgb is None: raise ValueError('Không giải mã được JPEG')
        h,w = rgb.shape[:2]
        if self.detector is None:
            from core.edge_vision_codec import run_yolo11n_onnx, get_active_model_info, get_default_pipeline_profile, get_pipeline_default_model_info
            if not get_active_model_info().get('modelFile'): raise RuntimeError('Không tải được model ONNX')
            # Use the same default profile as the main pipeline (YOLO11s-SAR v4 when installed),
            # not the COCO fallback. Falls back to COCO automatically inside the profile resolver.
            profile = get_default_pipeline_profile()
            get_pipeline_default_model_info()
            detect = lambda image, _p=profile: run_yolo11n_onnx(image, model_profile=_p)
        else: detect = self.detector
        objects, ms = detect(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB))
        found=[]; crops=[]
        for d in sorted(objects,key=lambda a:a['conf'],reverse=True)[:30]:
            if d['class_name'] not in ('person','boat','car','bus','truck'): continue
            x1,y1,x2,y2=map(int,d['bbox']); x1=max(0,x1); y1=max(0,y1); x2=min(w,x2); y2=min(h,y2)
            if x2<=x1 or y2<=y1: continue
            found.append({'class':d['class_name'],'confidence':float(d['conf']),'bbox':[round(x1/w,5),round(y1/h,5),round(x2/w,5),round(y2/h,5)]})
            if len(crops)<8:
                crop=rgb[y1:y2,x1:x2]; scale=min(1.,320/max(crop.shape[:2]));
                if scale<1: crop=cv2.resize(crop,(max(1,int(crop.shape[1]*scale)),max(1,int(crop.shape[0]*scale))),interpolation=cv2.INTER_AREA)
                ok, encoded=cv2.imencode('.webp',crop,[cv2.IMWRITE_WEBP_QUALITY,55])
                if ok: crops.append((len(found)-1,encoded.tobytes()))
        return {'frame':f,'width':w,'height':h,'objects':found,'crops':crops,'ms':ms}

    def _track(self, objects):
        t=time.monotonic(); self.tracks={k:v for k,v in self.tracks.items() if t-v[1]<3}; used=set()
        def iou(a,b):
            x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); inter=x*y
            return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
        for obj in objects:
            candidates=[(iou(obj['bbox'],v[0]['bbox']),k) for k,v in self.tracks.items() if k not in used and v[0]['class']==obj['class']]
            score, ident=max(candidates,default=(0,None))
            if score<.3:
                self.track_id+=1; ident=f'T{self.track_id:05d}'
            obj['id']=ident; used.add(ident); self.tracks[ident]=(obj,t)
        return objects

    def replay(self, after):
        with self.cv: return [x for x in self.backlog if x['seq']>after][:8]


class StreamSelector:
    """Per-viewer token bucket. Counts actual application packet bytes, not TCP overhead."""
    def __init__(self):
        self.tokens=0.; self.last=time.monotonic(); self.sent=0; self.last_ai=0; self.last_full=0; self.last_mode=None; self.last_replay=0
        self.cap=None
        self.last_gps_version = -1
        self._video_ready_streak = 0

    def refill(self, status):
        t=time.monotonic(); cap=status['network']['budgetMbps']; rate=cap*1e6/8*.85
        if cap != self.cap: self.tokens=0.; self.cap=cap; self.last=t; self._video_ready_streak=0
        self.tokens=min(max(0.,rate*0.8),self.tokens+max(0,t-self.last)*rate); self.last=t
        return t, cap, rate

    def choose_gps(self, version, gps, connected, status):
        """GPS is its own budgeted packet; never repeat it in image frames."""
        _, cap, _ = self.refill(status)
        if version is None or cap <= 0 or version == self.last_gps_version: return None
        # No need to send a null initial packet to a new viewer.
        if self.last_gps_version == -1 and gps is None:
            self.last_gps_version = version
            return None
        data = packet({'kind':'gps','version':version,'gps':gps})
        if len(data) > self.tokens: return None
        self.tokens -= len(data)
        self.last_gps_version = version
        return data

    def choose(self, frame, result, status):
        t, cap, rate = self.refill(status)
        if not status['active'] or not frame or cap<=0: return None
        wanted=max(1,status['settings']['fps']); full_cost=max(len(frame.jpeg)*wanted*8/1e6,status['sourceMbps'])
        # Use bandwidth budget and observed transport RTT; never assume 5G metrics are measured LAN.
        want_full=cap>=max(.5,full_cost*1.3) and (status['ackRttMs'] is None or status['ackRttMs']<350)
        # Hysteresis: downgrade immediately, require 2 stable frames before upgrading back to full VIDEO.
        if want_full:
            if self.last_mode in (None, 'VIDEO') or self._video_ready_streak >= 1:
                full = True; self._video_ready_streak = 0
            else:
                full = False; self._video_ready_streak += 1
        else:
            full = False; self._video_ready_streak = 0
        fresh=result is not None and t-result['frame'].arrived<2.0
        mode='VIDEO' if full else ('ROI' if cap>=.12 and fresh and result['crops'] else 'METADATA')
        if mode!='VIDEO' and not fresh: return None
        mime=None; saved_bytes=0
        if mode=='VIDEO':
            if frame.seq==self.last_full and self.last_mode==mode: return None
            f=frame; objects=result['objects'] if fresh and abs(frame.arrived-result['frame'].arrived)<.35 else []
            parts=[]; w=h=None
            # On constrained (non-LAN) links, transcode full real frame to WebP if it saves bytes.
            if status['network'].get('profile') != 'lan' and cap < 15.0:
                from core.adaptive_transmitter import transcode_jpeg_to_webp_if_smaller
                q = 80 if cap >= 2.0 else 65
                max_w = 0 if cap >= 2.0 else 768
                body, mime = transcode_jpeg_to_webp_if_smaller(f.jpeg, quality=q, max_width=max_w)
                saved_bytes = max(0, len(f.jpeg) - len(body))
            else:
                body = f.jpeg; mime = 'image/jpeg'
        else:
            f=result['frame']; objects=result['objects']; w=result['width']; h=result['height']
            if f.seq==self.last_ai and self.last_mode==mode: return None
            parts=[]; body=b''
            if mode=='ROI':
                # Fit crops into a 2-4 FPS payload budget; downgrade gracefully if necessary.
                crop_budget=max(0.,rate*.6-1800)
                for ix,data in result['crops']:
                    if len(body)+len(data)>crop_budget: continue
                    parts.append({'index':ix,'offset':len(body),'length':len(data)}); body+=data
                if not parts: mode='METADATA'
        header={'kind':'frame','mode':mode,'seq':f.seq,'objects':objects,'regions':parts,
                'width':w,'height':h,'mime':mime,'savedBytes':saved_bytes,
                'aiMs':result['ms'] if fresh else None,
                'aiSeq':result['frame'].seq if fresh else None,
                'captureMs':f.capture_ms,'serverAgeMs':round((t-f.arrived)*1000,1)}
        data=packet(header,body)
        if mode!='VIDEO' and f.seq==self.last_ai and self.last_mode==mode: return None
        if len(data)>self.tokens: return None
        self.tokens-=len(data); self.last_mode=mode; self.sent+=1
        if mode=='VIDEO': self.last_full=f.seq
        else: self.last_ai=f.seq
        return data
