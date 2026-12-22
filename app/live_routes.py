"""Live endpoints are isolated from the original benchmark and CAMARA APIs."""
from __future__ import annotations
import asyncio
import json
import struct
import time
import uuid
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel
from core.live_stream import LiveEngine, StreamSelector, now_ms, packet, MAX_FRAME

router = APIRouter()
engine = LiveEngine()
WEB = Path(__file__).resolve().parents[1] / 'web'

async def accept_local(ws):
    origin=ws.headers.get('origin')
    if origin and urlsplit(origin).netloc.lower()!=ws.headers.get('host','').lower():
        await ws.close(code=1008); return False
    await ws.accept(); return True

@router.get('/uav', include_in_schema=False)
def uav(): return FileResponse(WEB/'uav.html',headers={'Cache-Control':'no-store'})

@router.get('/command', include_in_schema=False)
def command(): return FileResponse(WEB/'command.html',headers={'Cache-Control':'no-store'})

@router.get('/lab', include_in_schema=False)
def lab(): return FileResponse(WEB/'index.html')

@router.get('/api/live/status')
def status(): return engine.snapshot()[2]

class Profile(BaseModel):
    profile: str

@router.post('/api/live/profile')
def profile(req: Profile):
    try: engine.set_profile(req.profile)
    except ValueError: raise HTTPException(400,'Unknown network profile')
    return engine.network()

@router.websocket('/ws/live/uav')
async def uav_stream(ws: WebSocket):
    if not await accept_local(ws): return
    ident=uuid.uuid4().hex
    if not engine.attach(ident):
        await ws.send_json({'type':'error','message':'Đã có một UAV kết nối. Dừng thiết bị trước.'})
        await ws.close(code=1008); return
    try:
        await ws.send_json({'type':'ready'})
        while True:
            msg=await ws.receive()
            if msg['type']=='websocket.disconnect': break
            raw=msg.get('bytes')
            if raw is not None:
                if not 12<len(raw)<=MAX_FRAME+12:
                    await ws.send_json({'type':'error','message':'Frame quá lớn hoặc không hợp lệ'}); continue
                client_seq,captured=struct.unpack('>Id',raw[:12])
                try: seq=engine.ingest(raw[12:],captured)
                except ValueError as e:
                    await ws.send_json({'type':'error','message':str(e)}); continue
                await ws.send_json({'type':'ack','clientSeq':client_seq,'seq':seq,'bytes':len(raw)-12})
            elif msg.get('text'):
                if len(msg['text'])>4096: continue
                try: data=json.loads(msg['text'])
                except ValueError: continue
                if not isinstance(data,dict): continue
                kind=data.get('type')
                if kind=='gps':
                    accepted=engine.set_gps(data.get('gps'))
                    if data.get('ack') is True:
                        await ws.send_json({'type':'gps_ack','accepted':accepted,'version':engine.gps_snapshot()[0],'requestId':data.get('requestId')})
                elif kind=='settings': engine.configure(data)
                elif kind=='ping': await ws.send_json({'type':'pong','clientMs':data.get('clientMs'),'serverMs':now_ms()})
    except (WebSocketDisconnect,RuntimeError): pass
    finally: engine.detach(ident)

@router.websocket('/ws/live/view')
async def viewer(ws: WebSocket):
    if not await accept_local(ws): return
    selector=StreamSelector(); samples=deque(maxlen=600); last_status=0.; last_replay=0.; generation=None
    try:
        while True:
            f,r,s=engine.snapshot(); t=time.monotonic()
            if s['generation']!=generation:
                generation=s['generation']; selector=StreamSelector(); samples.clear(); last_replay=0.; last_status=0.
                await asyncio.wait_for(ws.send_json({'type':'status',**s,'outputFps':0.,'outputMbps':0.,'mode':'WAITING','controlPlane':'LAN diagnostic; not included in simulated payload budget'}),timeout=1.0)
                last_status=t
            # Drain a small batch of saved metadata after a simulated outage; count in same byte budget.
            # Position telemetry is independent of image/AI cadence and uses the same
            # simulated byte budget. No new positions are delivered during an outage.
            gps_data=selector.choose_gps(*engine.gps_snapshot(generation),s)
            if gps_data:
                await asyncio.wait_for(ws.send_bytes(gps_data),timeout=1.0)
                samples.append((time.monotonic(),len(gps_data),False))
            data=selector.choose(f,r,s)
            if data:
                await asyncio.wait_for(ws.send_bytes(data),timeout=1.0); samples.append((time.monotonic(),len(data),True))
            if s['active'] and s['network']['budgetMbps']>0 and t-last_replay>1:
                batch=engine.replay(selector.last_replay)
                if batch:
                    replay=packet({'kind':'replay','events':batch})
                    if len(replay)<=selector.tokens:
                        selector.tokens-=len(replay); await asyncio.wait_for(ws.send_bytes(replay),timeout=1.0)
                        samples.append((time.monotonic(),len(replay),False)); selector.last_replay=batch[-1]['seq']; last_replay=t
            if t-last_status>=.5:
                recent=[(a,b,is_frame) for a,b,is_frame in samples if t-a<=2]
                s.update({'outputFps':round(sum(1 for a,b,is_frame in recent if is_frame)/2,2), 'outputMbps':round(sum(b for a,b,is_frame in recent)*8/2/1e6,3),
                          'mode':('OFFLINE' if s['network']['budgetMbps']<=0 else (selector.last_mode or 'WAITING')) if s['active'] else 'WAITING',
                          'controlPlane':'LAN diagnostic; not included in simulated payload budget'})
                await asyncio.wait_for(ws.send_json({'type':'status',**s}),timeout=1.0); last_status=t
            try:
                msg=await asyncio.wait_for(ws.receive(),timeout=.035)
                if msg['type']=='websocket.disconnect': break
                if msg.get('text') and len(msg['text'])<1024:
                    try: q=json.loads(msg['text'])
                    except ValueError: continue
                    if isinstance(q,dict) and q.get('type')=='ping':
                        await ws.send_json({'type':'pong','clientMs':q.get('clientMs'),'serverMs':now_ms()})
            except asyncio.TimeoutError: pass
    except (WebSocketDisconnect,RuntimeError,asyncio.TimeoutError): pass
    finally:
        try: await ws.close()
        except RuntimeError: pass

@router.websocket('/ws/live/source')
async def source(ws: WebSocket):
    # Optional, separate diagnostic feed; does not consume the simulated output budget.
    if not await accept_local(ws): return
    last=0
    try:
        while True:
            f,_,s=engine.snapshot()
            if f and s['active'] and f.seq!=last:
                await asyncio.wait_for(ws.send_bytes(f.jpeg),timeout=1); last=f.seq
            try:
                msg=await asyncio.wait_for(ws.receive(),timeout=.08)
                if msg['type']=='websocket.disconnect': break
            except asyncio.TimeoutError: pass
    except (WebSocketDisconnect,RuntimeError,asyncio.TimeoutError): pass
    finally:
        try: await ws.close()
        except RuntimeError: pass
