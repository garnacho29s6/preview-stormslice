"""Live regression tests. Synthetic images + deterministic detector; no real-model claims."""
import json
import struct
import time
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from app import live_routes
from core.live_stream import LiveEngine, StreamSelector, clean_gps, now_ms, Frame


def fake_detector(rgb):
    h,w=rgb.shape[:2]
    return [{'class_name':'person','conf':.92,'bbox':[w//4,h//4,w//2,h//2]}],12.3


def jpeg():
    a=np.zeros((360,640,3),np.uint8); a[90:180,160:320]=[220,160,40]
    return cv2.imencode('.jpg',a)[1].tobytes()


def header(raw):
    n=struct.unpack('>I',raw[:4])[0]; return json.loads(raw[4:4+n]),raw[4+n:]


def test_gps_validation():
    assert clean_gps({'lat':21.,'lon':105.,'accuracy':8})['lat']==21.
    assert clean_gps({'lat':91.,'lon':105.,'accuracy':8}) is None
    assert clean_gps({'lat':float('nan'),'lon':105.,'accuracy':8}) is None


def test_selector_budget_and_modes():
    e=LiveEngine(fake_detector); f=Frame(1,jpeg(),time.monotonic(),now_ms(),None); r=e._infer(f); r['objects'][0]['id']='T1'
    for profile,expected in [('lan','VIDEO'),('weak','ROI'),('critical','METADATA'),('offline',None)]:
        e.set_profile(profile); s={'active':True,'network':e.network(),'settings':{'fps':10},'sourceMbps':1.2,'ackRttMs':10}
        selector=StreamSelector(); selector.choose(f,r,s); selector.last-=1
        data=selector.choose(f,r,s)
        if expected is None: assert data is None; continue
        h,body=header(data); assert h['mode']==expected
        assert len(data)<=s['network']['budgetMbps']*1e6/8*.85*.8
        if expected=='VIDEO': assert body==f.jpeg
        if expected=='ROI': assert h['regions'] and body.startswith(b'RIFF')
        if expected=='METADATA': assert not body
        assert selector.choose(f,r,s) is None


def test_live_websocket_flow(monkeypatch):
    engine=LiveEngine(fake_detector); monkeypatch.setattr(live_routes,'engine',engine)
    app=FastAPI(); app.include_router(live_routes.router)
    with TestClient(app) as client:
        assert client.get('/uav').status_code==200
        assert client.get('/command').status_code==200
        assert client.post('/api/live/profile',json={'profile':'invalid'}).status_code==400
        with client.websocket_connect('/ws/live/uav') as uav:
            assert uav.receive_json()['type']=='ready'
            uav.send_json({'type':'gps','gps':{'lat':21.,'lon':105.,'accuracy':8}})
            uav.send_bytes(struct.pack('>Id',42,now_ms())+jpeg())
            ack=uav.receive_json(); assert ack['clientSeq']==42
            until=time.monotonic()+3
            while engine.snapshot()[1] is None and time.monotonic()<until: time.sleep(.02)
            assert engine.snapshot()[1]['objects'][0]['class']=='person'
            with client.websocket_connect('/ws/live/view') as view:
                status=view.receive_json(); assert status['type']=='status'
                for _ in range(10):
                    msg=view.receive()
                    if 'bytes' in msg:
                        h,b=header(msg['bytes']);
                        if h['kind']!='frame': continue
                        assert 'gps' not in h; assert h['mode']=='VIDEO'; assert b.startswith(b'\xff\xd8'); break
                else: raise AssertionError('no video packet')
                assert client.post('/api/live/profile',json={'profile':'offline'}).status_code==200
                uav.send_bytes(struct.pack('>Id',43,now_ms())+jpeg()); assert uav.receive_json()['type']=='ack'
                until=time.monotonic()+3
                while not engine.snapshot()[2]['backlogCount'] and time.monotonic()<until: time.sleep(.02)
                assert engine.snapshot()[2]['backlogCount']>=1
                assert client.post('/api/live/profile',json={'profile':'critical'}).status_code==200
                uav.send_bytes(struct.pack('>Id',44,now_ms())+jpeg()); assert uav.receive_json()['type']=='ack'
                for _ in range(20):
                    msg=view.receive()
                    if 'bytes' in msg:
                        h,b=header(msg['bytes'])
                        if h.get('mode')=='METADATA': assert not b; break
                else: raise AssertionError('no metadata packet')


def test_latest_frame_slot_drops_old_frames():
    import threading
    started=threading.Event(); release=threading.Event()
    def slow(rgb):
        started.set(); release.wait(2); return fake_detector(rgb)
    e=LiveEngine(slow); assert e.attach('phone')
    try:
        e.ingest(jpeg(),now_ms()); assert started.wait(1)
        for _ in range(8): last=e.ingest(jpeg(),now_ms())
        release.set(); until=time.monotonic()+3
        while time.monotonic()<until:
            _,r,s=e.snapshot()
            if r and r['frame'].seq==last: break
            time.sleep(.02)
        assert r['frame'].seq==last and s['aiSkipped']>=7
    finally: release.set();e.detach('phone')


def test_gps_separate_packet_and_outage():
    e=LiveEngine(fake_detector); assert e.attach('phone')
    try:
        e.configure({'gpsInterval':30}); assert e.snapshot()[2]['settings']['gpsInterval']==30
        e.set_gps({'lat':21.,'lon':105.,'accuracy':8}); version,gps,connected=e.gps_snapshot()
        s=e.snapshot()[2]; sel=StreamSelector(); sel.choose_gps(version,gps,connected,s); sel.last-=1
        h,b=header(sel.choose_gps(version,gps,connected,s)); assert h['kind']=='gps' and h['gps']['lat']==21. and not b
        assert sel.choose_gps(version,gps,connected,s) is None
        e.set_gps({'lat':22.,'lon':105.,'accuracy':6}); e.set_profile('offline')
        s=e.snapshot()[2]; assert sel.choose_gps(*e.gps_snapshot(),s) is None
        e.set_profile('critical'); s=e.snapshot()[2]; sel.choose_gps(*e.gps_snapshot(),s); sel.last-=1
        h,b=header(sel.choose_gps(*e.gps_snapshot(),s)); assert h['gps']['lat']==22.
        e.set_gps(None); h,b=header(sel.choose_gps(*e.gps_snapshot(),s)); assert h['gps'] is None
    finally: e.detach('phone')


def test_gps_websocket_independent_of_camera(monkeypatch):
    engine=LiveEngine(fake_detector); monkeypatch.setattr(live_routes,'engine',engine)
    app=FastAPI(); app.include_router(live_routes.router)
    with TestClient(app) as client:
        with client.websocket_connect('/ws/live/uav') as uav:
            assert uav.receive_json()['type']=='ready'
            uav.send_json({'type':'settings','gpsInterval':60})
            uav.send_json({'type':'gps','gps':{'lat':21.,'lon':105.,'accuracy':8}})
            with client.websocket_connect('/ws/live/view') as view:
                assert view.receive_json()['type']=='status'
                for _ in range(8):
                    msg=view.receive()
                    if 'bytes' in msg:
                        h,b=header(msg['bytes']); assert h['kind']=='gps' and h['gps']['lat']==21. and not b
                        break
                else: raise AssertionError('GPS not delivered without JPEG')
                assert engine.snapshot()[0] is None
                uav.send_json({'type':'gps','gps':None})
                for _ in range(8):
                    msg=view.receive()
                    if 'bytes' in msg:
                        h,b=header(msg['bytes']); assert h['kind']=='gps' and h['gps'] is None
                        break
                else: raise AssertionError('GPS not cleared')


def test_gps_ack_and_status_without_video(monkeypatch):
    e=LiveEngine(fake_detector); monkeypatch.setattr(live_routes,'engine',e)
    app=FastAPI(); app.include_router(live_routes.router)
    with TestClient(app) as client:
        assert client.get('/command').headers['cache-control']=='no-store'
        assert '/command-v4.css' in client.get('/command').text
        assert '/uav-v4.js' in client.get('/uav').text
        with client.websocket_connect('/ws/live/uav') as phone:
            assert phone.receive_json()['type']=='ready'
            phone.send_json({'type':'gps','gps':{'lat':21.01,'lon':105.8,'accuracy':12},'ack':True,'requestId':1})
            ack=phone.receive_json(); assert ack['type']=='gps_ack' and ack['accepted'] and ack['requestId']==1
            with client.websocket_connect('/ws/live/view') as viewer:
                state=viewer.receive_json(); assert state['gpsReceived'] and state['connected'] and not state['active']
                for _ in range(8):
                    msg=viewer.receive()
                    if 'bytes' in msg:
                        h,b=header(msg['bytes']); assert h['kind']=='gps' and h['gps']['lat']==21.01; break
                else: raise AssertionError('GPS only packet missing')
                phone.send_json({'type':'gps','gps':{'lat':999,'lon':105.8,'accuracy':12},'ack':True,'requestId':2})
                assert not phone.receive_json()['accepted']; assert e.gps_snapshot()[1]['lat']==21.01
                phone.send_json({'type':'gps','gps':None,'ack':True,'requestId':3})
                assert phone.receive_json()['accepted']
                for _ in range(8):
                    msg=viewer.receive()
                    if 'bytes' in msg:
                        h,b=header(msg['bytes']); assert h['kind']=='gps' and h['gps'] is None; break
                else: raise AssertionError('GPS off missing')


def test_latest_fix_can_be_delivered_after_disconnect():
    e=LiveEngine(fake_detector); e.attach('phone'); e.set_gps({'lat':21.,'lon':105.,'accuracy':8}); e.detach('phone')
    s=e.snapshot()[2]; sel=StreamSelector(); sel.choose_gps(*e.gps_snapshot(),s); sel.last-=1
    h,_=header(sel.choose_gps(*e.gps_snapshot(),s)); assert h['gps']['lat']==21.
    assert not s['connected']
    assert e.gps_snapshot(s['generation']+1)==(None,None,False)
