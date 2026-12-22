import json
import numpy as np
import pytest
from core.c5_ai_pipeline import decode_logits,build_packet,codec_metrics,preprocess
from core.semantic_scene_v2 import validate,wire

def test_mapping_pool_not_flood_and_uncertain():
    a=np.full((1,10,2,10),-10.,np.float32)
    for i in range(10): a[0,i,0,i]=10
    a[:,:,1,:]=0
    m=decode_logits(a)
    assert m[0].tolist()==[0,7,2,6,3,1,4,0,0,5]
    assert not m[1].any()

def test_preprocess():
    a=preprocess(np.zeros((10,20,3),np.uint8),256)
    assert a.shape==(1,3,256,256) and a.dtype==np.float32

def test_real_detection_adapter_no_fake_depth():
    rgb=np.zeros((100,200,3),np.uint8); mask=np.ones((100,200),np.uint8)
    det=[{'class_name':'person','conf':.91,'bbox':[40,20,65,65]}]
    p=build_packet(rgb,det,mask,timestamp_ms=1)
    assert p['o'][0][8]==2 and p['o'][0][7]==0 and 'd' not in p and 'z' not in p
    for b in (160,300,600,1200):
        p=build_packet(rgb,det,mask,budget=b,timestamp_ms=1)
        assert len(wire(p))<=b and p['o'][0][8]==2
        validate(p,b)
        assert 'codec_miou' in codec_metrics(mask,p)

def test_boat_and_missing_mask_unknown():
    rgb=np.zeros((100,200,3),np.uint8); mask=np.ones((100,200),np.uint8)
    d=[{'class_name':'person','conf':.9,'bbox':[40,20,65,65]},{'class_name':'boat','conf':.9,'bbox':[30,45,100,80]}]
    assert next(o for o in build_packet(rgb,d,mask)['o'] if o[1]==1)[8]==0
    p=build_packet(rgb,d,None)
    assert 'r' not in p and 'g' not in p and next(o for o in p['o'] if o[1]==1)[8]==0

def test_empty_scene_no_synthetic_detections():
    p=build_packet(np.zeros((50,50,3),np.uint8),[],None)
    assert p['o']==[] and p['n']==0

def test_receiver_actual_bytes():
    from fastapi.testclient import TestClient
    from scripts.c5_scene_lab import app
    p=build_packet(np.zeros((50,50,3),np.uint8),[],None)
    with TestClient(app) as c:
        r=c.post('/api/scene',content=wire(p)); assert r.status_code==200 and r.json()['receivedBytes']==len(wire(p))
        assert c.get('/api/scene').json()['packet']==p
