import json
from copy import deepcopy
import pytest
from core.semantic_scene_v2 import encode, validate, wire, from_mask, from_legacy
from scripts.c5_sample import sample
from scripts.c5_scene_lab import app
from fastapi.testclient import TestClient

@pytest.mark.parametrize('budget',[1200,600,300,160])
def test_budget(budget):
    p=sample(budget)
    assert len(wire(p))<=budget
    assert len(p['o'])+p['n']==5
    assert validate(p)==p
    assert not ({'image','frameDataUrl','thm'} & p.keys())

def test_budget_priority():
    p=sample(160)
    assert all(o[1] in (1,2) for o in p['o'])
    assert p['n']==2 and 'r' not in p and 'z' not in p

def test_unknown_mask_is_not_water():
    import numpy as np
    r,g=from_mask(np.zeros((32,48),dtype='uint8'))
    assert not r and set(g[0][2])=={'0'}

def test_mask_vectors():
    import numpy as np
    m=np.ones((80,100),dtype='uint8');m[:,50:]=3
    r,g=from_mask(m)
    assert {x[0] for x in r}=={1,3}
    assert len(g[0][2])==32*18

def test_legacy_ignores_hsv_and_height():
    p=from_legacy({'v':'SS-TXT-1','seq':1,'ts':3,'ter':'W'*144,'thm':'z'*144,'obj':[['a','P',0.1,0.1,0.2,0.2,95,'C',21,105]]})
    assert p['o'][0][-1]==0 and 'r' not in p and 'g' not in p and 'z' not in p

@pytest.mark.parametrize('change',[lambda p:p.update(image='abc'),lambda p:p['o'][0].__setitem__(2,-1),lambda p:p['o'].append(p['o'][0]),lambda p:p.update(z=[2,2,'xxx']),lambda p:p.update(g=[2,2,'1111'])])
def test_invalid(change):
    p=deepcopy(sample());change(p)
    with pytest.raises(ValueError):validate(p)

def test_receiver():
    c=TestClient(app);p=sample();raw=wire(p)
    r=c.post('/api/scene',content=raw)
    assert r.status_code==200 and r.json()['receivedBytes']==len(raw)
    assert c.get('/api/scene').json()['packet']==p
    assert c.post('/api/scene',content=b'x'*1201).status_code==413
    assert c.post('/api/scene',content=b'{bad json').status_code==422
    assert c.get('/api/scene').json()['packet']==p
    assert c.get('/').status_code==200

@pytest.mark.parametrize('budget',[1200,600,300,160])
def test_water_status_preserved(budget):
    p=sample(budget)
    assert len(wire(p))<=budget
    assert any(o[0]==2 and o[8]==4 for o in p['o'])
    assert all(len(o)==9 for o in p['o'] if o[1]==1)
    if budget==160: assert 'd' not in p
    else: assert p['d'][3]==3

def test_old_object_compatible_unknown():
    p=encode(seq=0,timestamp_ms=0,image_size=(1280,720),objects=[[1,1,0,0,20,30,80,0]])
    assert validate(p)==p and len(p['o'][0])==8 and 'd' not in p

@pytest.mark.parametrize('change',[
    lambda p:p['o'][0].__setitem__(8,6),
    lambda p:next(o for o in p['o'] if o[1]==2).append(3),
    lambda p:p.update(d=[2,2,'012',3]),
    lambda p:p.update(d=[2,2,'019?',3]),
    lambda p:p.update(d=[2,2,'012?',0]),
])
def test_invalid_flood_data(change):
    p=deepcopy(sample());change(p)
    with pytest.raises(ValueError):validate(p)

def test_water_contact_cue_never_fabricates_depth():
    import numpy as np
    from core.semantic_scene_v2 import infer_water_contact
    bbox=[250,250,160,400]
    assert infer_water_contact(np.ones((100,100),dtype='uint8'),bbox)==2
    assert infer_water_contact(np.full((100,100),7,dtype='uint8'),bbox)==0
    assert infer_water_contact(np.full((100,100),3,dtype='uint8'),bbox)==0
    assert infer_water_contact(np.full((100,100),3,dtype='uint8'),bbox,feet_visible=True)==1
    assert infer_water_contact(np.zeros((100,100),dtype='uint8'),bbox)==0
    assert infer_water_contact(np.ones((100,100),dtype='uint8'),[100,100,1,1])==0
