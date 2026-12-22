import numpy as np
from core.c5_codec_v5 import build_v5_packet, encode_adaptive, rasterize, deduplicate
from core.c5_water_refine import refine_water
from core.semantic_scene_v2 import validate,wire,encode

def test_budgets_and_water():
    m=np.ones((72,128),np.uint8);m[:,:45]=4;m[15:25,60:75]=2
    rgb=np.zeros((72,128,3),np.uint8)
    d=[{'class_name':'person','bbox':[55,30,65,55],'conf':.9}]
    for b in (160,300,600,1200):
        p,mq,_=build_v5_packet(rgb,d,m,budget=b,timestamp_ms=1)
        validate(p,b);assert len(wire(p))<=b
        assert p['o'][0][8]==2
        assert not ('r' in p and 'g' in p)
    assert 'r' in p or 'g' in p

def test_vector_simple():
    y,x=np.indices((64,64));m=np.where(x<y*.7+64*.13,1,2).astype(np.uint8)
    p=encode(seq=1,timestamp_ms=1,image_size=(64,64),objects=[],budget=300)
    p,q=encode_adaptive(p,m,300);assert 'r' in p;assert q['pixel_agreement']>.93

def test_duplicate():
    a={'class_name':'person','bbox':[0,0,10,20],'conf':.8};b={**a,'conf':.6};c={**a,'bbox':[10,0,20,20]}
    assert deduplicate([a,b,c])==[a,c]

def test_seeded():
    rgb=np.zeros((80,100,3),np.uint8);rgb[:,:50]=[190,156,99];rgb[:,50:]=[30,120,50]
    m=np.full((80,100),4,np.uint8)
    out,stats=refine_water(rgb,m,[(.2,.5)],[(.8,.5)])
    assert (out[15:65,5:40]==1).mean()>.95
    assert (out[:,60:]==4).mean()>.95
    assert stats['added_water_pixels']>0


def test_person_contact_dry_wet_and_unknown():
    from core.semantic_scene_v2 import infer_water_contact
    rgb=np.zeros((200,200,3),np.uint8);det=[{'class_name':'person','bbox':[90,60,110,120],'conf':.9}]
    dry=np.full((200,200),3,np.uint8);wet=np.ones((200,200),np.uint8);flooded_road=np.full((200,200),6,np.uint8)
    assert build_v5_packet(rgb,det,dry,budget=1200,timestamp_ms=1)[0]['o'][0][8]==1       # feet visible, dry road
    assert build_v5_packet(rgb,det,wet,budget=1200,timestamp_ms=1)[0]['o'][0][8]==2
    assert build_v5_packet(rgb,det,flooded_road,budget=1200,timestamp_ms=1)[0]['o'][0][8]==2
    cut=[{'class_name':'person','bbox':[90,150,110,200],'conf':.9}]                          # box cut by image bottom
    assert build_v5_packet(rgb,cut,dry,budget=1200,timestamp_ms=1)[0]['o'][0][8]==0
    mixed=dry.copy();mixed[:,95:105]=1;assert infer_water_contact(mixed,[400,300,100,300],feet_visible=True)!=1

def test_detection_guided_seeds_need_evidence_and_find_water():
    from core.c5_water_refine import detection_guided_seeds
    m=np.full((120,160),5,np.uint8);m[:,:50]=4;m[:,110:]=2
    people=[{'class_name':'person','bbox':[70,40,76,60]},{'class_name':'person','bbox':[90,70,96,90]}]
    g=detection_guided_seeds((120,160,3),m,people)
    assert g is not None and len(g[0])>=2 and len(g[1])>=2
    assert detection_guided_seeds((120,160,3),m,[]) is None
    rgb=np.zeros((120,160,3),np.uint8);rgb[:,50:110]=[190,156,99];rgb[:,:50]=[30,120,50];rgb[:,110:]=[150,60,50]
    out,st=refine_water(rgb,m,g[0],g[1]);assert (out[:,60:100]==1).mean()>.9

def test_video_io_fallback_reads_demo_video():
    from pathlib import Path
    from core.video_io import open_video
    p=Path(__file__).resolve().parents[1]/'assets/scenes/flood_uav_demo.mp4'
    cap=open_video(str(p));assert cap.isOpened()
    ok,frame=cap.read();assert ok and frame.ndim==3 and frame.shape[2]==3
    cap.set(2,10);ok,_=cap.read();assert ok;cap.release()


def test_c5_gzip_wire_transport_and_bomb_guard():
    import gzip
    from pathlib import Path
    from fastapi.testclient import TestClient
    from app.main import app
    raw=(Path(__file__).resolve().parents[1]/'docs/c5-v5-example-packet.json').read_bytes()
    gz=gzip.compress(raw,compresslevel=9,mtime=0)
    assert len(gz)<len(raw)*.5
    with TestClient(app) as c:
        r=c.post('/api/scene',content=gz,headers={'Content-Type':'application/json','Content-Encoding':'gzip','X-C5-Terrain-Source':'detection-guided'})
        assert r.status_code==200
        body=r.json()
        assert body['receivedBytes']==len(gz) and body['jsonBytes']==len(raw) and body['contentEncoding']=='gzip'
        snap=c.get('/api/scene').json()
        assert snap['receivedBytes']==len(gz) and snap['jsonBytes']==len(raw) and snap['contentEncoding']=='gzip'
        assert len(wire(snap['packet']))==len(raw)
        # Reject corrupt gzip, gzip bomb (>1200 B decompressed), and unknown encoding
        assert c.post('/api/scene',content=b'not-gzip',headers={'Content-Encoding':'gzip'}).status_code==422
        bomb=gzip.compress(b'a'*2000,compresslevel=9,mtime=0)
        assert len(bomb)<1200
        assert c.post('/api/scene',content=bomb,headers={'Content-Encoding':'gzip'}).status_code==413
        assert c.post('/api/scene',content=raw,headers={'Content-Encoding':'br'}).status_code==415
        # Backward compatibility: uncompressed JSON still works
        r2=c.post('/api/scene',content=raw,headers={'Content-Type':'application/json'})
        assert r2.status_code==200 and r2.json()['receivedBytes']==len(raw) and r2.json()['contentEncoding']=='identity'
