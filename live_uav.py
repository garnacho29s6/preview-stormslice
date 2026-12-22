"""Local live camera extension. Run from the StormSlice repository root."""
import argparse, time, threading
from pathlib import Path
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool
from app.main import app as existing_app
from core.edge_vision_codec import run_yolo11n_onnx, get_active_model_info

app = FastAPI(title='StormSlice Live UAV')
lock = threading.Lock()
latest = {'seq': 0, 'objects': [], 'received': 0, 'ms': 0, 'width': 0, 'height': 0, 'bytes': 0}
image = b''

def process(raw):
    global latest, image
    with lock:
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None: raise HTTPException(400, 'Invalid image')
        if not get_active_model_info().get('modelFile'): raise HTTPException(503, 'ONNX model unavailable')
        h,w=frame.shape[:2]
        objects,ms=run_yolo11n_onnx(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        for obj in objects:
            x1,y1,x2,y2=obj['bbox']; cv2.rectangle(frame,(x1,y1),(x2,y2),(40,220,100),2)
            cv2.putText(frame,f"{obj['class_name']} {obj['conf']:.2f}",(x1,max(14,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(40,220,100),1,cv2.LINE_AA)
        ok, enc=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,78])
        if not ok: raise HTTPException(500,'Encode failed')
        image=enc.tobytes(); latest={'seq':latest['seq']+1,'objects':objects,'received':time.time(),'ms':ms,'width':w,'height':h,'bytes':len(raw)}
        return latest.copy()

@app.post('/live-api/frame')
async def frame(req: Request):
    raw=await req.body()
    if not raw or len(raw)>2_000_000: raise HTTPException(400,'Frame empty or too large')
    return await run_in_threadpool(process,raw)

@app.get('/live-api/status')
def status():
    with lock: return latest.copy()

@app.get('/live-api/image')
def get_image():
    with lock: data=image
    return Response(data,media_type='image/jpeg',headers={'Cache-Control':'no-store'}) if data else Response(status_code=204)

STYLE='''<meta name="viewport" content="width=device-width,initial-scale=1"><style>body{background:#101a24;color:#e6eff7;font:16px system-ui;margin:24px auto;padding:0 16px;max-width:850px}h1{font-size:26px}video,img,canvas{width:100%;max-height:65vh;object-fit:contain;background:#07111b;border-radius:12px}button,select{padding:12px;margin:5px 0;border:0;border-radius:8px;font:inherit}button{background:#24b98c;color:#061c16;font-weight:bold}a{color:#64cfff}small{color:#a7b9c9}pre{white-space:pre-wrap}</style>'''
@app.get('/uav',response_class=HTMLResponse)
def uav():
    return STYLE+'''<h1>StormSlice / UAV camera</h1><p>Camera sau · Wi-Fi LAN · AI trên laptop</p><video id="v" autoplay playsinline muted></video><p><button id="start">Bật camera</button> <button id="stop">Dừng</button></p><label>FPS gửi <select id="fps"><option>1</option><option selected>2</option><option>4</option></select></label><p id="s">Chưa kết nối</p><small>Chỉ quay người đã đồng ý. Không có xử lý AI trên điện thoại.</small><canvas id="c" hidden></canvas><script>
const v=document.querySelector('#v'),c=document.querySelector('#c'),s=document.querySelector('#s');let stream=null,run=0;
async function loop(token){if(token!==run||!stream)return;try{if(v.videoWidth){c.width=Math.min(640,v.videoWidth);c.height=Math.round(v.videoHeight*c.width/v.videoWidth);c.getContext('2d').drawImage(v,0,0,c.width,c.height);const blob=await new Promise(r=>c.toBlob(r,'image/jpeg',.65));if(token!==run)return;const res=await fetch('/live-api/frame',{method:'POST',body:blob});if(!res.ok)throw Error(await res.text());const j=await res.json();s.textContent='Frame '+j.seq+' · '+j.objects.length+' detections · '+j.ms+' ms inference';}}catch(e){s.textContent=String(e)}if(token===run)setTimeout(()=>loop(token),1000/Number(document.querySelector('#fps').value));}
function stop(){run++;if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;v.srcObject=null;s.textContent='Đã dừng';}document.querySelector('#stop').onclick=stop;document.querySelector('#start').onclick=async()=>{stop();try{if(!navigator.mediaDevices)throw Error('Camera cần HTTPS được điện thoại tin cậy');stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:640}},audio:false});v.srcObject=stream;await v.play();loop(++run);}catch(e){stop();s.textContent=String(e)}};window.addEventListener('pagehide',stop);
</script>'''

@app.get('/live-view',response_class=HTMLResponse)
def viewer():
    return STYLE+'''<h1>StormSlice / Live Command Center</h1><p><a href="/">Dashboard 5G hiện có</a> · <a href="/uav">UAV camera</a></p><p id="status">Đợi camera...</p><img id="img" alt="Chưa có hình"><pre id="objects"></pre><small>Hình nhận diện thực. Đường truyền LAN; dashboard 5G cũ chạy mô phỏng riêng.</small><script>let seq=0;async function tick(){try{const j=await(await fetch('/live-api/status',{cache:'no-store'})).json();const age=Date.now()/1000-j.received;document.querySelector('#status').textContent=!j.seq?'Đợi camera...':(age>4?'Mất cập nhật · ảnh cũ ':'LIVE ')+' | Frame '+j.seq+' | '+j.objects.length+' đối tượng | YOLO '+j.ms+' ms | JPEG input '+j.bytes+' bytes';if(j.seq!==seq){seq=j.seq;document.querySelector('#img').src='/live-api/image?seq='+seq;document.querySelector('#objects').textContent=j.objects.map(o=>o.class_name+' '+o.conf+' '+JSON.stringify(o.bbox)).join('\\n');}}catch(e){document.querySelector('#status').textContent=String(e)}setTimeout(tick,350)}tick();</script>'''

app.mount('/',existing_app)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);p.add_argument('--cert');p.add_argument('--key');a=p.parse_args()
    uvicorn.run(app,host='0.0.0.0',port=a.port,ssl_certfile=a.cert,ssl_keyfile=a.key)
