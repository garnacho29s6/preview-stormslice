'use strict';
const $=id=>document.getElementById(id), Q=1023;
const terrain=[['Chưa xác định','#263744'],['Nước / vùng ngập','#286d8e'],['Công trình','#b67c57'],['Đường','#89989e'],['Cây cối','#43876d'],['Đất trống','#aca58b'],['Đường ngập','#4e99b6'],['Công trình ngập','#9f755f']];
const types=[null,['Người','#f4999b','P'],['Thuyền','#f1c46b','B'],['Phương tiện','#bdade9','V'],['Mối nguy','#ffb381','H']];
const urg=['Chưa xác minh','Cần kiểm tra','Ưu tiên cao','Khẩn cấp','Đã xử lý'];
const waterStates=[['Chưa rõ','?','#a0b4bf'],['Chưa thấy tiếp xúc','KHÔNG THẤY','#9edbbd'],['Nghi tiếp xúc','NGHI NGẬP','#f5cd7d'],['Dưới eo (biểu kiến)','DƯỚI EO','#79cee8'],['Eo–ngực (biểu kiến)','EO–NGỰC','#61b4f4'],['Từ ngực trở lên (biểu kiến)','NGỰC+','#a6a4ff']];
const depthLevels=[['Không ngập (có dữ liệu)','#9eaaa0'],['>0–0,3 m','#a3e3f1'],['>0,3–0,6 m','#64badd'],['>0,6–1 m','#327eae'],['>1 m','#24528e']];
const relWaterLevels=[null,['Mép nước (nông tương đối)','#8adcf0'],['Vùng chuyển tiếp','#53b2d8'],['Vùng ngập sâu hơn','#2d7fb0'],['Tâm vùng ngập (sâu tương đối)','#1b4e80']];
const waterSource={1:'Nguồn khai báo: đo thực tế',2:'Nguồn khai báo: ước lượng đã hiệu chuẩn',3:'Dữ liệu tổng hợp · không phải số đo'};
const waterState=o=>waterStates[o[8]??0];
const heightColors=['#3a6b66','#4a8172','#6b987c','#91ac83','#b5bd92','#c8b69a','#bba18b','#c5b4a4','#d5ccbe','#e9e5dc'];
let packet=null,view='iso',selected=null,budget=1200,source='sample',poll=null,receivedBytes=null,loadSerial=0,lastUpdate=null,compactLabels=null;
const fmt=n=>new Intl.NumberFormat('vi-VN').format(n);
const size=p=>new TextEncoder().encode(JSON.stringify(p)).length;
const int=(n,min,max)=>Number.isInteger(n)&&n>=min&&n<=max;
function validate(p){
 if(!p||typeof p!=='object'||Array.isArray(p)||Object.keys(p).some(k=>!['v','s','t','a','o','n','r','g','z','d'].includes(k))||p.v!=='SS-TXT-2'||!int(p.s,0,2147483647)||!int(p.t,0,Number.MAX_SAFE_INTEGER)||!Array.isArray(p.a)||p.a.length!==2||!p.a.every(n=>int(n,1,8192))||!int(p.n??0,0,100000)||!Array.isArray(p.o)||size(p)>1200)throw Error('Gói SS-TXT-2 không hợp lệ hoặc vượt 1.200 byte.');
 const ids=new Set();for(const o of p.o){if(!Array.isArray(o)||![8,9].includes(o.length)||!int(o[0],0,65535)||ids.has(o[0])||!int(o[1],1,4)||!o.slice(2,6).every(n=>int(n,0,Q))||!o[4]||!o[5]||o[2]+o[4]>Q||o[3]+o[5]>Q||!int(o[6],0,100)||!int(o[7],0,4)||(o.length===9&&(o[1]!==1||!int(o[8],0,5))))throw Error('Đối tượng sai cấu trúc.');ids.add(o[0]);}
 if('r'in p&&'g'in p)throw Error('Chỉ dùng một biểu diễn địa hình mỗi gói.');
 if('r'in p&&(!Array.isArray(p.r)||p.r.some(r=>!Array.isArray(r)||r.length!==2||!int(r[0],1,7)||!Array.isArray(r[1])||r[1].length<6||r[1].length>256||r[1].length%2||!r[1].every(n=>int(n,0,Q)))))throw Error('Polygon sai cấu trúc.');
 for(const key of ['g','z'])if(key in p){const g=p[key],re=key==='g'?/^[0-7]+$/:/^[0-9?]+$/;if(!Array.isArray(g)||g.length!==3||!int(g[0],1,64)||!int(g[1],1,64)||typeof g[2]!=='string'||g[2].length!==g[0]*g[1]||!re.test(g[2]))throw Error('Lưới sai cấu trúc.');}
 if('d'in p){const d=p.d;if(!Array.isArray(d)||d.length!==4||!int(d[0],1,64)||!int(d[1],1,64)||typeof d[2]!=='string'||d[2].length!==d[0]*d[1]||!/^[0-4?]+$/.test(d[2])||!int(d[3],1,3))throw Error('Lưới độ ngập hoặc nguồn sai cấu trúc.');}
 return p;
}
function legacy(p){const classes={P:1,B:2,V:3};let o=[];for(const a of p.obj||[]){if(!Array.isArray(a)||!classes[a[1]]||a.length<7||!a.slice(2,7).every(Number.isFinite))continue;let [x,y,w,h]=a.slice(2,6).map(n=>Math.round(Math.max(0,Math.min(1,n))*Q));w=Math.min(w,Q-x);h=Math.min(h,Q-y);if(w&&h)o.push([o.length+1,classes[a[1]],x,y,w,h,Math.round(Math.max(0,Math.min(100,a[6]))),0]);}let out={v:'SS-TXT-2',s:p.seq,t:p.ts*1000,a:[1280,720],o:[],n:o.length};for(const a of o){const next={...out,o:[...out.o,a],n:out.n-1};if(size(next)<=1200)out=next;}return validate(out);}
function id(o){return types[o[1]][2]+String(o[0]).padStart(2,'0');}
function icon(type,color){if(type===1)return `<circle cy="-8" r="4.5" fill="${color}"/><path d="M0 -2V10M-7 2H7M0 10l-6 8M0 10l6 8" fill="none" stroke="${color}" stroke-width="3.4" stroke-linecap="round"/>`;if(type===2)return `<path d="M-16 0Q-2 -13 16 0Q-2 13 -16 0Z" fill="${color}" stroke="#fff" stroke-opacity=".5"/><path d="M-9 0Q0 -6 9 0Q0 6 -9 0Z" fill="#826835"/><path d="M-3 -5v10M4 -5v10" stroke="${color}" stroke-width="2"/>`;if(type===3)return `<rect x="-12" y="-7" width="24" height="14" rx="3" fill="${color}"/><rect x="-6" y="-5" width="10" height="10" rx="2" fill="#695d8d"/><path d="M-8 -7v-3M8 -7v-3M-8 7v3M8 7v3" stroke="${color}" stroke-width="4"/>`;return `<path d="M0 -14 13 10H-13Z" fill="${color}"/><path d="M0 -6V3M0 6v1" stroke="#342c25" stroke-width="2.5" stroke-linecap="round"/>`;}
function personSymbol(o){const level=o[8]??0, color=types[1][1];let mark=icon(1,color);if(level>=3){const y=level===3?10:level===4?2:-5;mark+=`<path d="M-17 ${y} Q-12 ${y-3} -7 ${y} T3 ${y} T13 ${y} L17 ${y} V20 H-17Z" fill="#4daedc" fill-opacity=".78"/><path d="M-17 ${y} Q-12 ${y-3} -7 ${y} T3 ${y} T13 ${y} H17" fill="none" stroke="#b4f2ff" stroke-width="2"/>`;}else if(level===2){mark+='<path d="M-17 12 Q-12 8 -7 12 T3 12 T13 12" stroke="#f5cd7d" stroke-width="2" stroke-dasharray="3 2" fill="none"/>';}return mark;}
function regions(p){
 if(p.r)return p.r.map(([c,flat])=>({c,pts:Array.from({length:flat.length/2},(_,i)=>[flat[2*i]/Q,flat[2*i+1]/Q])}));
 if(!p.g)return [];const [w,h,g]=p.g,rects=[];let prev=new Map();
 for(let y=0;y<h;y++){const next=new Map();for(let x=0;x<w;){const c=+g[y*w+x],x0=x;while(x<w&&+g[y*w+x]===c)x++;
 const key=c+':'+x0+':'+x;let r=prev.get(key);if(r)r.y1=y+1;else{r={c,x0,x1:x,y0:y,y1:y+1};rects.push(r);}next.set(key,r);}prev=next;}
 return rects.map(r=>({c:r.c,pts:[[r.x0/w,r.y0/h],[r.x1/w,r.y0/h],[r.x1/w,r.y1/h],[r.x0/w,r.y1/h]],grid:true,cells:(r.x1-r.x0)*(r.y1-r.y0)}));
}
function gridComponents(p,classes,minCells=2){
 if(!p.g)return [];const [w,h,g]=p.g,vis=new Uint8Array(w*h),out=[];
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  const idx=y*w+x,c=+g[idx];if(vis[idx]||!classes.includes(c))continue;
  const q=[[x,y]];vis[idx]=1;let x0=x,x1=x+1,y0=y,y1=y+1,sx=0,sy=0,cells=0;
  for(let k=0;k<q.length;k++){const [cx,cy]=q[k];cells++;sx+=cx+.5;sy+=cy+.5;if(cx<x0)x0=cx;if(cx+1>x1)x1=cx+1;if(cy<y0)y0=cy;if(cy+1>y1)y1=cy+1;
   for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]){const nx=cx+dx,ny=cy+dy;if(nx>=0&&nx<w&&ny>=0&&ny<h){const ni=ny*w+nx;if(!vis[ni]&&+g[ni]===c){vis[ni]=1;q.push([nx,ny]);}}}}
  if(cells>=minCells)out.push({c,cells,cx:sx/cells/w,cy:sy/cells/h,pts:[[x0/w,y0/h],[x1/w,y0/h],[x1/w,y1/h],[x0/w,y1/h]],grid:true});
 }
 return out.sort((a,b)=>b.cells-a.cells);
}
function relativeWaterDepth(p){
 if(!p||!p.g)return null;const [w,h,g]=p.g,dist=new Int16Array(w*h).fill(-1),q=[];let wetCount=0;
 const isWet=c=>c===1||c===6;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const idx=y*w+x,c=+g[idx];if(isWet(c))wetCount++;else{dist[idx]=0;q.push(idx);}}
 if(!wetCount)return null;
 if(!q.length)for(let i=0;i<w*h;i++)dist[i]=2;
 for(let k=0;k<q.length;k++){const idx=q[k],cx=idx%w,cy=(idx-cx)/w,nd=dist[idx]+1;
  for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]){const nx=cx+dx,ny=cy+dy;if(nx>=0&&nx<w&&ny>=0&&ny<h){const ni=ny*w+nx;if(dist[ni]===-1){dist[ni]=nd;q.push(ni);}}}
 }
 const tiers=new Uint8Array(w*h),counts=[0,0,0,0,0];
 for(let i=0;i<w*h;i++){const c=+g[i];if(!isWet(c)){counts[0]++;continue;}const d=dist[i];let t=d<=1?1:d===2?2:d===3?3:4;if(c===6&&t>2)t=2;tiers[i]=t;counts[t]++;}
 const rects=[];
 for(let y=0;y<h;y++){for(let x=0;x<w;){const t=tiers[y*w+x];if(!t){x++;continue;}const x0=x;while(x<w&&tiers[y*w+x]===t)x++;rects.push({t,pts:[[x0/w,y/h],[x/w,y/h],[x/w,(y+1)/h],[x0/w,(y+1)/h]]});}}
 return {w,h,wetCount,counts,rects};
}
function waterShorePath(p,project){
 if(!p.g)return '';const [w,h,g]=p.g,wet=c=>c===1||c===6||c===7,segs=[];
 const edge=(x0,y0,x1,y1)=>{const a=project(x0/w,y0/h),b=project(x1/w,y1/h);segs.push(`M${a[0].toFixed(1)},${a[1].toFixed(1)}L${b[0].toFixed(1)},${b[1].toFixed(1)}`);};
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  if(!wet(+g[y*w+x]))continue;
  if(y>0&&!wet(+g[(y-1)*w+x]))edge(x,y,x+1,y);
  if(y<h-1&&!wet(+g[(y+1)*w+x]))edge(x,y+1,x+1,y+1);
  if(x>0&&!wet(+g[y*w+x-1]))edge(x,y,x,y+1);
  if(x<w-1&&!wet(+g[y*w+x+1]))edge(x+1,y,x+1,y+1);
 }
 return segs.join('');
}
function coverage(p){const S=96,cv=document.createElement('canvas');cv.width=cv.height=S;const c=cv.getContext('2d',{willReadFrequently:true});c.imageSmoothingEnabled=false;c.fillStyle='rgb(0,0,0)';c.fillRect(0,0,S,S);for(const r of regions(p)){c.fillStyle=`rgb(${r.c+1},0,0)`;c.beginPath();r.pts.forEach(([x,y],i)=>i?c.lineTo(x*S,y*S):c.moveTo(x*S,y*S));c.closePath();c.fill();}const d=c.getImageData(0,0,S,S).data,n=new Array(10).fill(0);for(let i=0;i<d.length;i+=4)n[d[i]]++;return {pct:k=>n[k+1]/(S*S)*100};}
function render(){if(!packet)return;const iso=view==='iso',rescue=view==='rescue',elevation=view==='height';const [aw,ah]=packet.a;const ratio=aw/ah;const width=Math.min(784,420*ratio),height=width/ratio;
 const project=iso?((x,y,z=0)=>{const scale=Math.min(500,780/(1+1/ratio));const u=x*scale,v=y*scale/ratio;return [480+(u-scale/2)-(v-scale/2/ratio),285-(scale+scale/ratio)*.21+(u+v)*.42-z];}):((x,y)=>[480-width/2+x*width,285-height/2+y*height]);
 const coords=(pts,z=0)=>pts.map(([x,y])=>project(x,y,z).map(v=>v.toFixed(1)).join(',')).join(' ');
 const polygon=(pts,fill,stroke='#698a97',opacity=1,z=0)=>`<polygon points="${coords(pts,z)}" fill="${fill}" stroke="${stroke}" stroke-width="1" opacity="${opacity}" stroke-linejoin="round"/>`;
 const rr=regions(packet);let svg=`<defs><linearGradient id="waterGrad" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#1e6285"/><stop offset="100%" stop-color="#2a7ca1"/></linearGradient><linearGradient id="vegGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#4b9477"/><stop offset="100%" stop-color="#37755d"/></linearGradient><pattern id="unknown" width="10" height="10" patternUnits="userSpaceOnUse"><rect width="10" height="10" fill="#263744"/><path d="M-2 2L2 -2M0 10L10 0M8 12L12 8" stroke="#4b5d67" stroke-width="1"/></pattern><pattern id="waterWaves" width="26" height="15" patternUnits="userSpaceOnUse"><path d="M0 7 Q6.5 3 13 7T26 7" fill="none" stroke="#b8eeff" stroke-opacity=".30" stroke-width="1.1"/></pattern><clipPath id="footprint"><polygon points="${coords([[0,0],[1,0],[1,1],[0,1]])}"/></clipPath></defs>`;
 if(iso){const slab=8,b0=project(0,1,0),b1=project(1,1,0),b2=project(1,0,0);svg+=`<polygon points="${b0[0].toFixed(1)},${b0[1].toFixed(1)} ${b1[0].toFixed(1)},${b1[1].toFixed(1)} ${b1[0].toFixed(1)},${(b1[1]+slab).toFixed(1)} ${b0[0].toFixed(1)},${(b0[1]+slab).toFixed(1)}" fill="#162936" stroke="#2c4959" stroke-width=".8"/><polygon points="${b1[0].toFixed(1)},${b1[1].toFixed(1)} ${b2[0].toFixed(1)},${b2[1].toFixed(1)} ${b2[0].toFixed(1)},${(b2[1]+slab).toFixed(1)} ${b1[0].toFixed(1)},${(b1[1]+slab).toFixed(1)}" fill="#101f29" stroke="#26404f" stroke-width=".8"/>`;}
 svg+=polygon([[0,0],[1,0],[1,1],[0,1]],'url(#unknown)','#7396a2');
 const relWater=!packet.d&&packet.g?relativeWaterDepth(packet):null;
 if(elevation){if(packet.z){const [w,h,z]=packet.z;for(let i=0;i<z.length;i++){let x=i%w/w,y=Math.floor(i/w)/h;svg+=polygon([[x,y],[x+1/w,y],[x+1/w,y+1/h],[x,y+1/h]],z[i]==='?'?'url(#unknown)':heightColors[+z[i]],'#1d3540');}}else svg+=`<text x="480" y="285" text-anchor="middle" fill="#dae7ea" font-size="20">Chưa có dữ liệu độ cao</text>`;}
 else{
   for(const r of rr){if(relWater&&(r.c===1||r.c===6))continue;let col=r.c===0?'url(#unknown)':r.c===1?'url(#waterGrad)':r.c===4?'url(#vegGrad)':terrain[r.c][1];const st=packet.g?(r.c===0?'none':terrain[r.c][1]):([1,6].includes(r.c)?'#8fdcff88':'#b5d5dc48');svg+=polygon(r.pts,col,st,rescue?.30:1);if(r.c===1||r.c===6)svg+=polygon(r.pts,'url(#waterWaves)','none',rescue?.42:.82);}
   if(relWater){for(const r of relWater.rects){const col=relWaterLevels[r.t][1];svg+=polygon(r.pts,col,col,rescue?.36:.94);svg+=polygon(r.pts,'url(#waterWaves)','none',rescue?.35:.62);}}
   if(packet.g){const shore=waterShorePath(packet,project);if(shore)svg+=`<path d="${shore}" fill="none" stroke="#96e6ff" stroke-opacity="${rescue?.45:.78}" stroke-width="1.5" stroke-linecap="round"/>`;}
   if(packet.d){const [dw,dh,ds]=packet.d;for(let i=0;i<ds.length;i++){const c=ds[i];if(c==='?'||c==='0')continue;const x=i%dw/dw,y=Math.floor(i/dw)/dh,pts=[[x,y],[x+1/dw,y],[x+1/dw,y+1/dh],[x,y+1/dh]];svg+=polygon(pts,depthLevels[+c][1],'#a5d7ef55',rescue?.48:.86);svg+=polygon(pts,'url(#waterWaves)','none',.75);}}
   // grid is a reference in normalized image space, never a physical distance scale
   svg+='<g clip-path="url(#footprint)" opacity=".15" stroke="#a7d1df" stroke-width=".7">';for(let i=0;i<=12;i++){let a=project(i/12,0),b=project(i/12,1);svg+=`<path d="M${a}L${b}"/>`; }for(let i=0;i<=8;i++){let a=project(0,i/8),b=project(1,i/8);svg+=`<path d="M${a}L${b}"/>`;}svg+='</g>';
 }
 const buildings=iso?(packet.g?gridComponents(packet,[2,7],2).slice(0,12):rr.filter(r=>r.c===2||r.c===7)):[];
 const hFor=r=>r.grid?Math.min(28,Math.max(18,16+Math.sqrt(r.cells)*3.5)):30;
 for(const r of buildings.sort((a,b)=>Math.max(...a.pts.map(p=>p[0]+p[1]))-Math.max(...b.pts.map(p=>p[0]+p[1])))){
   const h=hFor(r),pts=r.pts;
   // Soft isometric ground shadow
   svg+=`<polygon points="${pts.map(([x,y])=>project(Math.min(1,x+.016),Math.min(1,y+.016),0).map(v=>v.toFixed(1)).join(',')).join(' ')}" fill="#09151d" fill-opacity=".34"/>`;
   for(let i=0;i<pts.length;i++){const a=pts[i],b=pts[(i+1)%pts.length];const p0=project(...a),p1=project(...b),p2=project(...b,h),p3=project(...a,h);const points=[p0,p1,p2,p3].map(p=>p.map(v=>v.toFixed(1)).join(',')).join(' ');svg+=`<polygon points="${points}" fill="${i%2?'#9d8f78':'#cbbca0'}" stroke="#665f54" stroke-width=".9"/>`;}
   if(r.c===7)for(let i=0;i<pts.length;i++){const a=pts[i],b=pts[(i+1)%pts.length],bh=Math.min(11,h*.44);svg+=`<polygon points="${[project(...a),project(...b),project(...b,bh),project(...a,bh)].map(p=>p.map(v=>v.toFixed(1)).join(',')).join(' ')}" fill="#3da7d8" fill-opacity=".76" stroke="#c0f4ff" stroke-width="1"/>`;}
   svg+=polygon(pts,r.c===7?'#8e7894':'#c4885f','#e8c29b',1,h);
   if(pts.length===4){const mid=(a,b)=>[(a[0]+b[0])/2,(a[1]+b[1])/2],a=mid(pts[0],pts[1]),b=mid(pts[2],pts[3]),rh=r.grid?Math.round(h*.42):13;const ridge=[project(...a,h+rh),project(...b,h+rh)];const left=[project(...pts[0],h),ridge[0],ridge[1],project(...pts[3],h)],right=[ridge[0],project(...pts[1],h),project(...pts[2],h),ridge[1]];const rc1=r.c===7?'#9d84a3':'#d69b6f',rc2=r.c===7?'#745d7a':'#a66b48',rs=r.c===7?'#5e4963':'#82543c',hi=r.c===7?'#cbb5d1':'#f3d0ac';svg+=`<polygon points="${left.map(p=>p.map(v=>v.toFixed(1)).join(',')).join(' ')}" fill="${rc1}" stroke="${rs}" stroke-width=".9"/><polygon points="${right.map(p=>p.map(v=>v.toFixed(1)).join(',')).join(' ')}" fill="${rc2}" stroke="${rs}" stroke-width=".9"/><line x1="${ridge[0][0].toFixed(1)}" y1="${ridge[0][1].toFixed(1)}" x2="${ridge[1][0].toFixed(1)}" y2="${ridge[1][1].toFixed(1)}" stroke="${hi}" stroke-width="1.2" stroke-opacity=".8"/>`;}
 }
 // Terrain features are regions, not fabricated individual trees or vehicles.
 if(!rescue&&!elevation){
   if(packet.r){for(const r of rr.filter(r=>r.c===4||r.c===6)){const x=r.pts.reduce((s,p)=>s+p[0],0)/r.pts.length,y=r.pts.reduce((s,p)=>s+p[1],0)/r.pts.length;const [px,py]=project(x,y);svg+=`<text class="terrain-label" x="${px.toFixed(1)}" y="${py.toFixed(1)}" text-anchor="middle">${r.c===4?'CÂY CỐI':'ĐƯỜNG NGẬP'}</text>`;}}
   else if(packet.g){const labels=[...gridComponents(packet,[4],18).slice(0,2),...gridComponents(packet,[6],6).slice(0,1),...gridComponents(packet,[1],24).slice(0,1)];for(const r of labels){const [px,py]=project(r.cx,r.cy);svg+=`<text class="terrain-label" x="${px.toFixed(1)}" y="${py.toFixed(1)}" text-anchor="middle">${r.c===4?'CÂY CỐI':r.c===6?'ĐƯỜNG NGẬP':'NƯỚC LŨ'}</text>`;}}
 }
 {const dense=packet.o.length>6,useCompact=compactLabels===null?dense:compactLabels;const rad=dense?10.5:13.5,icoScale=dense?.46:.58,minDist=dense?25:31;
  if($('labelMode')){$('labelMode').textContent=useCompact?'Nhãn: Gọn':'Nhãn: Đầy đủ';$('labelMode').setAttribute('aria-pressed',String(!useCompact));}
  const placed=[],markers=[],items=[];const sorted=[...packet.o].sort((a,b)=>a[0]===selected?1:b[0]===selected?-1:a[3]-b[3]);
  const ring=(r)=>[[0,-r],[r,0],[-r,0],[0,r],[r*.72,-r*.72],[-r*.72,-r*.72],[r*.72,r*.72],[-r*.72,r*.72]];
  const offsets=[[0,0],...ring(minDist+2),...ring(minDist*1.85),...ring(minDist*2.7)];
  for(const o of sorted){const [oid,c,x,y,w,h]=o,cx=(x+w/2)/Q,cy=(y+h/2)/Q;const [ax,ay]=project(cx,cy,0);let px=ax,py=ay;const pos=offsets.find(([dx,dy])=>ax+dx>24&&ax+dx<936&&ay+dy>26&&ay+dy<525&&markers.every(m=>Math.hypot(m[0]-ax-dx,m[1]-ay-dy)>=minDist));if(pos){px+=pos[0];py+=pos[1];}markers.push([px,py]);items.push({o,ax,ay,px,py});}
  for(const {o,ax,ay,px,py} of items){const [oid,c,,,, ,conf,u]=o,col=types[c][1],active=oid===selected,ws=c===1?waterState(o):null,label=id(o),rCur=active?15:rad,sc=active?.62:icoScale;
   if(px!==ax||py!==ay)svg+=`<path d="M${ax.toFixed(1)},${ay.toFixed(1)}L${px.toFixed(1)},${py.toFixed(1)}" stroke="${col}" stroke-opacity="${active?.95:.55}" stroke-width="${active?1.5:1}" stroke-dasharray="3 2"/><circle cx="${ax.toFixed(1)}" cy="${ay.toFixed(1)}" r="${active?3:2}" fill="${col}" fill-opacity=".85"/>`;
   if(rescue||active)svg+=`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${active?22:25}" fill="${col}" fill-opacity=".10" stroke="${active?'#fff':col}" stroke-dasharray="4 3" stroke-width="${active?1.4:1}"/>`;
   const badge=ws?(dense&&!active?`<circle cx="7.5" cy="7.5" r="5" fill="${ws[2]}" stroke="#0d1b26" stroke-width="1"/><text x="7.5" y="10" text-anchor="middle" font-size="7" font-weight="700" fill="#10212e">${o[8]??'?'}</text>`:`<rect x="7" y="7" width="14" height="12" rx="4" fill="${ws[2]}" stroke="#0d1b26"/><text x="14" y="16" text-anchor="middle" font-size="8" font-weight="700" fill="#10212e">${o[8]??'?'}</text>`):'';
   svg+=`<g transform="translate(${px.toFixed(1)} ${py.toFixed(1)})" class="map-target" data-object="${oid}" role="button" tabindex="0" aria-label="${types[c][0]} ${label}${ws?' · '+ws[0]:''}"><circle class="focus-ring" r="${rCur}" fill="#12212b" fill-opacity=".92" stroke="${active?'#fff':ws?ws[2]:col}" stroke-width="${active?2.2:1.2}"/><g transform="scale(${sc})">${c===1?personSymbol(o):icon(c,col)}</g>${badge}<title>${label} · ${conf}% · ${urg[u]}${ws?' · '+ws[0]:''}</title></g>`;
  }
  const labelOrder=[...items].sort((a,b)=>(b.o[0]===selected)-(a.o[0]===selected)||(b.o[1]===2)-(a.o[1]===2)||b.o[6]-a.o[6]);
  for(const {o,px,py} of labelOrder){const [oid,c,,,, ,conf]=o,col=types[c][1],active=oid===selected,ws=c===1?waterState(o):null,label=id(o);
   const txt=active?`${label} · ${conf}%${ws?' · '+ws[1]:''}`:(useCompact?label:`${label}${ws?' · '+ws[1]:''}`);
   const tw=txt.length*(useCompact&&!active?6.8:6.3)+12,th=17;
   const d0=active?20:rad+7;
   const cands=[[px+d0,py-16,'start'],[px-d0,py-16,'end'],[px+d0,py+19,'start'],[px-d0,py+19,'end'],[px+d0+8,py+4,'start'],[px-d0-8,py+4,'end'],[px,py-d0-12,'mid'],[px,py+d0+16,'mid']];
   const fits=([lx,ly,anc])=>{const x0=anc==='end'?lx-tw:anc==='mid'?lx-tw/2:lx,x1=x0+tw,y0=ly-12,y1=y0+th;return x0>12&&x1<948&&y0>16&&y1<535&&!placed.some(b=>x0<b[2]+4&&x1>b[0]-4&&y0<b[3]+3&&y1>b[1]-3)&&!markers.some(([mx,my])=>mx+rad+3>x0&&mx-rad-3<x1&&my+rad+3>y0&&my-rad-3<y1);};
   const chosen=cands.find(fits)||(active?[px>740?px-d0:px+d0,py-18,px>740?'end':'start']:null);
   if(chosen){const [lx,ly,anc]=chosen,x0=anc==='end'?lx-tw:anc==='mid'?lx-tw/2:lx,y0=ly-12;placed.push([x0,y0,x0+tw,y0+th]);const lc=ws?ws[2]:col;svg+=`<rect x="${x0.toFixed(1)}" y="${y0.toFixed(1)}" width="${tw.toFixed(1)}" height="${th}" rx="4" fill="#0c1922" fill-opacity="${active?.94:.82}" stroke="${active?'#fff':lc}" stroke-opacity="${active?.85:.42}" stroke-width="${active?1.2:.85}"/><text x="${(x0+6).toFixed(1)}" y="${ly.toFixed(1)}" class="map-label" text-anchor="start" fill="${active?'#fff':lc}">${txt}</text>`;}
  }
 }
 if(!rr.length&&!elevation)svg+=`<text x="480" y="${iso?515:530}" text-anchor="middle" fill="#b4c8d0" font-size="14">${packet.d?'Không có địa hình · hiển thị lưới độ sâu và đối tượng':'Không có địa hình · chỉ hiển thị đối tượng nhận được'}</text>`;
 svg+=`<text x="20" y="552" font-size="11" fill="#819eaa">SCHEMATIC • NOT A GEOGRAPHIC MAP</text><text x="940" y="552" text-anchor="end" font-size="11" fill="#b4c8d0">${packet.d?waterSource[packet.d[3]]:(relWater?'Màu nước nông→sâu tương đối theo bờ · chưa đo mét':'Chưa có dữ liệu độ sâu ngập')}</text>`;
 $('sceneSvg').innerHTML=svg; $('sceneSvg').querySelectorAll('[data-object]').forEach(el=>{const select=()=>selectObject(+el.dataset.object);el.addEventListener('click',select);el.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select();}});});
 $('viewTag').textContent=({iso:'ISOMETRIC / IMAGE SPACE',map:'TOP VIEW / IMAGE SPACE',height:'RELATIVE ELEVATION / IMAGE SPACE',rescue:'RESCUE FOCUS / IMAGE SPACE'})[view];
 $('viewNotice').textContent=iso?'Khối nhà minh họa; chiều cao không đo được. Đường nối đánh dấu vị trí thật trong ảnh.':elevation?(packet.z?'Độ cao tương đối 0–9; ký hiệu người vẫn thể hiện tiếp xúc nước.':'Chưa có độ cao; vẫn hiển thị trạng thái người.'):'Vị trí trong ảnh, không phải GPS nạn nhân.';
 $('legend').innerHTML=elevation?(packet.z?'<div class="legend-item">Thấp '+heightColors.map(c=>`<span class="swatch" style="background:${c}"></span>`).join('')+' Cao · tương đối</div>':'<div class="legend-item"><span class="swatch" style="background:#263744"></span>Chưa có dữ liệu độ cao</div>'):terrain.map(([name,col])=>`<span class="legend-item"><span class="swatch" style="background:${col}"></span>${name}</span>`).join('')+types.slice(1).map(([name,col],i)=>`<span class="legend-item"><svg width="16" height="16" viewBox="-22 -22 44 44" aria-hidden="true">${icon(i+1,col)}</svg>${name}</span>`).join('');
 $('legend').innerHTML+=`<span class="legend-item"><span class="swatch" style="background:#4daedc"></span>Vạch nước trên người = mức biểu kiến</span><span class="legend-item">0/? chưa rõ · 1 chưa thấy · 2 nghi · 3 dưới eo · 4 eo–ngực · 5 ngực+</span>`+(packet.d&&!elevation?`<span class="legend-item">Độ ngập: ${depthLevels.slice(1).map(([name,col])=>`<span class="swatch" style="background:${col}"></span>`).join('')} xem bảng bên dưới</span>`:(relWater&&!elevation?`<span class="legend-item">Nước nông→sâu (tương đối): ${relWaterLevels.slice(1).map(([,col])=>`<span class="swatch" style="background:${col}"></span>`).join('')} chưa đo mét</span>`:''));
}
function selectObject(n){selected=n;render();updateObjects();}
function updateObjects(){const list=$('objectList');list.replaceChildren();if(!packet.o.length){list.textContent='Không có đối tượng trong gói.';list.classList.add('empty');}else{list.classList.remove('empty');for(const o of packet.o){const t=types[o[1]],btn=document.createElement('button');btn.className='obj';btn.setAttribute('aria-pressed',String(o[0]===selected));btn.innerHTML=`<svg viewBox="-22 -22 44 44" aria-hidden="true">${o[1]===1?personSymbol(o):icon(o[1],t[1])}</svg><span><strong>${t[0]} · ${id(o)}</strong><small>${urg[o[7]]}</small>${o[1]===1?`<small class="water-label" style="color:${waterState(o)[2]}">${waterState(o)[0]}</small>`:''}</span><span class="conf" style="color:${t[1]}">${o[6]}%</span>`;btn.onclick=()=>selectObject(o[0]);list.append(btn);}}
 const o=packet.o.find(x=>x[0]===selected);$('detail').innerHTML=o?`<strong>${id(o)} · ${types[o[1]][0]}</strong><br>Tọa độ ảnh: ${o[2]}, ${o[3]} / 1023<br>Kích thước: ${o[4]} × ${o[5]}<br>Confidence AI: ${o[6]}% · ${urg[o[7]]}<br>${o[1]===1?'Tiếp xúc nước: '+waterState(o)[0]+'<br>':''}GPS mục tiêu: chưa xác định.`:'Chọn một đối tượng để xem tọa độ và độ tin cậy.';}
function updateFlood(){const people=packet.o.filter(o=>o[1]===1);const wet=people.filter(o=>(o[8]??0)>=2).length,unknown=people.filter(o=>!(o[8]??0)).length,dry=people.filter(o=>(o[8]??0)===1).length;$('wetCount').textContent=`${wet} / ${people.length}`;$('unknownCount').textContent=unknown;$('dryCount').textContent=dry;
  if(packet.r||packet.g){const cov=coverage(packet);$('waterPct').textContent=cov.pct(1).toFixed(1)+'%';$('floodedPct').textContent=(cov.pct(6)+cov.pct(7)).toFixed(1)+'%';}else{$('waterPct').textContent='—';$('floodedPct').textContent='—';}
  $('floodMeta').textContent=`${$('terrainSource').textContent} · cập nhật ${lastUpdate?new Date(lastUpdate).toLocaleTimeString('vi-VN'):'—'} · % theo diện tích khung ảnh (AI phân đoạn, chưa xác minh) · độ sâu mét: ${packet.d?'xem bảng bên dưới':'chưa xác định'}`;
 const d=packet.d,counts=[0,0,0,0,0,0];if(d)for(const c of d[2])counts[c==='?'?5:+c]++;
 const known=counts.slice(0,5).reduce((a,b)=>a+b,0),max=counts.slice(0,5).findLastIndex?counts.slice(0,5).findLastIndex(n=>n>0):[4,3,2,1,0].find(i=>counts[i]>0);
 const rel=!d&&packet.g?relativeWaterDepth(packet):null;
 if(d){
  $('depthCoverage').textContent=`${known} / ${d[0]*d[1]}`;$('depthSource').textContent=waterSource[d[3]];$('depthMax').textContent=known?`Cao nhất ghi nhận: ${depthLevels[max][0]}`:'Chưa rõ độ sâu';
  $('depthRows').innerHTML=depthLevels.map(([name,col],i)=>`<tr><td><span class="swatch" style="background:${col}"></span>${name}</td><td>${counts[i]}</td></tr>`).join('')+`<tr><td><span class="swatch unknown-swatch"></span>Chưa xác định</td><td>${counts[5]}</td></tr>`;
 }else if(rel){
  $('depthCoverage').textContent=`${rel.wetCount} / ${rel.w*rel.h} ô nước`;$('depthSource').textContent='Phân tầng nông–sâu tương đối theo khoảng cách bờ · không phải độ sâu đo theo mét';$('depthMax').textContent='Ước lượng tương đối (chưa đo mét)';
  $('depthRows').innerHTML=relWaterLevels.slice(1).map(([name,col],i)=>`<tr><td><span class="swatch" style="background:${col}"></span>${name}</td><td>${rel.counts[i+1]}</td></tr>`).join('')+`<tr><td><span class="swatch" style="background:#9eaaa0"></span>Vùng khô / không ngập</td><td>${rel.counts[0]}</td></tr>`;
 }else{
  $('depthCoverage').textContent='—';$('depthSource').textContent='Không có dữ liệu độ sâu theo mét';$('depthMax').textContent='Chưa rõ độ sâu';
  $('depthRows').innerHTML=depthLevels.map(([name,col])=>`<tr><td><span class="swatch" style="background:${col}"></span>${name}</td><td>—</td></tr>`).join('')+`<tr><td><span class="swatch unknown-swatch"></span>Chưa xác định</td><td>—</td></tr>`;
 }
 $('personRows').innerHTML=people.length?people.map(o=>`<tr><td><button class="person-link" data-person="${o[0]}">${id(o)}</button></td><td><span class="water-label" style="color:${waterState(o)[2]}">${waterState(o)[0]}</span></td></tr>`).join(''):'<tr><td colspan="2">Không có người trong gói nhận được.</td></tr>';$('personRows').querySelectorAll('[data-person]').forEach(el=>el.onclick=()=>selectObject(+el.dataset.person));
 $('peopleHint').textContent=`Chỉ tính người trong gói hiện tại.${packet.n?' Có '+packet.n+' đối tượng chưa truyền.':''} Mức nước biểu kiến không phải độ sâu theo mét; cần người điều hành xác minh.`;
}
function showSvgMode(){if($('mediaCanvas'))$('mediaCanvas').hidden=true;if($('sceneSvg'))$('sceneSvg').style.display='';}
function renderRegulatedMedia(data){
 const cv=$('mediaCanvas');if(!cv)return;
 const ctx=cv.getContext('2d'),W=cv.width,H=cv.height,dec=data.decision;
 $('sceneSvg').style.display='none';cv.hidden=false;
 ctx.fillStyle='#0c1922';ctx.fillRect(0,0,W,H);
 const drawOverlay=(tag)=>{ctx.fillStyle='rgba(11,23,31,.86)';ctx.fillRect(14,14,Math.min(W-28,tag.length*7.2+24),26);ctx.strokeStyle='#6bd6bc';ctx.lineWidth=1;ctx.strokeRect(14,14,Math.min(W-28,tag.length*7.2+24),26);ctx.fillStyle='#a8f0dc';ctx.font='bold 12px system-ui,sans-serif';ctx.fillText(tag,24,31);};
 const boxColor=c=>c==='person'?'#f4999b':c==='boat'?'#f1c46b':'#bdade9';
 if(data.imageDataUrl){
  const im=new Image();im.onload=()=>{ctx.fillStyle='#0c1922';ctx.fillRect(0,0,W,H);const s=Math.min(W/im.width,H/im.height),dw=im.width*s,dh=im.height*s,ox=(W-dw)/2,oy=(H-dh)/2;ctx.drawImage(im,ox,oy,dw,dh);
   for(const b of data.boxes||[]){const [x1,y1,x2,y2]=b.bboxNorm,col=boxColor(b.class);ctx.strokeStyle=col;ctx.lineWidth=2;ctx.strokeRect(ox+x1*dw,oy+y1*dh,(x2-x1)*dw,(y2-y1)*dh);ctx.fillStyle='rgba(12,25,34,.82)';ctx.fillRect(ox+x1*dw,Math.max(oy,oy+y1*dh-16),56,15);ctx.fillStyle=col;ctx.font='bold 10px system-ui';ctx.fillText(`${b.class[0].toUpperCase()}${b.id} ${b.conf}%`,ox+x1*dw+3,Math.max(oy+11,oy+y1*dh-4));}
   drawOverlay(`${dec.tier} · ${dec.label_vi} · ${(data.wireBytes/1024).toFixed(1)} KB (-${data.savingVsJpegPct}% vs JPEG · PSNR ${data.psnrDb} dB)`);};im.src=data.imageDataUrl;
 }else if(data.crops){
  ctx.strokeStyle='#223b4a';ctx.lineWidth=1;for(let i=1;i<12;i++){ctx.beginPath();ctx.moveTo(i*W/12,0);ctx.lineTo(i*W/12,H);ctx.stroke();}for(let i=1;i<8;i++){ctx.beginPath();ctx.moveTo(0,i*H/8);ctx.lineTo(W,i*H/8);ctx.stroke();}
  const [rw,rh]=data.resolution||[960,540],s=Math.min(W/rw,H/rh),dw=rw*s,dh=rh*s,ox=(W-dw)/2,oy=(H-dh)/2;
  ctx.strokeStyle='#3f6375';ctx.strokeRect(ox,oy,dw,dh);
  for(const c of data.crops){const im=new Image();im.onload=()=>{const [x1,y1,x2,y2]=c.bboxNorm,col=boxColor(c.class);const rx=ox+x1*dw,ry=oy+y1*dh,rw2=(x2-x1)*dw,rh2=(y2-y1)*dh;ctx.drawImage(im,rx,ry,rw2,rh2);ctx.strokeStyle=col;ctx.lineWidth=2;ctx.strokeRect(rx,ry,rw2,rh2);ctx.fillStyle='rgba(12,25,34,.86)';ctx.fillRect(rx,Math.max(oy,ry-15),74,14);ctx.fillStyle=col;ctx.font='bold 10px system-ui';ctx.fillText(`${c.class[0].toUpperCase()}${c.id} ${(c.webpBytes/1024).toFixed(1)}KB`,rx+3,Math.max(oy+10,ry-4));};im.src=c.dataUrl;}
  drawOverlay(`${dec.tier} · ${data.crops.length} ROI THẬT (${data.codec}) · ${(data.wireBytes/1024).toFixed(2)} KB (-${data.savingVsJpegPct}% vs JPEG)`);
 }
 $('viewTag').textContent=`${dec.tier} · ${dec.mode}`;
 $('viewNotice').textContent=`${dec.reason_vi} · Ảnh gốc ${(data.origJpegBytes/1024).toFixed(1)} KB → thực truyền ${data.wireBytes>=1024?(data.wireBytes/1024).toFixed(2)+' KB':data.wireBytes+' B'} (-${data.savingVsJpegPct}%)`;
 $('bytes').textContent=data.wireBytes>=1024?(data.wireBytes/1024).toFixed(1)+' KB':fmt(data.wireBytes)+' B';
 $('budgetLabel').textContent=`${data.codec} · -${data.savingVsJpegPct}% vs JPEG`;
 $('objectCount').textContent=(data.boxes||data.crops||[]).length;
 $('geom').textContent=data.imageDataUrl?'Ảnh thật':'ROI thật';
 $('geomInfo').textContent=data.resolution?`${data.resolution[0]}×${data.resolution[1]}`:'—';
 $('rate').textContent=data.estimatedBitrateKbps.toFixed(1)+' kbps';
 $('sourceLabel').textContent=`Bộ điều tiết ${dec.tier} · ${data.image}`;
}
function apply(p,kind,actual=null,terrainSource='unknown',receivedAt=null,jsonBytes=null,contentEncoding='identity'){showSvgMode();packet=validate(p);source=kind;receivedBytes=actual;lastUpdate=receivedAt??Date.now();$('terrainSource').textContent='Nguồn địa hình: '+({floodnet:'FloodNet tự động · chưa xác minh','floodnet-tta':'FloodNet TTA · chưa xác minh','operator-assisted':'Có hiệu chỉnh từ điểm mẫu người dùng · chưa xác minh','detection-guided':'Hiệu chỉnh tự động theo người/thuyền phát hiện · chưa xác minh',unknown:'chưa khai báo'}[terrainSource]||'chưa khai báo');selected=packet.o.some(o=>o[0]===selected)?selected:null;const jSize=jsonBytes??size(packet),b=actual??jSize,n=packet.n??0,isGz=contentEncoding==='gzip'&&b<jSize,savePct=isGz?Math.round((1-b/jSize)*100):0;
 $('bytes').textContent=fmt(b)+' B';$('objectCount').textContent=packet.o.length;$('objectBadge').textContent=packet.o.length;$('omitted').textContent=n?`${n} đối tượng chưa truyền`:'Không báo thiếu đối tượng trong gói';$('geom').textContent=packet.r?'Vector':packet.g?'Grid':'Không có';$('geomInfo').textContent=packet.r?`${packet.r.length} polygon`:packet.g?`${packet.g[0]} × ${packet.g[1]} ô`:packet.d?'Có lưới độ sâu':'Chỉ đối tượng';$('rate').textContent=(b*16/1000).toFixed(2)+' kbps';$('seq').textContent='FRAME '+packet.s;$('sourceLabel').textContent=kind==='sample'?'Dữ liệu mẫu tổng hợp':kind==='legacy'?'SS-TXT-1 · chỉ đối tượng':kind==='server'?(isGz?'Gói nhận từ server (gzip)':'Gói nhận từ server'):'JSON nhập thủ công';$('budgetLabel').textContent=isGz?`gzip · JSON ${fmt(jSize)} B (-${savePct}%)`:'Giới hạn '+fmt(budget)+' B';$('usageText').textContent=isGz?`${fmt(b)} B wire · JSON ${fmt(jSize)} / ${fmt(budget)} B`:`${fmt(b)} / ${fmt(budget)} B`;$('usageBar').style.width=Math.min(100,b/budget*100)+'%';$('packetSize').textContent=isGz?`${fmt(b)} B gzip (JSON ${fmt(jSize)} B)`:fmt(b)+' B';$('payload').textContent=JSON.stringify(packet);render();updateObjects();updateFlood();}
function syncLiveButtons(on){for(const [id,onTxt,offTxt] of [['receiver','Dừng nhận','Nhận từ server'],['liveConnect','● Đang nhận trực tiếp','● Kết nối trực tiếp']]){const el=$(id);if(el){el.setAttribute('aria-pressed',String(on));el.textContent=on?onTxt:offTxt;}}}
function stopPoll(){if(poll!==null){clearInterval(poll);poll=null;}syncLiveButtons(false);}
function startPoll(){
 const serial=++loadSerial;let busy=false,last=null;
 const tick=async()=>{if(busy)return;busy=true;try{const r=await fetch('/api/scene',{cache:'no-store'});if(!r.ok)throw Error('Khởi chạy server.py (8765) hoặc C5 Scene Lab (8770) để nhận gói.');const d=await r.json();if(serial!==loadSerial)return;if(d.packet&&d.receivedAt!==last){last=d.receivedAt;budget=1200;document.querySelectorAll('[data-budget]').forEach(el=>el.setAttribute('aria-pressed','false'));apply(d.packet,'server',d.receivedBytes,d.terrainSource,d.receivedAt,d.jsonBytes,d.contentEncoding);}$('status').textContent=d.packet?'Gói server nhận lúc '+new Date(d.receivedAt).toLocaleTimeString('vi-VN')+' · giữ snapshot cuối nếu chưa có gói mới.':'Server đang chờ gói SS-TXT-2.';}catch(e){if(serial===loadSerial){stopPoll();$('status').textContent=e.message;}}finally{busy=false;}};
 poll=setInterval(tick,500);syncLiveButtons(true);tick();
}
function togglePoll(){if(poll!==null){stopPoll();++loadSerial;$('status').textContent='Đã dừng nhận từ server.';return;}startPoll();}
async function sample(b){stopPoll();const serial=++loadSerial;budget=b;document.querySelectorAll('[data-budget]').forEach(el=>el.setAttribute('aria-pressed',String(+el.dataset.budget===b)));try{const response=await fetch(`./sample-${b}.json?v=2`,{cache:'no-store'});if(!response.ok)throw Error('Không đọc được dữ liệu mẫu');const p=await response.json();if(serial!==loadSerial)return;apply(p,'sample');$('status').textContent='Dữ liệu mẫu tổng hợp. Không phải kết quả AI hay số đo ngoài thực địa.';}catch(e){if(serial===loadSerial)$('status').textContent=e.message;}}
document.querySelectorAll('[data-view]').forEach(el=>el.onclick=()=>{showSvgMode();view=el.dataset.view;document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b===el)));render();});if($('labelMode'))$('labelMode').onclick=()=>{compactLabels=!(compactLabels===null?(packet&&packet.o.length>6):compactLabels);render();};document.querySelectorAll('[data-budget]').forEach(el=>el.onclick=()=>sample(+el.dataset.budget));$('load').onclick=()=>$('file').click();$('file').onchange=async e=>{const f=e.target.files[0];if(!f)return;stopPoll();++loadSerial;try{if(f.size>100000)throw Error('File quá lớn');let p=JSON.parse(await f.text());p=p.textScene?.packet??p.packet??p;budget=1200;document.querySelectorAll('[data-budget]').forEach(el=>el.setAttribute('aria-pressed','false'));if(p.v==='SS-TXT-1'){apply(legacy(p),'legacy');$('status').textContent='Bỏ qua địa hình HSV, nhiệt và GPS cũ; kích thước ảnh giả định 1280×720, ID chỉ theo snapshot.';}else{apply(p,'import');$('status').textContent='Đã nhập dữ liệu. Chưa xác minh nguồn hoặc độ chính xác AI.';}}catch(err){$('status').textContent=err.message;}e.target.value='';};
$('download').onclick=()=>{if(!packet)return;const url=URL.createObjectURL(new Blob([JSON.stringify(packet)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='ss-txt-2.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('receiver').onclick=togglePoll;if($('liveConnect'))$('liveConnect').onclick=togglePoll;
if($('devToggle'))$('devToggle').onclick=()=>{const open=document.body.classList.toggle('dev-open');$('devToggle').setAttribute('aria-pressed',String(open));$('devToggle').textContent=open?'✕ Đóng công cụ Dev':'⚙ Công cụ Dev';};
if(location.port==='8770')$('backLink').href='http://127.0.0.1:8765/';
fetch('/api/scene',{cache:'no-store'}).then(r=>r.ok?r.json():null).then(d=>{if(d&&d.packet){startPoll();}else{sample(1200);}}).catch(()=>sample(1200));
// Adaptive C1..C6 Network Transmission Regulator (real WebP <-> ROI <-> C5 SS-TXT-2 gzip <-> C6 Queue)
(function initRegulator(){
 const sel=$('regScene'),bw=$('regBw'),bwLbl=$('regBwLabel'),tierEl=$('regTier'),st=$('regStatus');
 if(!sel||!bw)return;
 let regBusy=false,regTimer=null,lastRtt=25,lastLoss=0;
 // Nonlinear slider (0..100) -> 0.00 to 10.0 Mbps with fine precision below 1 Mbps
 const sliderToMbps=v=>v<=0?0:v<=25?+(v/25*0.12).toFixed(3):v<=55?+(0.12+(v-25)/30*0.88).toFixed(2):+(1+(v-55)/45*9).toFixed(2);
 const mbpsToSlider=m=>m<=0?0:m<=0.12?Math.round(m/0.12*25):m<=1?Math.round(25+(m-0.12)/0.88*30):Math.min(100,Math.round(55+(m-1)/9*45));
 const fmtBw=m=>m===0?'0 Mbps (Mất mạng)':m<0.2?`${Math.round(m*1000)} kbps`:`${m.toFixed(2)} Mbps`;
 fetch('/api/transmit/scenes').then(r=>r.ok?r.json():null).then(d=>{if(!d?.scenes?.length)return;sel.innerHTML=d.scenes.map(s=>`<option value="${s.name}">${s.name} (${Math.round(s.bytes/1024)} KB)</option>`).join('');}).catch(()=>{});
 async function runReg(mbps,rtt,loss,forced=null){
  if(regBusy)return;regBusy=true;stopPoll();
  bwLbl.textContent=fmtBw(mbps);st.textContent='Đang chạy AI & nén thích ứng (lần đầu mỗi ảnh mất ~3–5 giây, sau đó tức thì)...';
  try{
   const r=await fetch('/api/transmit/regulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:sel.value,uplinkMbps:mbps,rttMs:rtt,packetLossPct:loss,forcedTier:forced,detectionGuided:true})});
   if(!r.ok)throw Error('Lỗi server điều tiết: '+r.status);
   const d=await r.json(),dec=d.decision;
   tierEl.textContent=dec.tier;
   if(d.packet&&(dec.tier==='C5'||dec.tier==='C6')){
    apply(d.packet,'server',dec.tier==='C6'?0:d.wireBytes,d.terrainSource,d.timestampMs,d.jsonBytes,d.contentEncoding);
    if(dec.tier==='C6'){$('viewTag').textContent=`C6 · MẤT MẠNG (ĐỆM ${d.offlineQueueSize} GÓI GZIP)`;$('sourceLabel').textContent=`C6 Store-and-Forward · lưu đệm ${d.bufferedBytes} B`;}
   }else{renderRegulatedMedia(d);}
   const flushNote=d.flushedCount?` · Đã tự xả bù ${d.flushedCount} gói lưu đệm!`:'';
   const qNote=d.offlineQueueSize?` · Hàng đợi C6: ${d.offlineQueueSize} gói`:'';
   st.textContent=`${dec.tier}: ${dec.label_vi} · Thực truyền ${d.wireBytes>=1024?(d.wireBytes/1024).toFixed(2)+' KB':d.wireBytes+' B'} (tiết kiệm ${d.savingVsJpegPct}% so với JPEG gốc ${Math.round(d.origJpegBytes/1024)} KB)${qNote}${flushNote}`;
  }catch(e){st.textContent=e.message;}finally{regBusy=false;}
 }
 document.querySelectorAll('.reg-presets button').forEach(btn=>btn.onclick=()=>{
  document.querySelectorAll('.reg-presets button').forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
  const m=+btn.dataset.bw;lastRtt=+btn.dataset.rtt;lastLoss=+btn.dataset.loss;
  bw.value=mbpsToSlider(m);runReg(m,lastRtt,lastLoss);
 });
 bw.oninput=()=>{const m=sliderToMbps(+bw.value);bwLbl.textContent=fmtBw(m);lastRtt=m<=0?999:m<0.12?360:m<0.5?180:m<2?80:20;lastLoss=m<=0?100:m<0.12?18:m<0.5?6:m<2?2:0;
  document.querySelectorAll('.reg-presets button').forEach(b=>b.setAttribute('aria-pressed','false'));
  clearTimeout(regTimer);regTimer=setTimeout(()=>runReg(m,lastRtt,lastLoss),160);};
 sel.onchange=()=>{const m=sliderToMbps(+bw.value);runReg(m,lastRtt,lastLoss);};
})();
