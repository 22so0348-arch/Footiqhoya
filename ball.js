/* ball.js - classical computer-vision ball tracker (no ML model).
   Input: RGBA image objects {data,width,height}. All distances are measured in pixels, then converted to
   metres using the ball's own apparent size (a football is ~0.22 m across) as the ruler. */
(function(root){
const BD=0.22,PI=Math.PI;
const med=a=>{if(!a.length)return 0;const s=a.slice().sort((x,y)=>x-y),m=s.length>>1;return s.length%2?s[m]:(s[m-1]+s[m])/2};
const mean=a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:0;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));

function Tracker(){this.cal=null;this.last=null;this.vel=[0,0];this.lastT=0}

/* distance in a luma-light YCbCr space: mostly colour, so it tolerates lighting changes */
function cd2(r,g,b,c){const Y=.299*r+.587*g+.114*b,cb=-.1687*r-.3313*g+.5*b,cr=.5*r-.4187*g-.0813*b,dy=Y-c.Y,db=cb-c.cb,dr=cr-c.cr;return .35*dy*dy+db*db+dr*dr}
function ycc(r,g,b){return{Y:.299*r+.587*g+.114*b,cb:-.1687*r-.3313*g+.5*b,cr:.5*r-.4187*g-.0813*b}}

/* Learn the ball from one tap: grow a region from the tapped point, check it is round, store colour and size. */
Tracker.prototype.calibrate=function(img,tx,ty){
 const w=img.width,h=img.height,d=img.data;tx=Math.round(tx);ty=Math.round(ty);
 if(tx<2||ty<2||tx>w-3||ty>h-3)return{ok:0,why:'Tap inside the picture, on the middle of the ball.'};
 let R=0,G=0,B=0,n=0;for(let y=-2;y<=2;y++)for(let x=-2;x<=2;x++){const p=((ty+y)*w+tx+x)*4;R+=d[p];G+=d[p+1];B+=d[p+2];n++}
 const seed=ycc(R/n,G/n,B/n),seen=new Uint8Array(w*h),st=[ty*w+tx],px=[];seen[ty*w+tx]=1;const lim=Math.max(w,h)*.12,T2=34*34;
 while(st.length){const i=st.pop(),x=i%w,y=(i/w)|0;px.push(i);if(px.length>w*h*.08)return{ok:0,why:'The area around the ball looks the same colour as the ball. Use a ball that contrasts with the ground or wall.'};
  [[1,0],[-1,0],[0,1],[0,-1]].forEach(([a,b])=>{const X=x+a,Y=y+b;if(X<0||Y<0||X>=w||Y>=h||Math.abs(X-tx)>lim||Math.abs(Y-ty)>lim)return;const j=Y*w+X;if(seen[j])return;seen[j]=1;const p=j*4;if(cd2(d[p],d[p+1],d[p+2],seed)<T2)st.push(j)})}
 if(px.length<25)return{ok:0,why:'The ball is too small or the tap missed it. Move the phone closer and tap the middle of the ball.'};
 let x0=w,x1=0,y0=h,y1=0,sx=0,sy=0;px.forEach(i=>{const x=i%w,y=(i/w)|0;x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);sx+=x;sy+=y});
 const bw=x1-x0+1,bh=y1-y0+1,fill=px.length/(bw*bh),asp=bw/bh;
 if(fill<.5||fill>.95||asp<.65||asp>1.55)return{ok:0,why:'I could not isolate a round ball there. Tap the middle of the ball against a plain background.'};
 let Rr=0,Gg=0,Bb=0;px.forEach(i=>{Rr+=d[i*4];Gg+=d[i*4+1];Bb+=d[i*4+2]});const c=ycc(Rr/px.length,Gg/px.length,Bb/px.length);
 let v=0;px.forEach(i=>{v+=cd2(d[i*4],d[i*4+1],d[i*4+2],c)});const rms=Math.sqrt(v/px.length);
 this.cal={Y:c.Y,cb:c.cb,cr:c.cr,tol:clamp(rms*2.2+12,20,50),A0:px.length};this.last=null;this.vel=[0,0];
 return{ok:1,x:sx/px.length,y:sy/px.length,r:Math.sqrt(px.length/PI)}};

Tracker.prototype.blobs=function(img){
 const w=img.width,h=img.height,d=img.data,c=this.cal,t2=c.tol*c.tol,m=new Uint8Array(w*h);
 for(let i=0,p=0;i<m.length;i++,p+=4)if(cd2(d[p],d[p+1],d[p+2],c)<t2)m[i]=1;
 const out=[],st=new Int32Array(w*h);
 for(let s=0;s<m.length;s++){if(!m[s])continue;let sp=0,a=0,x0=w,x1=0,y0=h,y1=0,sx=0,sy=0;st[sp++]=s;m[s]=0;
  while(sp){const i=st[--sp],x=i%w,y=(i/w)|0;a++;sx+=x;sy+=y;if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;
   if(x>0&&m[i-1]){m[i-1]=0;st[sp++]=i-1}if(x<w-1&&m[i+1]){m[i+1]=0;st[sp++]=i+1}if(y>0&&m[i-w]){m[i-w]=0;st[sp++]=i-w}if(y<h-1&&m[i+w]){m[i+w]=0;st[sp++]=i+w}}
  if(a<8)continue;const bw=x1-x0+1,bh=y1-y0+1;out.push({a,x:sx/a,y:sy/a,fill:a/(bw*bh),asp:bw/bh,r:Math.sqrt(a/PI)})}
 return out};

/* One frame: returns {f:1,x,y,r} when the ball is found, {f:0} otherwise. t in milliseconds. */
Tracker.prototype.process=function(img,t){
 const bl=this.blobs(img),A0=this.cal.A0,L=this.last,age=L?(t-this.lastT)/1000:99;let best=null,bs=1e9;
 for(const b of bl){if(b.a<Math.max(8,A0*.03)||b.a>A0*10||b.asp<.4||b.asp>2.5||b.fill<.4)continue;let s;
  if(L&&age<.6){const px=L.x+this.vel[0]*age,py=L.y+this.vel[1]*age,dd=Math.hypot(b.x-px,b.y-py),sp=Math.hypot(this.vel[0],this.vel[1]),gate=Math.max(4*L.r,sp*age*.6+3*L.r);if(dd>gate)continue;s=dd/gate+Math.abs(Math.log(b.a/L.a))*.3}
  else{if(b.a<A0*.25||b.a>A0*4||b.fill<.55||b.asp<.65||b.asp>1.55)continue;s=Math.abs(Math.log(b.a/A0))+(1-b.fill)}
  if(s<bs){bs=s;best=b}}
 if(!best)return{f:0};
 if(L&&age<.6&&age>0){const nv=[(best.x-L.x)/age,(best.y-L.y)/age];this.vel=[.5*this.vel[0]+.5*nv[0],.5*this.vel[1]+.5*nv[1]]}else this.vel=[0,0];
 this.last={x:best.x,y:best.y,r:best.r,a:best.a};this.lastT=t;return{f:1,x:best.x,y:best.y,r:best.r}};

/* ---------- attempt detection from the recorded track ----------
   pts: [{t(ms),f,x,y,r}] one per processed frame. opt.minPeak: minimum kick speed in ball-diameters/second. */
function segment(pts,opt){
 opt=opt||{};const minPeak=opt.minPeak||12,F=pts.filter(p=>p.f),att=[];let k=0;
 const Dm=(i,j)=>2*med(F.slice(i,j+1).map(p=>p.r));
 while(k<F.length-3){
  /* 1. find the ball at rest */
  let j=k,ok=false;while(j<F.length-1){j++;if(F[j].t-F[j-1].t>250){k=j;j=k;continue}if(F[j].t-F[k].t>=300){const D=Dm(k,j),mx=mean(F.slice(k,j+1).map(p=>p.x)),my=mean(F.slice(k,j+1).map(p=>p.y));if(F.slice(k,j+1).every(p=>Math.hypot(p.x-mx,p.y-my)<.7*D)){ok=true;break}else k++}}
  if(!ok)break;
  const D=Dm(k,j),rx=mean(F.slice(k,j+1).map(p=>p.x)),ry=mean(F.slice(k,j+1).map(p=>p.y));
  /* 2. wait for the ball to leave the rest position */
  let m=j+1;while(m<F.length&&Math.hypot(F[m].x-rx,F[m].y-ry)<1.2*D)m++;
  if(m>=F.length)break;
  /* ball reappeared somewhere else after a gap: it was moved by hand, so that is a new rest position */
  if(F[m].t-F[m-1].t>250){k=m;continue}
  /* 3. follow the flight */
  const s=m-1,fl=[F[s]];let e=m,still=null,bad=false;
  for(;e<F.length;e++){const a=F[e-1],b=F[e],dt=(b.t-a.t)/1000;if(dt>.35)break;const dd=Math.hypot(b.x-a.x,b.y-a.y),Dl=Math.max(2*Math.min(a.r,b.r),2);
   if(dd/Dl>8){bad=true;break}fl.push(b);const sp=dd/Dl/dt;
   if(sp<1.2){if(still==null)still=a.t;else if(b.t-still>=300)break}else still=null;
   if(b.t-F[s].t>6000)break}
  const next=Math.max(e,m+1);
  const sp=[];for(let i=1;i<fl.length;i++){const a=fl[i-1],b=fl[i],dt=(b.t-a.t)/1000||.033;sp.push(Math.hypot(b.x-a.x,b.y-a.y)/Math.max(2*(a.r+b.r)/2,2)/dt)}
  const sm=sp.map((v,i)=>med(sp.slice(Math.max(0,i-1),i+2))),early=sm.filter((v,i)=>fl[i+1].t-fl[0].t<1000),peak=early.length?Math.max(...early):0;
  if(!bad&&fl.length>=4&&peak>=minPeak)att.push({t0:F[s].t,t1:fl[fl.length-1].t,pts:fl,D0:D,peakD:peak,rest:{x:rx,y:ry}});
  k=next;
 }
 return att}

/* ---------- metrics for each attempt ----------
   o.target: {x0,y0,x1,y1} in the same pixel space (optional). o.side: camera is side-on, so lateral speed and distance are meaningful. */
function measure(a,o){
 o=o||{};const P=a.pts,n=P.length,rEnd=med(P.slice(-3).map(p=>p.r)),mpp=BD/(2*rEnd),r0=med(P.slice(0,4).map(p=>p.r)),mp0=BD/(2*r0);
 const endX=mean(P.slice(-2).map(p=>p.x)),endY=mean(P.slice(-2).map(p=>p.y));
 const res={t:a.t0,peakMs:r1(a.peakD*BD),nPts:n,endX,endY};
 if(o.side){let path=0;for(let i=1;i<n;i++)path+=Math.hypot(P[i].x-P[i-1].x,P[i].y-P[i-1].y)*BD/(P[i].r+P[i-1].r);res.distM=r1(path);
  const q=P[Math.min(4,n-1)];res.angle=Math.round(Math.atan2(-(q.y-P[0].y),q.x-P[0].x)*180/PI)}
 if(o.target){const T=o.target,cx=(T.x0+T.x1)/2,cy=(T.y0+T.y1)/2,hw=(T.x1-T.x0)/2,hh=(T.y1-T.y0)/2,rr=rEnd*.5;
  res.hit=endX>=T.x0-rr&&endX<=T.x1+rr&&endY>=T.y0-rr&&endY<=T.y1+rr;
  const dx=Math.max(0,Math.abs(endX-cx)-hw),dy=Math.max(0,Math.abs(endY-cy)-hh);res.outsideCm=Math.round(Math.hypot(dx,dy)*mpp*100);
  res.centreCm=Math.round(Math.hypot(endX-cx,endY-cy)*mpp*100);res.norm=Math.hypot(endX-cx,endY-cy)/Math.max(Math.hypot(hw,hh),1)}
 return res}
function r1(v){return Math.round(v*10)/10}

/* ---------- close control: how near the ball stays to the feet. frames: [{ball:{x,y,r}|null, ank:[[x,y],[x,y]]|null, leg:px}] ---------- */
function closeControl(fr){
 const v=fr.filter(f=>f.ball&&f.ank&&f.leg>5);if(v.length<20)return null;
 const d=v.map(f=>Math.min(Math.hypot(f.ball.x-f.ank[0][0],f.ball.y-f.ank[0][1]),Math.hypot(f.ball.x-f.ank[1][0],f.ball.y-f.ank[1][1]))/f.leg);
 const within=d.filter(x=>x<=.8).length/d.length;return{n:v.length,within:within,median:med(d),score:r1(clamp(within,0,1)*10)}}

function quality(pts){return pts.length?pts.filter(p=>p.f).length/pts.length:0}
const api={Tracker,segment,measure,closeControl,quality,BD};
if(typeof module!=='undefined')module.exports=api;else root.Ball=api;
})(typeof self!=='undefined'?self:this);
