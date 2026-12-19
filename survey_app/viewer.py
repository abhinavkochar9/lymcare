"""
Synchronized multi-modal case viewer (HTML/JS component).

Renders, on one page and locked to a single playhead:
  * patient exercise video and the expert demonstration, side by side
  * post-trial pain map
  * shoulder-elevation and elbow-flexion traces, patient vs expert
  * 6-channel EMG envelopes, paired affected / non-affected per muscle
  * wrist trajectory plot with a moving marker

Every chart's x-axis is NORMALIZED TRIAL PROGRESS, 0-100%, with gridlines and
labels, so patient and expert are comparable despite different durations.

READABILITY - why the traces are smoothed for display
2D pose landmarks carry per-frame jitter. On a representative trial the elbow
signal reverses direction 224 times across 672 frames while the underlying
movement is a handful of clean excursions. Drawn raw at roughly one sample per
pixel that produces a dense vertical hash rather than a curve - which is exactly
what Dr. Lee saw in the first version. A centred moving average (5% of the trial)
removes the jitter and leaves the movement pattern intact. The smoothing is for
DISPLAY ONLY; every analysis in revision/scripts/ works from the raw signals.

The patient video is the time master: its `timeupdate` drives the playhead, and
the expert video is slaved to the same fractional position.

Streamlit cannot do this with st.video (playback time never reaches Python), so
this is a self-contained HTML component with the data inlined as JSON and the
videos as data URIs.
"""
import json
import streamlit.components.v1 as components

HTML = r"""
<div id="root" style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;color:#e8eef2;">
<style>
  #root *{box-sizing:border-box;}
  /* Media row is sized to the MEDIA, not to the column. The clips are portrait
     480x640: at full column width a video renders ~750px tall, which was what
     pushed the charts off the bottom of the iframe. Capped by height instead. */
  .grid{display:flex;gap:10px;align-items:stretch;flex-wrap:wrap;}
  .pane{background:#16232c;border:1px solid #263a46;border-radius:8px;padding:9px 10px 10px;}
  .pane h4{margin:0 0 7px;font-size:12px;font-weight:600;color:#8fb3c4;
           text-transform:uppercase;letter-spacing:.06em;}
  .vpane{flex:0 0 auto;}
  .pmpane{flex:0 0 auto;}
  .howto{flex:1 1 210px;min-width:190px;}
  video{max-height:250px;width:auto;border-radius:5px;background:#000;display:block;}
  img.pm{max-height:250px;width:auto;border-radius:5px;background:#fff;display:block;}
  .ctl{display:flex;gap:10px;align-items:center;margin:11px 0;flex-wrap:wrap;}
  button{background:#0d7a6f;color:#fff;border:0;border-radius:6px;padding:8px 16px;
         font-size:13px;font-weight:600;cursor:pointer;}
  button:hover{opacity:.88;}
  #scrub{flex:1;min-width:220px;accent-color:#0d7a6f;}
  #tlabel{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:#9db6c4;min-width:96px;}
  canvas{width:100%;display:block;background:#111d25;border-radius:6px;}
  .charts{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:6px;}
  .full{grid-column:1/-1;}
  .lg{display:flex;gap:13px;flex-wrap:wrap;font-size:11px;color:#9db6c4;margin-top:5px;}
  .sw{display:inline-block;width:13px;height:3px;margin-right:5px;vertical-align:middle;}
  .sw.d{height:0;border-top:2px dashed currentColor;}
  .note{font-size:11px;color:#7f97a4;margin-top:8px;line-height:1.55;}
  .caveat{background:#1d2a20;border-left:3px solid #4f8f5f;border-radius:5px;
          padding:8px 11px;font-size:11.5px;color:#a9c2b0;line-height:1.55;margin-top:6px;}
</style>

<div class="grid">
  <div class="pane vpane"><h4>Patient</h4><video id="pv" playsinline preload="auto"></video></div>
  <div class="pane vpane"><h4>Expert reference</h4><video id="ev" playsinline muted preload="auto"></video></div>
  <div class="pane pmpane"><h4>Post-trial pain map</h4><img class="pm" id="pm"/></div>
  <div class="pane howto"><h4>How to read this</h4>
    <div class="note" style="margin-top:0">The <b>pain map</b> was completed AFTER the
    whole trial. It does not localise pain to a repetition or movement phase.<br><br>
    Every panel below shares one playhead on <b>normalized trial progress</b>, so the
    patient and the expert are comparable despite different durations.<br><br>
    The streams have no common clock and the video and EMG recordings do not reliably
    cover the same window, so alignment is approximate. Compare the trial as a whole
    &mdash; <b>do not read precise timing off it</b>.<br><br>
    Traces are lightly smoothed for legibility; the analyses use raw signals.</div></div>
</div>

<div class="ctl">
  <button id="play">&#9654; Play both</button>
  <input type="range" id="scrub" min="0" max="1000" value="0"/>
  <span id="tlabel">0% &middot; 0.0s</span>
  <label style="font-size:12px;color:#9db6c4;">
    <input type="checkbox" id="loop" checked/> loop</label>
</div>

<div class="charts">
  <div class="pane full"><h4>Shoulder elevation (deg) &mdash; trial progress 0&ndash;100%</h4>
    <canvas id="c_sh" height="150"></canvas>
    <div class="lg"><span style="color:#4fd1c0"><i class="sw" style="background:#4fd1c0"></i>Patient R</span>
      <span style="color:#7fd4ff"><i class="sw" style="background:#7fd4ff"></i>Patient L</span>
      <span style="color:#e8a077"><i class="sw d"></i>Expert R</span>
      <span style="color:#c9a3d4"><i class="sw d"></i>Expert L</span></div></div>

  <div class="pane full"><h4>Elbow flexion (deg) &mdash; trial progress 0&ndash;100%</h4>
    <canvas id="c_el" height="150"></canvas>
    <div class="lg"><span style="color:#4fd1c0"><i class="sw" style="background:#4fd1c0"></i>Patient R</span>
      <span style="color:#7fd4ff"><i class="sw" style="background:#7fd4ff"></i>Patient L</span>
      <span style="color:#e8a077"><i class="sw d"></i>Expert R</span>
      <span style="color:#c9a3d4"><i class="sw d"></i>Expert L</span></div></div>

  <div class="pane full"><h4>EMG &mdash; relative activation (% of session peak)</h4>
    <div id="emgwrap"></div>
    <div class="caveat"><b>Relative activation only.</b> MVIC was not collected, so these
    amplitudes have no absolute reference: they are a percentage of this participant's own
    highest activation in this session. Do not judge an amplitude as high, low, or abnormal,
    and do not compare magnitudes between participants. Affected and non-affected channels
    are normalized independently, so the gap between the two lines is not a true bilateral
    amplitude ratio.</div></div>

  <div class="pane"><h4>Wrist trajectory &mdash; right</h4><canvas id="c_wr" height="140"></canvas></div>
  <div class="pane"><h4>Wrist trajectory &mdash; left</h4><canvas id="c_wl" height="140"></canvas></div>
</div>
</div>

<script>
const D = __DATA__;
const pv=document.getElementById('pv'), ev=document.getElementById('ev');
const scrub=document.getElementById('scrub'), tlab=document.getElementById('tlabel');
if(D.patient_video) pv.src=D.patient_video; else pv.outerHTML="<div style='color:#8fa'>no patient video</div>";
if(D.expert_video) ev.src=D.expert_video; else ev.outerHTML="<div style='color:#8fa'>no expert video</div>";
if(D.painmap) document.getElementById('pm').src=D.painmap;

let frac=0;

/* ---- display smoothing: centred moving average over 5% of the trial ------- */
function smooth(a){
  if(!a || a.length<9) return a;
  const w=Math.max(3,Math.round(a.length*0.05)|1), h=(w-1)/2, out=new Array(a.length);
  for(let i=0;i<a.length;i++){
    let s=0,n=0;
    for(let j=Math.max(0,i-h);j<=Math.min(a.length-1,i+h);j++){s+=a[j];n++;}
    out[i]=s/n;
  }
  return out;
}
const SM=new Map();
function sm(a){ if(!a) return a; if(!SM.has(a)) SM.set(a,smooth(a)); return SM.get(a); }

/* ---- EMG: one panel per muscle, affected vs non-affected paired ---------- */
const MUSCLES=[["DELTOID","Deltoid"],["BICEPS","Biceps"],["FOREARM","Forearm"]];
const CA='#4fd1c0', CN='#e8a077';
if(D.emg){
  document.getElementById('emgwrap').innerHTML=MUSCLES.map(([k,lab])=>
    `<div style="margin-bottom:7px">
       <div style="font-size:11px;color:#8fb3c4;margin:2px 0 3px">${lab}
         <span style="color:${CA};margin-left:10px">&#9644; affected</span>
         <span style="color:${CN};margin-left:8px">&#9644; non-affected</span></div>
       <canvas id="emg_${k}" height="70"></canvas></div>`).join('');
}

function fit(cv){
  const d=window.devicePixelRatio||1;
  const W=cv.getBoundingClientRect().width, H=parseInt(cv.getAttribute('height'));
  cv.width=Math.max(1,Math.round(W*d)); cv.height=Math.round(H*d);
  const x=cv.getContext('2d'); x.setTransform(d,0,0,d,0,0);
  return {ctx:x,W:W,H:H};
}

/* ---- one time-series panel on a 0-100% x-axis ---------------------------- */
function series(cv,sets,opt){
  opt=opt||{};
  const f=fit(cv); if(!f) return;
  const ctx=f.ctx, W=f.W, H=f.H;
  ctx.clearRect(0,0,W,H);
  const L=34, R=6, T=8, B=18;              // margins: room for axis labels
  const pw=W-L-R, ph=H-T-B;
  const drawn=sets.filter(s=>s.d&&s.d.length);
  if(!drawn.length){ctx.fillStyle='#678';ctx.font='11px sans-serif';ctx.fillText('no data',L,T+16);return;}

  let lo,hi;
  if(opt.y0!=null){lo=opt.y0;hi=opt.y1;}
  else{
    const all=drawn.flatMap(s=>sm(s.d));
    lo=Math.min.apply(null,all); hi=Math.max.apply(null,all);
    const m=(hi-lo)*0.08||1; lo-=m; hi+=m;
  }
  if(hi-lo<1e-6) hi=lo+1;

  ctx.strokeStyle='#22323d'; ctx.lineWidth=1; ctx.fillStyle='#6d8695';
  ctx.font='10px ui-monospace'; ctx.textBaseline='middle';
  const NG = ph<70 ? 2 : 4;        // short panels: fewer gridlines, or labels collide
  for(let i=0;i<=NG;i++){                                   // horizontal gridlines
    const y=T+ph*i/NG, v=hi-(hi-lo)*i/NG;
    ctx.beginPath();ctx.moveTo(L,y);ctx.lineTo(L+pw,y);ctx.stroke();
    ctx.textAlign='right'; ctx.fillText(v.toFixed(0),L-5,y);
  }
  ctx.textAlign='center'; ctx.textBaseline='top';
  for(let p=0;p<=100;p+=25){                                // x-axis: trial progress
    const x=L+pw*p/100;
    ctx.strokeStyle='#1c2a33';ctx.beginPath();ctx.moveTo(x,T);ctx.lineTo(x,T+ph);ctx.stroke();
    ctx.fillStyle='#6d8695'; ctx.fillText(p+'%',x,T+ph+4);
  }

  drawn.forEach(s=>{
    const d=sm(s.d);
    ctx.strokeStyle=s.c; ctx.lineWidth=s.w||2;
    ctx.setLineDash(s.dash?[5,4]:[]);
    ctx.beginPath();
    for(let i=0;i<d.length;i++){
      const x=L+pw*i/(d.length-1), y=T+ph*(1-(d[i]-lo)/(hi-lo));
      i?ctx.lineTo(x,y):ctx.moveTo(x,y);
    }
    ctx.stroke();
  });
  ctx.setLineDash([]);

  const px=L+pw*frac;                                       // shared playhead
  ctx.strokeStyle='#ff5f56'; ctx.lineWidth=1.5;
  ctx.beginPath();ctx.moveTo(px,T);ctx.lineTo(px,T+ph);ctx.stroke();
}

function traj(cv,pw_,ew,side){
  const f=fit(cv); if(!f) return;
  const ctx=f.ctx, W=f.W, H=f.H;
  ctx.clearRect(0,0,W,H);
  const P=pw_?pw_[side]:null, E=ew?ew[side]:null;
  if(!P){ctx.fillStyle='#678';ctx.font='11px sans-serif';ctx.fillText('no data',10,20);return;}
  const PX=sm(P.x),PY=sm(P.y),EX=E?sm(E.x):null,EY=E?sm(E.y):null;
  const xs=PX.concat(EX||[]), ys=PY.concat(EY||[]);
  const xlo=Math.min.apply(null,xs),xhi=Math.max.apply(null,xs);
  const ylo=Math.min.apply(null,ys),yhi=Math.max.apply(null,ys);
  const sx=v=>12+(W-24)*(v-xlo)/((xhi-xlo)||1);
  const sy=v=>H-12-(H-24)*(v-ylo)/((yhi-ylo)||1);
  if(EX){ctx.strokeStyle='#e8a07788';ctx.lineWidth=1.8;ctx.setLineDash([5,4]);ctx.beginPath();
    for(let i=0;i<EX.length;i++){i?ctx.lineTo(sx(EX[i]),sy(EY[i])):ctx.moveTo(sx(EX[i]),sy(EY[i]));}
    ctx.stroke();ctx.setLineDash([]);}
  ctx.strokeStyle='#4fd1c0';ctx.lineWidth=2;ctx.beginPath();
  for(let i=0;i<PX.length;i++){i?ctx.lineTo(sx(PX[i]),sy(PY[i])):ctx.moveTo(sx(PX[i]),sy(PY[i]));}
  ctx.stroke();
  const k=Math.min(PX.length-1,Math.round(frac*(PX.length-1)));
  ctx.fillStyle='#ff5f56';ctx.beginPath();ctx.arc(sx(PX[k]),sy(PY[k]),5,0,7);ctx.fill();
}

function draw(){
  const ap=D.angles_patient, ae=D.angles_expert;
  series(document.getElementById('c_sh'),[
    {d:ap&&ap.R_shoulder,c:'#4fd1c0'},{d:ap&&ap.L_shoulder,c:'#7fd4ff'},
    {d:ae&&ae.R_shoulder,c:'#e8a077',w:1.6,dash:1},
    {d:ae&&ae.L_shoulder,c:'#c9a3d4',w:1.6,dash:1}]);
  series(document.getElementById('c_el'),[
    {d:ap&&ap.R_elbow,c:'#4fd1c0'},{d:ap&&ap.L_elbow,c:'#7fd4ff'},
    {d:ae&&ae.R_elbow,c:'#e8a077',w:1.6,dash:1},
    {d:ae&&ae.L_elbow,c:'#c9a3d4',w:1.6,dash:1}]);
  if(D.emg){
    // shared 0-100% y-scale across muscles so panels stay comparable
    MUSCLES.forEach(([k])=>{
      const cv=document.getElementById('emg_'+k); if(!cv) return;
      series(cv,[{d:D.emg[k+'_Affected'],c:CA,w:1.8},
                 {d:D.emg[k+'_NonAffected'],c:CN,w:1.8}],{y0:0,y1:100});
    });
  }
  traj(document.getElementById('c_wr'),D.wrist_patient,D.wrist_expert,'R');
  traj(document.getElementById('c_wl'),D.wrist_patient,D.wrist_expert,'L');
}

function setFrac(f,seek){
  frac=Math.max(0,Math.min(1,f));
  scrub.value=Math.round(frac*1000);
  if(seek && pv.duration) pv.currentTime=frac*pv.duration;
  if(ev.duration) ev.currentTime=frac*ev.duration;      // expert slaved to same fraction
  tlab.textContent=Math.round(frac*100)+'% · '+
    (pv.duration?(frac*pv.duration).toFixed(1):'0.0')+'s';
  draw();
}

pv.addEventListener('timeupdate',()=>{ if(pv.duration) setFrac(pv.currentTime/pv.duration,false); });
pv.addEventListener('loadedmetadata',draw);
ev.addEventListener('loadedmetadata',draw);
pv.addEventListener('ended',()=>{ if(document.getElementById('loop').checked){ pv.currentTime=0; pv.play(); } });
scrub.addEventListener('input',()=>setFrac(scrub.value/1000,true));
document.getElementById('play').addEventListener('click',()=>{
  const b=document.getElementById('play');
  if(pv.paused){pv.play(); if(ev.play) ev.play(); b.innerHTML='&#10074;&#10074; Pause';}
  else{pv.pause(); if(ev.pause) ev.pause(); b.innerHTML='&#9654; Play both';}
});
window.addEventListener('resize',draw);
// Canvases have no width until layout settles inside the Streamlit iframe.
requestAnimationFrame(()=>{draw(); setTimeout(draw,120);});
</script>
"""


def render_sync_viewer(payload, height=1400):
    """Render the synchronized viewer for one case.

    `height` must match the real content height: components.html gives the iframe
    a FIXED height, so anything taller disappears behind an inner scrollbar. The
    first version declared 1560 against ~2145px of content and silently hid 585px
    of it. Content is now ~1375px; keep this in step with the canvas heights and
    the 250px media cap above."""
    html = HTML.replace("__DATA__", json.dumps(payload))
    components.html(html, height=height, scrolling=True)
