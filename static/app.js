'use strict';
const $ = id => document.getElementById(id);
const S = {
  schema:null, config:{}, pending:{}, status:null, activeSource:null,
  runId:null, report:null, art:{}, selected:null, solve:null,
  tab:0, viewMode:'rgb', cloudView:'raw', rulesFilter:{view:'all',status:'all'},
  selectedId:null, viewer:null,
  cam:{az:-0.62, el:0.62, zoom:1},
};
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function api(path, body){
  const res = await fetch(path, body ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : undefined);
  const data = await res.json().catch(()=>({error:res.statusText}));
  if(!res.ok) throw Error(data.error || data.detail || res.statusText);
  return data;
}
function err(e){ const el=$('error'); el.textContent = e ? (e.message||e) : ''; el.hidden = !e; }
let _busyDepth = 0;
function setBusy(on){
  _busyDepth = Math.max(0, _busyDepth + (on ? 1 : -1));
  const busy = _busyDepth > 0; S.busy = busy;
  ['load-kinect','load-offline','rerun','save-config','reset-config'].forEach(id=>{ const b=$(id); if(b) b.disabled = busy; });
  const lk = $('load-kinect'); if(lk) lk.textContent = busy ? 'Loading…' : 'Load Target + Scene';
}
function setBanner({title=null, state=null, elapsed=null, progress=null, error=null}={}){
  const el = $('run-banner'); el.hidden = false;
  if(title !== null) $('run-banner-title').textContent = title;
  if(state !== null){
    el.className = 'run-banner ' + state;
    const pill = $('run-banner-state');
    pill.textContent = state.toUpperCase();
    pill.className = 'pill ' + (state==='failed' ? 'bad' : (state==='complete' ? 'ok' : 'live'));
  }
  if(elapsed !== null) $('run-banner-elapsed').textContent = elapsed;
  if(progress !== null){ const p = $('run-banner-progress'); p.hidden = !progress; p.textContent = progress || ''; }
  if(error !== null){ const e = $('run-banner-error'); e.hidden = !error; e.textContent = error || ''; }
  if(state === 'failed'){ try{ el.scrollIntoView({block:'nearest'}); }catch{} }
}
function hex(rgb){ const [r,g,b]=rgb||[120,242,172]; return '#'+[r,g,b].map(x=>Math.max(0,Math.min(255,Math.round(x))).toString(16).padStart(2,'0')).join(''); }
function fmt(v){ return (v==null||!isFinite(v)) ? '—' : Number(v).toFixed(1); }

async function loadStatus(){
  try{
    const st = await api('/api/status'); S.status = st; S.activeSource = st.active_source;
    renderStatus();
    $('source-info').textContent = st.active_source ? `Source: ${st.active_source.kind} ${st.active_source.object_file||st.active_source.scene||''}` : 'No source loaded';
  }catch(e){ err(e); }
}
function renderStatus(){
  const st = S.status; if(!st) return;
  const k = $('pill-kinect'), d = $('pill-delta'), m = $('pill-mode');
  k.textContent = 'Kinect: ' + (st.kinect.reachable ? 'online' : 'offline'); k.className = 'pill ' + (st.kinect.reachable?'ok':'bad');
  d.textContent = 'Delta: ' + (st.delta.reachable ? (st.delta.backend||'online') : 'offline'); d.className = 'pill ' + (st.delta.reachable?'ok':'bad');
  m.textContent = st.allow_live ? 'LIVE' : 'SAFE'; m.className = 'pill ' + (st.allow_live?'live':'');
}

async function loadSchema(){
  S.schema = await api('/api/config/schema');
  const cur = await api('/api/config/current'); S.config = cur.config || {};
  renderConfig();
}
function renderConfig(){
  const sc = S.schema; if(!sc) return;
  const titles = {point_cloud:'Point Cloud & Upsampling', projection:'View Projection', grasp2d:'2D Grasp Generation', grasp3d:'3D Pose & Gripper', rules:'3D Validation Rules', clutter:'Clutter Collision', general:'General'};
  $('config-groups').innerHTML = sc.groups.map(g=>{
    const rows = Object.entries(sc.params).filter(([k,m])=>m.group===g && k!=='disabled_rules').map(([k,m])=>paramRow(k,m)).join('');
    return `<details class="group" open><summary>${esc(titles[g]||g)}</summary>${rows}</details>`;
  }).join('');
  $('config-groups').querySelectorAll('[data-key]').forEach(el=>el.addEventListener('input', ()=>onParamInput(el)));
  renderRules();
}
function paramRow(key, m){
  const val = (key in S.pending) ? S.pending[key] : S.config[key];
  const tip = `<span class="tip" title="${esc(m.tooltip||'')}">ⓘ</span>`;
  if(m.choices) return `<label class="param"><span class="pname">${esc(m.label)} ${tip}</span><select data-key="${key}">${m.choices.map(c=>`<option ${c===val?'selected':''}>${esc(c)}</option>`).join('')}</select></label>`;
  if(typeof m.default === 'boolean') return `<label class="param chk"><input type="checkbox" data-key="${key}" ${val?'checked':''}><span>${esc(m.label)}</span> ${tip}</label>`;
  const mn = m.min!=null?` min="${m.min}"`:'', mx = m.max!=null?` max="${m.max}"`:'', stp = m.step!=null?` step="${m.step}"`:'';
  const range = (m.min!=null && m.max!=null) ? `<input type="range" data-key="${key}" min="${m.min}" max="${m.max}" step="${m.step||((m.max-m.min)/100)}" value="${val}">` : '';
  return `<label class="param"><span class="pname">${esc(m.label)} ${m.unit?`<em>${esc(m.unit)}</em>`:''} ${tip}</span><input type="number" data-key="${key}" value="${val}"${mn}${mx}${stp}>${range}</label>`;
}
function onParamInput(el){
  const key = el.dataset.key, m = S.schema.params[key];
  const val = m.choices ? el.value : (typeof m.default==='boolean' ? el.checked : Number(el.value));
  S.pending[key] = val;
  document.querySelectorAll(`[data-key="${key}"]`).forEach(o=>{ if(o!==el){ if(o.type==='checkbox') o.checked=val; else o.value=val; }});
}
function renderRules(){
  const dis = new Set((S.pending.disabled_rules ?? S.config.disabled_rules) || []);
  $('rule-toggles').innerHTML = '<h4>Validation rules (R01–R09)</h4>' + S.schema.rule_ids.map(rid=>
    `<label class="chk"><input type="checkbox" data-rule="${rid}" ${dis.has(rid)?'':'checked'}><b>${rid}</b> ${esc(S.schema.rule_titles[rid]||'')}</label>`).join('');
  $('rule-toggles').querySelectorAll('[data-rule]').forEach(cb=>cb.addEventListener('change', ()=>{
    const s = new Set((S.pending.disabled_rules ?? S.config.disabled_rules) || []);
    if(cb.checked) s.delete(cb.dataset.rule); else s.add(cb.dataset.rule);
    S.pending.disabled_rules = [...s];
  }));
}

async function initSource(){
  document.querySelectorAll('input[name=srcmode]').forEach(r=>r.addEventListener('change', ()=>{
    const kin = document.querySelector('input[name=srcmode]:checked').value==='kinect';
    $('src-kinect').hidden = !kin; $('src-offline').hidden = kin;
    if(!kin) loadOfflineFiles(); else loadWorkspaces();
  }));
  $('kinect-workspace').addEventListener('change', ()=>loadScenes($('kinect-workspace').value));
  $('load-kinect').addEventListener('click', ()=>doFetch({mode:'kinect', workspace:$('kinect-workspace').value, scene:$('kinect-scene').value, object_id:Number($('kinect-object').value||1)}));
  $('load-offline').addEventListener('click', ()=>doFetch({mode:'offline', object:$('offline-object').value, scene:$('offline-scene').value||null, auto_mm_scale:$('offline-automm').checked}));
  loadWorkspaces(); loadOfflineFiles();
}
async function loadWorkspaces(){
  try{ const {workspaces} = await api('/api/kinect/workspaces'); $('kinect-workspace').innerHTML = workspaces.map(w=>`<option value="${esc(w.id)}">${esc(w.name)}</option>`).join(''); if(workspaces.length) loadScenes(workspaces[0].id); }catch(e){}
}
async function loadScenes(ws){
  if(!ws) return;
  try{ const {scenes} = await api('/api/kinect/scenes?workspace='+encodeURIComponent(ws)); $('kinect-scene').innerHTML = scenes.map(s=>`<option value="${esc(s.id)}">${esc(s.name)}</option>`).join(''); }catch(e){}
}
async function loadOfflineFiles(){
  try{ const {files} = await api('/api/offline/files'); const opts = files.map(f=>`<option value="${esc(f.name)}">${esc(f.name)}</option>`).join(''); $('offline-object').innerHTML = opts || '<option value="">(none in data/)</option>'; $('offline-scene').innerHTML = '<option value="">(no scene)</option>' + opts; }catch(e){ err(e); }
}
async function doFetch(body){
  setBusy(true);
  try{
    err(null);
    const msg = body.mode === 'kinect'
      ? `Fetching target + scene for object ${body.object_id} from KinectLab…`
      : 'Loading offline files…';
    setBanner({title:'Load source', state:'queued', elapsed:'', progress:msg, error:''});
    const {active_source} = await api('/api/pipeline/fetch', body);
    S.activeSource = active_source;
    $('source-info').textContent = `Source: ${active_source.kind} (${active_source.object_file||active_source.scene||''})`;
    await loadStatus();
  }catch(e){
    setBanner({title:'Load source', state:'failed', elapsed:'', progress:'', error:String(e.message||e)});
    err(e); setBusy(false);
    return;
  }
  setBusy(false);
  await runPipeline();
}

async function runPipeline(){
  setBusy(true);
  try{
    err(null);
    const body = {};
    if(Object.keys(S.pending).length) body.overrides = S.pending;
    setBanner({title:'Pipeline', state:'queued', elapsed:'', progress:'queued', error:''});
    const {run_id} = await api('/api/pipeline/run', body);
    S.runId = run_id; S.report = null; S.art = {};
    S.selected = null; S.selectedId = null; S.solve = null;
    setBanner({title:`Run ${run_id}`, state:'queued', elapsed:'', progress:'launching worker…', error:''});
    renderTabs(); renderTab();
    await pollRun(run_id);
  }catch(e){
    const b = $('run-banner');
    const alreadyFailed = !b.hidden && b.classList.contains('failed');
    if(!alreadyFailed){ setBanner({title:'Pipeline failed', state:'failed', elapsed:'', progress:'', error:String(e.message||e)}); }
    else $('error').hidden = true;
  }finally{ setBusy(false); }
}
async function pollRun(run_id){
  const t0 = Date.now();
  for(let i=0;i<1500;i++){
    const st = await api(`/api/pipeline/${run_id}/status`);
    const elapsed = ((Date.now() - t0)/1000).toFixed(1) + ' s';
    if(st.state === 'complete'){
      setBanner({title:`Run ${run_id}`, state:'complete', elapsed:`finished in ${elapsed}`,
                 progress:st.progress || 'pipeline complete', error:''});
      await loadReport(run_id); return st;
    }
    if(st.state === 'failed'){
      const tail = (st.stderr_tail || []).slice(-20);
      const msg = st.error || `worker exited with code ${st.returncode}`;
      const detail = tail.length
        ? `${msg}\n\n--- worker stderr (last ${tail.length} lines) ---\n${tail.join('\n')}`
        : msg;
      setBanner({title:`Run ${run_id}`, state:'failed', elapsed:`${elapsed}`,
                 progress:st.progress || '', error:detail});
      throw Error(msg);
    }
    setBanner({title:`Run ${run_id}`, state:st.state || 'running', elapsed,
               progress:st.progress || 'starting worker…', error:''});
    await new Promise(r=>setTimeout(r, 700));
  }
  setBanner({title:`Run ${run_id}`, state:'failed', elapsed:'', progress:'', error:'Pipeline timed out after 1500 polls.'});
  throw Error('Pipeline timed out');
}
async function loadReport(run_id){
  const report = await api(`/api/pipeline/${run_id}/report`); S.report = report;
  const get = async n => { try{ return await api(`/api/artifacts/${run_id}/${n}`); }catch{ return null; } };
  S.art = { s0: await get('s0_clouds.json'), s3: await get('s3_grasps.json'), s4: await get('s4_grasps.json'), s5g: await get('s5_grasps.json'), s5c: await get('s5_clutter.json') };
  renderTabs(); renderTab();
}

const TABS = [{id:0,label:'0 Cloud'},{id:1,label:'1 Views'},{id:2,label:'2 2D Grasps'},{id:3,label:'3 Raw 3D'},{id:4,label:'4 Rules'},{id:5,label:'5 Clutter'},{id:6,label:'6 Execute'}];
function tabBadge(id){
  const r = S.report; if(!r) return '';
  if(id===0) return r.stage0 ? r.stage0.upsampled.point_count : '';
  if(id===1) return 9;
  if(id===2) return r.stage2 ? r.stage2.total_2d : '';
  if(id===3) return r.stage3 ? r.stage3.reconstructed : '';
  if(id===4) return r.stage4 ? r.stage4.survivor_count : '';
  if(id===5) return r.stage5 ? (r.stage5.status==='skipped'?'skip':r.stage5.results.filter(x=>x.is_free).length+'/'+r.stage5.results.length) : '';
  if(id===6) return S.selected ? S.selected.id : '';
  return '';
}
function renderTabs(){
  $('tabs').innerHTML = TABS.map(t=>`<button class="tab ${t.id===S.tab?'active':''}" data-tab="${t.id}">${esc(t.label)}<span class="badge">${esc(tabBadge(t.id))}</span></button>`).join('');
  $('tabs').querySelectorAll('[data-tab]').forEach(b=>b.addEventListener('click', ()=>{ S.tab = Number(b.dataset.tab); renderTabs(); renderTab(); }));
}
function renderTab(){
  const el = $('tab-content');
  if(S.viewer){ try{ S.viewer.destroy && S.viewer.destroy(); }catch{} S.viewer = null; }
  if(!S.report){ el.innerHTML = `<div class="notice">${S.busy ? 'Running pipeline… live progress is shown in the banner above the tabs.' : 'Load a source and run the pipeline to populate the tabs.'}</div>`; return; }
  const r = S.report;
  [tab0,tab1,tab2,tab3,tab4,tab5,tab6][S.tab](el, r);
}

// ---- 3D viewer (custom Canvas 2D projector) ----
const DEFAULT_CAM = {az:-0.62, el:0.62, zoom:1};
class Orbit3D {
  constructor(canvas, clouds, grasps, opts={}){
    this.cv = canvas; this.ctx = canvas.getContext('2d');
    this.clouds = clouds || []; this.grasps = grasps || [];
    this.highlight = (opts.highlight == null || opts.highlight === '') ? null : String(opts.highlight);
    this.cam = opts.cam || {az:DEFAULT_CAM.az, el:DEFAULT_CAM.el, zoom:DEFAULT_CAM.zoom};
    this._fit(); this._bind(); this.draw();
  }
  setHighlight(id){
    const next = (id == null || id === '') ? null : String(id);
    if(next === this.highlight) return;
    this.highlight = next; this.draw();
  }
  _fit(){
    let lo=[Infinity,Infinity,Infinity], hi=[-Infinity,-Infinity,-Infinity];
    const add = p => { for(let i=0;i<3;i++){ if(p[i]<lo[i]) lo[i]=p[i]; if(p[i]>hi[i]) hi[i]=p[i]; } };
    for(const c of this.clouds) for(const p of c.points) add(p);
    for(const g of this.grasps) for(const s of (g.segments_world||[])){ add(s[0]); add(s[1]); }
    if(!isFinite(lo[0])){ lo=[-0.1,-0.1,-0.1]; hi=[0.1,0.1,0.1]; }
    this.center = lo.map((v,i)=>(v+hi[i])/2);
    this.diameter = Math.max(0.04, Math.hypot(hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]));
  }
  _proj(p){
    const W=this.cv.width, H=this.cv.height;
    const az=this.cam.az, el=this.cam.el, zoom=this.cam.zoom;
    const x=p[0]-this.center[0], y=p[1]-this.center[1], z=p[2]-this.center[2];
    const ca=Math.cos(az), sa=Math.sin(az), ce=Math.cos(el), se=Math.sin(el);
    const scale = Math.min(W,H)*0.9*zoom/this.diameter;
    const depth = sa*x + ca*y;
    return [W/2 + scale*(ca*x - sa*y), H/2 - scale*(ce*z - se*depth)];
  }
  draw(){
    const cv=this.cv; if(cv.width!==cv.clientWidth) cv.width=cv.clientWidth||600; if(cv.height!==cv.clientHeight) cv.height=cv.clientHeight||400;
    const ctx=this.ctx; ctx.clearRect(0,0,cv.width,cv.height);
    ctx.globalAlpha = 1; ctx.setLineDash([]);
    for(const c of this.clouds) for(const row of c.points){ const [px,py]=this._proj(row); ctx.fillStyle = c.color || `rgb(${row[3]},${row[4]},${row[5]})`; const sz=c.size||1.6; ctx.fillRect(px,py,sz,sz); }
    const drawGrasp = (g, {width=1.6, alpha=0.85, dashed=false, colorOverride=null}={}) => {
      const segs = g.segments_world || [];
      ctx.save();
      ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      ctx.setLineDash(dashed ? [5, 4] : []);
      ctx.globalAlpha = alpha;
      segs.forEach((s,i)=>{
        ctx.strokeStyle = colorOverride || (g.segColors && g.segColors[i]) || g.colorHex || '#78f2ac';
        ctx.lineWidth = width;
        const A=this._proj(s[0]), B=this._proj(s[1]);
        ctx.beginPath(); ctx.moveTo(A[0],A[1]); ctx.lineTo(B[0],B[1]); ctx.stroke();
      });
      ctx.restore();
    };
    const sel = this.highlight == null ? null : this.grasps.find(g=>String(g.id) === this.highlight);
    if(!sel){
      // No row selected: every grasp renders solid, as before.
      for(const g of this.grasps) drawGrasp(g);
      ctx.globalAlpha = 1; ctx.setLineDash([]);
      return;
    }
    // Unselected grasps: dashed + dimmed so the selected one stands out.
    for(const g of this.grasps){ if(g === sel) continue; drawGrasp(g, {width:1.3, alpha:0.4, dashed:true}); }
    // Selected grasp: soft halo + solid, full-opacity, thicker line on top.
    drawGrasp(sel, {width:7, alpha:0.18, dashed:false, colorOverride:'#ffffff'});
    drawGrasp(sel, {width:3.2, alpha:1, dashed:false});
    ctx.globalAlpha = 1; ctx.setLineDash([]);
  }
  _bind(){
    const cv=this.cv; let drag=null;
    cv.onpointerdown = e => { drag=[e.clientX,e.clientY]; cv.setPointerCapture(e.pointerId); };
    cv.onpointermove = e => { if(!drag) return; this.cam.az += (e.clientX-drag[0])/180; this.cam.el = Math.max(-1.4, Math.min(1.4, this.cam.el + (e.clientY-drag[1])/180)); drag=[e.clientX,e.clientY]; this.draw(); };
    cv.onpointerup = cv.onpointercancel = ()=>{ drag=null; };
    cv.addEventListener('wheel', e=>{ e.preventDefault(); this.cam.zoom = Math.max(0.4, Math.min(8, this.cam.zoom*Math.exp(-e.deltaY/500))); this.draw(); }, {passive:false});
    if(!this._rz){ this._rz = ()=>this.draw(); window.addEventListener('resize', this._rz); }
  }
  destroy(){ if(this._rz){ window.removeEventListener('resize', this._rz); this._rz=null; } }
}

// Clicking a grasp row focuses it in place (no re-render -> camera state preserved).
// Clicking the already-selected row again clears the focus.
function viewerHint(){
  return `<div class="row viewer-tools"><span class="muted">Click a grasp row to focus it — other grasps turn dashed (click again to clear).</span><button type="button" class="secondary clear-selection" data-clear-highlight hidden>Show all solid</button></div>`;
}
function bindGraspRows(el, viewer){
  const rows = [...el.querySelectorAll('tr[data-gid]')];
  const sync = ()=>{
    const sel = S.selectedId;
    rows.forEach(tr=>tr.classList.toggle('selected', sel != null && String(sel) === tr.dataset.gid));
    el.querySelectorAll('[data-clear-highlight]').forEach(b=>{ b.hidden = sel == null; });
    if(viewer) viewer.setHighlight(sel);
  };
  rows.forEach(tr=>tr.addEventListener('click', ()=>{
    const gid = tr.dataset.gid;
    S.selectedId = (S.selectedId != null && String(S.selectedId) === gid) ? null : gid;
    sync();
  }));
  el.querySelectorAll('[data-clear-highlight]').forEach(b=>b.addEventListener('click', ()=>{ S.selectedId = null; sync(); }));
  sync();
  return sync;
}

function bindZoom(el){ el.querySelectorAll('.zoomable').forEach(img=>img.addEventListener('click', ()=>{ $('lightbox-img').src=img.src; $('lightbox').hidden=false; })); }

function tab0(el, r){
  const s0 = r.stage0, a = S.art.s0;
  const card = (name, d) => `<div class="metric"><b>${d.point_count} pts</b><div>${esc(name)}</div><div class="muted">${d.extent_mm.map(v=>v.toFixed(1)).join('×')} mm</div><div class="muted">NN mean ${d.nn_mean_mm.toFixed(2)} · med ${d.nn_median_mm.toFixed(2)} · p90 ${d.nn_p90_mm.toFixed(2)} mm</div></div>`;
  el.innerHTML = `<h3>Stage 0 — Cloud Health & Upsampling</h3><div class="metrics">${card('Raw', s0.raw)}${card('Upsampled ('+s0.method+')', s0.upsampled)}</div>` +
    (s0.sparsity_warning ? `<p class="warn">⚠ Sparse cloud: p90 nearest-neighbour exceeds upsample_max_edge_mm.</p>` : '') +
    `<div class="row"><label class="chk"><input type="radio" name="cv" value="raw" ${S.cloudView==='raw'?'checked':''}> Raw</label><label class="chk"><input type="radio" name="cv" value="upsampled" ${S.cloudView==='upsampled'?'checked':''}> Upsampled</label></div><canvas id="canvas3d" class="viewer"></canvas>`;
  el.querySelectorAll('input[name=cv]').forEach(x=>x.addEventListener('change', ()=>{ S.cloudView = x.value; renderTab(); }));
  S.viewer = new Orbit3D($('canvas3d'), [{points:(a && a[S.cloudView]) || [], size:1.7}], [], {cam:S.cam});
}

function tab1(el, r){
  const views = r.stage1.views, order = S.schema ? S.schema.views : Object.keys(views);
  const modes = ['rgb','depth','mask_filled','mask_unfilled'];
  el.innerHTML = `<h3>Stage 1 — 9 Views</h3><div class="row"><span>Mode:</span>${modes.map(m=>`<button data-mode="${m}" style="${S.viewMode===m?'background:#0ea5e9':''}">${m}</button>`).join('')}</div>` +
    `<div class="grid3">${order.map(v=>{ const d=views[v]; if(!d) return ''; let f=d.files[S.viewMode]; if(S.viewMode==='mask_unfilled' && !f) f=d.files.mask_filled; const hole=d.has_holes?` <span class="badge-hole">◯ ${d.n_structural_holes} hole(s)</span>`:''; return `<figure><img src="/api/artifacts/${S.runId}/${f}" alt="${v}"><figcaption>${esc(v)}${hole}</figcaption></figure>`; }).join('')}</div>`;
  el.querySelectorAll('[data-mode]').forEach(b=>b.addEventListener('click', ()=>{ S.viewMode=b.dataset.mode; renderTab(); }));
}

function tab2(el, r){
  const views = r.stage2.views;
  el.innerHTML = `<h3>Stage 2 — 2D Grasps</h3><figure class="row"><img class="zoomable" src="/api/artifacts/${S.runId}/views/montage_2d_grasps.png" style="max-width:100%;cursor:zoom-in" alt="montage"></figure>` +
    `<div class="gallery">${Object.entries(views).map(([v,d])=>`<figure><img class="zoomable" src="/api/artifacts/${S.runId}/views/${v}_2d_grasps.png" alt="${v}"><figcaption>${esc(v)} · ${d.count} candidates</figcaption></figure>`).join('')}</div>`;
  bindZoom(el);
}

function tab3(el, r){
  const s3 = r.stage3, grasps = (S.art.s3 && S.art.s3.grasps) || [];
  const cloudPts = S.art.s0 ? S.art.s0.upsampled : [];
  const gs = grasps.map(g=>({...g, colorHex: hex(g.color)}));
  const sel = S.selectedId;
  const rows = gs.map(g=>`<tr class="selectable ${sel!=null && String(sel)===String(g.id)?'selected':''}" data-gid="${esc(g.id)}"><td>${esc(g.id)}</td><td>${esc(g.view)}</td><td>${g.width_mm??''}</td><td>${esc(g.stage??'')}</td><td>${esc((g.failed_rules||[]).join(', '))}</td><td>${esc(g.detail||'')}</td><td><button data-select="${esc(g.id)}">Select for Robot</button></td></tr>`).join('');
  el.innerHTML = `<h3>Stage 3 — Raw 3D Reconstructed Grasps (pre-rule-filter)</h3>` +
    `<div class="metrics"><div class="metric"><b>${s3.reconstructed}</b><div>reconstructed</div></div><div class="metric"><b>${s3.p01_failures}</b><div>P01 pose failures</div></div><div class="metric"><b>${s3.p02_failures}</b><div>P02 gripper failures</div></div></div>` +
    `<canvas id="canvas3d" class="viewer"></canvas>` + viewerHint() +
    (gs.length ? `<h4>Reconstructed grasps (${gs.length})</h4><table><tr><th>ID</th><th>View</th><th>Width mm</th><th>Stage</th><th>Failed rules</th><th>Detail</th><th></th></tr>${rows}</table>` : '<p class="muted">No reconstructed grasps.</p>') +
    (s3.log.length ? `<h4>P01/P02 log</h4><table><tr><th>Candidate</th><th>Stage</th><th>Detail</th></tr>${s3.log.map(l=>`<tr><td>${esc(l.id)}</td><td>${esc(l.stage)}</td><td>${esc(l.detail)}</td></tr>`).join('')}</table>` : '<p class="muted">No P01/P02 failures.</p>');
  S.viewer = new Orbit3D($('canvas3d'), [{points:cloudPts, size:1.5}], gs, {highlight: S.selectedId, cam:S.cam});
  el.querySelectorAll('[data-select]').forEach(b=>b.addEventListener('click', e=>{ e.stopPropagation(); selectGrasp(gs.find(g=>String(g.id)===b.dataset.select)); }));
  bindGraspRows(el, S.viewer);
}

function filterGrasps(grasps){
  const f = S.rulesFilter;
  return grasps.filter(g=>{
    if(f.view!=='all' && g.view!==f.view) return false;
    if(f.status==='passed') return g.stage==='FINAL';
    if(f.status!=='all') return g.stage===f.status || (g.failed_rules||[]).includes(f.status);
    return true;
  });
}
function tab4(el, r){
  const s4 = r.stage4, funnel = s4.funnel, abl = s4.ablation;
  const all = (S.art.s4 && S.art.s4.grasps) || [];
  const seq = {}; funnel.stages.forEach(s=>{ if(s.id!=='POOL') seq[s.id]=s.eliminated; });
  const ruleIds = S.schema.rule_ids, titles = S.schema.rule_titles;
  const total = Math.max(1, funnel.total_candidates);
  const bars = funnel.stages.map(s=>`<div class="bar-row"><span class="lbl">${s.id}</span><div class="bar" style="width:${Math.max(2, 220*s.remaining/total)}px"></div><span class="num">${s.remaining}${s.id!=='POOL'&&s.eliminated?` (−${s.eliminated})`:''}</span></div>`).join('');
  const table = `<table><tr><th>Rule</th><th>Seq kills</th><th>Ablation fails</th><th>Title</th></tr>` + ruleIds.map(rid=>`<tr><td>${rid}</td><td>${seq[rid]||0}</td><td>${abl.total_failures_per_rule[rid]||0}</td><td>${esc(titles[rid]||'')}</td></tr>`).join('') + `</table>`;
  const views = ['all', ...new Set(all.map(g=>g.view))];
  const filtered = filterGrasps(all);
  const statusOpts = [['all','All'],['passed','Passed only'], ...ruleIds.map(rid=>[rid,'Failed by '+rid])];
  el.innerHTML = `<h3>Stage 4 — Validation Rules Funnel</h3><div class="cols"><div><div class="card"><h4>Funnel (${funnel.total_candidates} → ${funnel.final} survivors)</h4>${bars}</div>${table}</div><div>` +
    `<div class="row"><label>View <select id="f-view">${views.map(v=>`<option value="${esc(v)}" ${S.rulesFilter.view===v?'selected':''}>${esc(v)}</option>`).join('')}</select></label><label>Status <select id="f-status">${statusOpts.map(([v,l])=>`<option value="${esc(v)}" ${S.rulesFilter.status===v?'selected':''}>${esc(l)}</option>`).join('')}</select></label></div>` +
    `<canvas id="canvas3d" class="viewer"></canvas>${viewerHint()}</div></div>` +
    `<h4>Candidates (${filtered.length})</h4><table><tr><th>ID</th><th>View</th><th>Width mm</th><th>Stage</th><th>Failed rules</th><th>Detail</th><th></th></tr>` + filtered.map(g=>`<tr class="selectable ${S.selectedId!=null && String(S.selectedId)===String(g.id)?'selected':''}" data-gid="${esc(g.id)}"><td>${esc(g.id)}</td><td>${esc(g.view)}</td><td>${g.width_mm??''}</td><td>${esc(g.stage)}</td><td>${esc((g.failed_rules||[]).join(', '))}</td><td>${esc(g.detail||'')}</td><td><button data-select="${esc(g.id)}">Select for Robot</button></td></tr>`).join('') + `</table>`;
  el.querySelector('#f-view').addEventListener('change', e=>{ S.rulesFilter.view=e.target.value; renderTab(); });
  el.querySelector('#f-status').addEventListener('change', e=>{ S.rulesFilter.status=e.target.value; renderTab(); });
  const gs = filtered.map(g=>({...g, colorHex: hex(g.color)}));
  S.viewer = new Orbit3D($('canvas3d'), [{points:(S.art.s0?S.art.s0.upsampled:[]), size:1.4}], gs, {highlight:S.selectedId, cam:S.cam});
  el.querySelectorAll('[data-select]').forEach(b=>b.addEventListener('click', e=>{ e.stopPropagation(); selectGrasp(all.find(g=>g.id===b.dataset.select)); }));
  bindGraspRows(el, S.viewer);
}

function tab5(el, r){
  const s5 = r.stage5, c = S.art.s5c;
  if(s5.status === 'skipped'){ el.innerHTML = `<h3>Stage 5 — Clutter Collision</h3><div class="notice">Skipped: no separate clutter scene provided. Load a scene to run clutter checks.</div>`; return; }
  const grasps = (S.art.s5g && S.art.s5g.grasps) || [];
  const partIdx = {FINGER_1:0, FINGER_2:1, PALM:2, WRIST:3};
  const gs = grasps.map(g=>{ const cols = g.segments_world.map(()=>hex(g.color)); const cl = g.clearance||{}; if(cl.colliding_part && partIdx[cl.colliding_part]!=null) cols[partIdx[cl.colliding_part]] = '#ff3b3b'; return {...g, colorHex: hex(g.color), segColors: cols}; });
  const clouds = []; if(c && c.target_cloud) clouds.push({points:c.target_cloud, size:1.5}); if(c && c.scene_cloud) clouds.push({points:c.scene_cloud, size:1.2, color:'#5a6b82'});
  const rows = (s5.results||[]).map(x=>`<tr class="selectable ${S.selectedId!=null && String(S.selectedId)===String(x.id)?'selected':''}" data-gid="${esc(x.id)}"><td>${esc(x.id)}</td><td>${esc(x.view)}</td><td>${x.is_free?'<span style="color:#86efac">FREE</span>':'<span style="color:#fca5a5">'+esc(x.colliding_part||'COLLISION')+'</span>'}</td><td>${fmt(x.d_f1_mm)}</td><td>${fmt(x.d_f2_mm)}</td><td>${fmt(x.d_open_mm)}</td><td>${fmt(x.d_palm_mm)}</td><td>${fmt(x.d_wrist_mm)}</td><td>${fmt(x.min_clear_mm)}</td><td><button data-select="${esc(x.id)}">Select for Robot</button></td></tr>`).join('');
  el.innerHTML = `<h3>Stage 5 — Clutter Collision</h3><canvas id="canvas3d" class="viewer"></canvas>${viewerHint()}<table><tr><th>ID</th><th>View</th><th>Status</th><th>F1</th><th>F2</th><th>Open</th><th>Palm</th><th>Wrist</th><th>Min mm</th><th></th></tr>${rows}</table>`;
  S.viewer = new Orbit3D($('canvas3d'), clouds, gs, {highlight:S.selectedId, cam:S.cam});
  el.querySelectorAll('[data-select]').forEach(b=>b.addEventListener('click', e=>{ e.stopPropagation(); selectGrasp(grasps.find(g=>g.id===b.dataset.select)); }));
  bindGraspRows(el, S.viewer);
}

function selectGrasp(g){
  if(!g) return;
  const width_m = g.width_m!=null ? g.width_m : (g.width_mm!=null ? g.width_mm/1000 : 0);
  S.selected = {...g, width_m}; S.selectedId = g.id; S.solve = null; S.tab = 6; renderTabs(); renderTab();
}

function tab6(el, r){
  const live = S.status ? S.status.allow_live : false;
  const g = S.selected;
  if(!g){ el.innerHTML = `<h3>Stage 6 — Execute on Delta Robot</h3><div class="notice">Select a grasp in Tab 4 or Tab 5, then return here to solve the robot pose.</div>`; return; }
  const v3 = v => (v||[]).map(x=>Number(x).toFixed(1)).join(', ') || '—';
  const range3 = p => p ? (p.min||[]).map((lo,i)=>`${Number(lo).toFixed(1)}…${Number((p.max||[])[i]).toFixed(1)}`).join(' / ') : '—';
  el.innerHTML = `<h3>Stage 6 — Execute on Delta Robot</h3>` +
    `<div class="card"><h4>Selected grasp · ${esc(g.id)}</h4><div class="kv"><span class="k">View</span><span>${esc(g.view)}</span><span class="k">Stage</span><span>${esc(g.stage)}</span><span class="k">Width</span><span>${(g.width_m*1000).toFixed(1)} mm</span><span class="k">Center (robot_base m)</span><span>${(g.center_world||[]).map(v=>Number(v).toFixed(4)).join(', ')}</span></div></div>` +
    `<div class="row"><label>Standoff (mm) <input id="standoff" type="number" value="40" step="1"></label><label>Min duration (s) <input id="min-duration" type="number" value="8.0" min="4.0" step="1.0" style="width:70px"></label><label>Max speed (mm/s) <input id="max-speed" type="number" value="25" min="5" max="40" step="5" style="width:70px"></label><label>Tool offset X/Y/Z (m) <input id="tox" type="number" value="0" step="0.001" style="width:70px"><input id="toy" type="number" value="0" step="0.001" style="width:70px"><input id="toz" type="number" value="0" step="0.001" style="width:70px"></label><button id="solve-btn">Solve Robot Pose & Check Reachability</button></div>` +
    `<div id="solve-out"></div>` +
    `<div class="row"><button id="pregrasp-btn" class="secondary" disabled>Move to Pre-grasp (standoff)</button><button id="target-btn" class="danger" disabled>Move to Grasp Target</button><button id="open-btn" class="secondary" ${live?'':'disabled'}>Open Fingers</button><button id="close-btn" class="secondary" ${live?'':'disabled'}>Close Fingers</button></div>` +
    `<p class="muted">Each move sends one prepared combined move after confirmation. <b>Move to Pre-grasp</b> goes to the standoff TCP (the configured mm before the grasp) using the solved wrist orientation; <b>Move to Grasp Target</b> goes directly to the grasp TCP. Approve pre-grasp first, verify visually, then descend to the target.</p>` +
    (live?'':'<p class="muted">Safe mode: execution buttons disabled. Restart run_studio.py with --allow-live to enable hardware commands.</p>');
  const setMoveEnabled = on => { ['pregrasp-btn','target-btn'].forEach(id=>{ const b=$(id); if(b) b.disabled = !(live && on); }); };
  const moveParams = () => ({
    min_duration_s: Number($('min-duration').value || 8.0),
    max_speed_mm_s: Number($('max-speed').value || 25),
  });
  const fmt2 = v => (v==null||!isFinite(v)) ? '—' : Number(v).toFixed(2);
  const timingLegs = () => (S.solve && S.solve.timing && S.solve.timing.legs) || {};
  const timingRow = (label, leg) => {
    if(!leg) return `<tr><td>${esc(label)}</td><td colspan="5" class="muted">—</td></tr>`;
    if(leg.error) return `<tr><td>${esc(label)}</td><td colspan="5" style="color:#fca5a5">${esc(leg.error)}</td></tr>`;
    const gate = leg.slow_enough ? '<span style="color:#86efac">SLOW OK</span>' : `<span style="color:#fca5a5">${esc((leg.gate_reasons||[]).join('; ')||'NOT OK')}</span>`;
    return `<tr><td>${esc(label)}</td><td>${fmt2(leg.planned_duration_s)} s</td><td>${fmt2(leg.effective_duration_s)} s</td><td>${fmt2(leg.peak_tcp_speed_mm_s)}</td><td>${fmt2(leg.peak_downward_speed_mm_s)}</td><td>${gate}</td></tr>`;
  };
  const timingTable = () => {
    const legs = timingLegs();
    return `<h4>Planned motion timing (strict slow)</h4><table><tr><th>Leg</th><th>Planned duration</th><th>Effective duration</th><th>Peak TCP (mm/s)</th><th>Peak down (mm/s)</th><th>Gate</th></tr>` +
      timingRow('Current pose → Pre-grasp', legs.pre_grasp) +
      timingRow('Pre-grasp → Grasp Target', legs.grasp_target_from_pre_grasp) +
      timingRow('Current pose → Grasp Target', legs.grasp_target_from_current) + `</table>`;
  };
  const timingSummary = () => {
    const legs = timingLegs();
    const line = (name, leg) => leg.error ? `- ${name}: ${leg.error}`
      : `- ${name}: planned ${fmt2(leg.planned_duration_s)} s, peak TCP ${fmt2(leg.peak_tcp_speed_mm_s)} mm/s, peak down ${fmt2(leg.peak_downward_speed_mm_s)} mm/s`;
    return line('Pre-grasp', legs.pre_grasp || {}) + '\n' +
      line('Grasp Target (from Pre-grasp)', legs.grasp_target_from_pre_grasp || {}) + '\n' +
      line('Grasp Target (from current pose)', legs.grasp_target_from_current || {});
  };
  $('solve-btn').addEventListener('click', async ()=>{
    try{ err(null); const bp = moveParams();
      const body = {grasp:{center_world:g.center_world, outward:g.outward, closing:g.closing, width_m:g.width_m}, standoff_mm:Number($('standoff').value||40), tool_offset_m:[Number($('tox').value||0),Number($('toy').value||0),Number($('toz').value||0)], min_duration_s:bp.min_duration_s, max_speed_mm_s:bp.max_speed_mm_s};
      const res = await api('/api/delta/solve', body); S.solve = res; const k=res.kinematics, rch=res.reachability, wa=k.wrist_angles_deg;
      $('solve-out').innerHTML = `<div class="card"><h4>Solve result</h4><div class="kv"><span class="k">Kinematics OK</span><span>${k.ok?'yes':'no — '+esc(k.reason||'')}</span><span class="k">Grasp Target TCP (mm)</span><span>${v3(k.tcp_mm)}</span><span class="k">Pre-grasp TCP (mm)</span><span>${v3(k.pregrasp_tcp_mm)}</span><span class="k">Tilt / Shaft / Upper (°)</span><span>${wa?`${wa.tilt_deg.toFixed(2)} / ${wa.spin_deg.toFixed(2)} / ${wa.base_rotation_deg.toFixed(2)}`:'—'}</span><span class="k">Fingers swapped</span><span>${k.fingers_swapped}</span><span class="k">Reachability</span><span>${rch.ok===true?'<span style="color:#86efac">REACHABLE</span>':(rch.ok===false?'<span style="color:#fca5a5">NOT REACHABLE</span>':'UNKNOWN')}${rch.reason?' — '+esc(rch.reason):''}</span><span class="k">Preview samples</span><span>${rch.sample_count!=null?rch.sample_count:'—'}${rch.limits_source?' · '+esc(rch.limits_source):''}</span><span class="k">Planned path ref (mm)</span><span>${range3(rch.path_downward_reference_mm)}</span><span class="k">Planned path TCP (mm)</span><span>${range3(rch.path_tcp_mm)}</span><span class="k">Strict slow settings</span><span>min duration ${fmt2(res.timing&&res.timing.min_duration_s)} s · max speed ${fmt2(res.timing&&res.timing.max_speed_mm_s)} mm/s · max wrist ${fmt2(res.timing&&res.timing.max_wrist_deg_s)} deg/s</span></div>${timingTable()}</div>`;
      setMoveEnabled(!!k.ok);
    }catch(e){ err(e); }
  });
  $('pregrasp-btn').addEventListener('click', async ()=>{
    if(!S.solve || !S.solve.kinematics.ok) return alert('Solve the pose first.');
    const k = S.solve.kinematics, bp = moveParams();
    if(!confirm('Live SLOW move to PRE-GRASP TCP '+v3(k.pregrasp_tcp_mm)+' mm (standoff '+$('standoff').value+' mm), using the solved wrist orientation?\n\nStrict slow timing:\n'+timingSummary()+'\n\nSettings: min duration '+bp.min_duration_s+' s, max speed '+bp.max_speed_mm_s+' mm/s.\n\nThis moves to the pre-grasp pose only.')) return;
    try{ err(null); const res = await api('/api/delta/execute', {tcp_mm:k.pregrasp_tcp_mm, wrist_angles_deg:k.wrist_angles_deg, ...bp}); alert('Pre-grasp move submitted. Request '+(res.request_id||'')+(res.timing?'\nPlanned '+fmt2(res.timing.planned_duration_s)+' s · peak TCP '+fmt2(res.timing.peak_tcp_speed_mm_s)+' mm/s':'')); }catch(e){ err(e); }
  });
  $('target-btn').addEventListener('click', async ()=>{
    if(!S.solve || !S.solve.kinematics.ok) return alert('Solve the pose first.');
    const k = S.solve.kinematics, bp = moveParams();
    if(!confirm('Live SLOW move to GRASP TARGET TCP '+v3(k.tcp_mm)+' mm?\n\nStrict slow timing:\n'+timingSummary()+'\n\nSettings: min duration '+bp.min_duration_s+' s, max speed '+bp.max_speed_mm_s+' mm/s.\n\nMove to Pre-grasp first if you have not already verified the approach.')) return;
    try{ err(null); const res = await api('/api/delta/execute', {tcp_mm:k.tcp_mm, wrist_angles_deg:k.wrist_angles_deg, ...bp}); alert('Grasp target move submitted. Request '+(res.request_id||'')+(res.timing?'\nPlanned '+fmt2(res.timing.planned_duration_s)+' s · peak TCP '+fmt2(res.timing.peak_tcp_speed_mm_s)+' mm/s':'')); }catch(e){ err(e); }
  });
  $('open-btn').addEventListener('click', ()=>api('/api/delta/fingers', {command:'open'}).catch(err));
  $('close-btn').addEventListener('click', ()=>api('/api/delta/fingers', {command:'close'}).catch(err));
}

async function init(){
  $('toggle-panel').addEventListener('click', ()=>$('panel').classList.toggle('collapsed'));
  $('rerun').addEventListener('click', ()=>runPipeline());
  $('save-config').addEventListener('click', async ()=>{ try{ err(null); const res=await api('/api/config/save', {overrides:S.pending}); S.config=res.config; S.pending={}; renderConfig(); }catch(e){ err(e); } });
  $('reset-config').addEventListener('click', async ()=>{ try{ err(null); const res=await api('/api/config/reset', {}); S.config=res.config; S.pending={}; renderConfig(); await runPipeline(); }catch(e){ err(e); } });
  $('stop-robot').addEventListener('click', async ()=>{ try{ err(null); await api('/api/delta/stop', {}); }catch(e){ err(e); } });
  $('lightbox').addEventListener('click', ()=>{ $('lightbox').hidden = true; });
  await loadSchema(); await initSource(); await loadStatus();
  renderTabs(); renderTab();
  setInterval(loadStatus, 5000);
}
init().catch(err);
