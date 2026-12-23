'use strict';
const $=id=>document.getElementById(id), val=id=>$(id).value, num=id=>Number(val(id));
const show=(id,obj)=>$(id).textContent=typeof obj==='string'?obj:JSON.stringify(obj,null,2);
const token=location.hash.slice(1)||sessionStorage.getItem('lab');
sessionStorage.setItem('lab',token); history.replaceState(null,'',location.pathname);
const status=(s,bad=false)=>{show('status',s);$('status').className=bad?'error':''};
const pretty=x=>x==null?'—':Number(x).toLocaleString('ko-KR',{maximumFractionDigits:3});
const pct=x=>x==null?'—':pretty(x)+'%';
const csv=id=>val(id).split(',').map(x=>x.trim()).filter(Boolean);
let info, expected, reviewed, report=null, reportRevision=0, busy=false, planID='', observed=0, quitting=false;
const fields=['source','mode','filename','saved','market','symbols','interval','decision','start','days',
 'project','epochs','seed','session','sampler','device','extra','variants','seeds'];
function form(){return Object.fromEntries(fields.map(k=>[k,val(k)]))}
function el(type,text,cls){const e=document.createElement(type);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e}
function btn(text,fn){const e=el('button',text);e.onclick=()=>guard(fn);return e}
async function guard(fn){try{return await fn()}catch(e){status(e.message,true)}}
const click=(id,fn)=>$(id).onclick=()=>guard(fn);
function tab(name){
  document.title='ARGOS Lab · 연구실';
  document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('selected',b.dataset.pane===name));
  document.querySelectorAll('section').forEach(s=>s.hidden=s.id!==name);
  if(name==='data')guard(dm.enter)
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>tab(b.dataset.pane));
async function api(cmd,args={}){
 const r=await fetch('/api',{method:'POST',headers:{'Content-Type':'application/json','X-Lab':token},body:JSON.stringify({...args,cmd})});
 const d=await r.json(); if(!r.ok)throw Error(d.error||'연구실 연결을 다시 확인하세요.');return d
}
function options(id,entries){
 const before=val(id);$(id).replaceChildren(...entries.map(([key,name])=>new Option(name,key)));
 if(entries.some(x=>x[0]===before))$(id).value=before
}
function tiles(id,items){$(id).replaceChildren(...items.map(([k,v])=>{const e=el('div',k,'tile');e.append(el('b',v));return e}))}
function table(head,rows){
 const t=el('table'),h=el('tr');head.forEach(x=>h.append(el('th',x)));t.append(h);
 for(const row of rows){let tr=el('tr');for(const x of row){const td=el('td');td.append(x instanceof Node?x:document.createTextNode(String(x)));tr.append(td)}t.append(tr)}return t
}
function chart(id,series,events=[],cursor){
 const w=810,h=210,left=86,values=series.flat(),n=series[0].length;if(!values.length)return;
 let lo=Math.min(...values),hi=Math.max(...values);if(hi===lo){hi++;lo--}
 const x=i=>left+(w-left-12)*i/Math.max(1,n-1),y=v=>15+(hi-v)/(hi-lo)*(h-48);
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
 svg.setAttribute('viewBox','0 0 '+w+' '+h);
 function shape(k,attrs,text){let e=document.createElementNS(svg.namespaceURI,k);for(const a in attrs)e.setAttribute(a,attrs[a]);if(text!=null)e.textContent=text;svg.append(e)}
 for(let i=0;i<5;i++){const v=lo+(hi-lo)*i/4;shape('line',{x1:left,x2:w,y1:y(v),y2:y(v),stroke:'#dae5eb'});
 shape('text',{x:left-9,y:y(v)+5,'text-anchor':'end',fill:'#587387','font-size':13},pretty(v))}
 series.forEach((a,k)=>shape('polyline',{points:a.map((v,i)=>x(i)+','+y(v)).join(' '),fill:'none',stroke:k?'#7892a7':'#008473','stroke-width':2.7,'stroke-dasharray':k?'6 4':'none'}));
 for(const [i,type,buy] of events){
  const cx=x(i),cy=y(series[0][i]),fill=buy?'#007d73':'#dd6d36';
  if(type==='fill')shape('circle',{cx,cy,r:4,fill,stroke:'white'});
  else shape('path',{d:'M'+cx+' '+(cy-13)+'l-4 7h8z',stroke:fill,fill:'none','stroke-width':1.5})
 }
 if(cursor!=null)shape('line',{x1:x(cursor),x2:x(cursor),y1:10,y2:h-24,stroke:'#233d57','stroke-dasharray':'4 3'});
 shape('text',{x:left,y:h-4,'font-size':13,fill:'#587387'},'시작');
 shape('text',{x:w-10,y:h-4,'font-size':13,fill:'#587387','text-anchor':'end'},n+'번째 관측');
 $(id).replaceChildren(svg)
}
function merge(a,b){
 const r={...a};for(const [k,v] of Object.entries(b)){if(['__proto__','constructor','prototype'].includes(k))throw Error('설정 키 오류');
 r[k]=v&&typeof v==='object'&&!Array.isArray(v)?merge(r[k]||{},v):v}return r
}
function recipe(){
 const kind=val('source'),p=val('project'),symbols=csv('symbols'),market=val('market');
 const source=kind==='saved'?{type:kind,id:val('saved')}:kind==='csv'?{type:kind,path:val('filename'),mode:val('mode')}:
 {type:kind,market,symbols,start:val('start'),days:num('days'),interval:val('interval'),mode:val('mode')};
 const selection={market,source:val('interval'),decision:val('decision')};if(symbols.length)selection.symbols=symbols;
 const r={source,selection,training:{epochs:num('epochs'),seed:num('seed')},account:{session_mode:val('session')}};
 if(p!=='shared_q'){r.project=p;r.training.sampler=val('sampler');r.training.device=val('device')}
 return merge(r,JSON.parse(val('extra')||'{}'))
}
function sync(){
 const q=val('project')==='shared_q';$('sampler').disabled=q;$('device').disabled=q;$('review').disabled=q;
 $('fileBlock').hidden=val('source')!=='csv';$('savedBlock').hidden=val('source')!=='saved';
 $('mode').disabled=val('source')==='saved';$('start').disabled=$('days').disabled=val('source')!=='synthetic';
 const desc=info?.projects.find(p=>p.id===val('project'));
 dm.study(desc);
 environments.card('studyEnv',desc);
 const prepared=q||environments.ready(desc);
 if(!prepared){
   expected=null;$('spark').replaceChildren();$('splits').replaceChildren();show('raw','')
 }
 if(!$('spark').childElementCount)show('dataset',prepared?'미리보기 필요':'환경 준비 필요');
 $('preview').disabled=busy||!prepared;
 $('train').disabled=busy||!expected||(!q&&!environments.runnable(desc));
 $('review').textContent=desc?.trusted?'승인한 코드 보기':'프로젝트 검토';
 if(info)syncExample();
 syncReport()
}
$('study').oninput=()=>{expected=null;clearReport();sync()};
function queue(jobs){
 const box=$('jobs');box.replaceChildren();
 const names={running:'학습 중',succeeded:'완료',failed:'실패',cancelled:'취소',queued:'대기',paused:'정지',pause_requested:'정지 요청',cancel_requested:'취소 요청'};
 for(const job of jobs.slice().reverse()){
  const tr=el('tr'),name=job.spec.project.id,actions=el('td');
  const request=async cmd=>{await api(cmd,{id:job.id,revision:job.revision});status('요청이 기록됐어요.');await refresh()};
  if(job.status==='running'&&name!=='shared_q')actions.append(btn('정지',()=>request('pause')));
  if(['running','paused','queued'].includes(job.status))actions.append(btn('취소',()=>request('cancel')));
  if(job.status==='paused'){
   const resume=btn('재개',async()=>{await preview();await train(job)});
   resume.disabled=!environments.jobReady(job.id);actions.append(resume)
  }
  if(job.status==='succeeded'){
   const open=btn('결과',async()=>{$('run').value=job.id;tab('report');await replay()});
   open.disabled=busy||!environments.jobReady(job.id);open.dataset.jobId=job.id;open.className='resultLink';actions.append(open)
  }
  tr.append(el('td',name+' · '+job.id.slice(0,6)),el('td',job.spec.training.seed),el('td',names[job.status]||job.status),actions);box.append(tr)
 }
 if(!jobs.length)box.append(el('tr','학습을 시작하면 실행 기록이 표시됩니다.'))
}
async function refresh(){
 info=await api('info'); const store=info.storage;
 options('exampleProject',info.projects.map(p=>[p.id,p.id+' · '+(p.schema===1?'단일':'다종목')+(p.trusted?' ✓':'')]));
 const runs=info.jobs.filter(j=>j.spec.recipe==='synthetic-q.v1'&&j.status==='succeeded').reverse()
   .map(j=>[j.id,j.spec.project.id+' · '+j.id.slice(0,8)]);
 options('exRun',runs);options('exOther',runs);
 options('project',[['shared_q','공유 Q'],...info.projects.filter(p=>p.schema===2).map(p=>[p.id,p.id+(p.trusted?' ✓':'')])]);
 const jobs=info.jobs.filter(j=>j.spec.recipe==='portfolio.v1');queue(jobs);
 const previousRun=val('run');
 options('run',jobs.filter(j=>j.status==='succeeded').reverse().map(j=>[j.id,j.spec.project.id+' · '+j.id.slice(0,8)]));
 if(previousRun!==val('run'))clearReport();
 dm.library(info.datasets);
 $('max').value=store.max_bytes/1e9;$('free').value=store.free_bytes/1e9;$('onFull').value=store.on_full;
 show('imports','CSV 및 외부 입력 경로  '+info.imports);
 show('capacity',pretty(store.bytes)+' 바이트 사용 / '+pretty(store.max_bytes/1e9)+' GB · 여유 '+pretty(store.free/1e9)+' GB');
 $('versions').replaceChildren(table(['버전','행','보관'],store.items.map(d=>[d.id.slice(0,8),d.count,btn(d.protected?'보호 해제':'보호',async()=>{await api('protect',{id:d.id,enabled:!d.protected});await refresh()})])));
 sync()
}
async function task(cmd,args={}){
 if(busy)throw Error('현재 작업이 끝날 때까지 기다려 주세요.');
 environments.check(cmd,args);
 busy=true;sync();status(cmd==='env_install'?'프로젝트 전용 환경을 준비하고 있어요.':'실행 중 · '+cmd);
 try{
  if(['train','resume','batch_run'].includes(cmd))args.form=form();
  const accepted=await api(cmd,args);observed=accepted.serial;let polls=0;
  for(;;){
   const s=await api('status');
   if(s.serial!==accepted.serial)throw Error('다른 창 또는 트레이에서 새 작업을 시작했어요.');
   if(s.state==='failed')throw Error(s.error);
   if(s.state==='done'){status('완료 · '+cmd);return s.result}
   if(s.done){const p=el('progress');p.max=s.total;p.value=s.done;
    $('progress').replaceChildren(p,el('span',s.done+' / '+s.total+'  ·  손실 '+pretty(s.metrics?.loss)+'  ·  보상 '+pretty(s.metrics?.reward)))}
   if(cmd==='train'||cmd==='resume'||cmd==='batch_run'){if(polls++%5===0)await refresh()}
   await new Promise(resolve=>setTimeout(resolve,230))
  }
 }finally{busy=false;document.querySelectorAll('.resultLink').forEach(b=>b.disabled=!environments.jobReady(b.dataset.jobId));sync()}
}
async function preview(){
 expected=null;sync();
 const r=recipe(),d=await task('preview',{recipe:r}),s=d.summary;
 if(JSON.stringify(r)!==JSON.stringify(recipe()))throw Error('설정이 바뀌었습니다. 입력을 다시 확인하세요.');
 expected=d.fingerprint;
 tiles('splits',[['훈련',s.counts.train],['검증',s.counts.validation],['최종 · 미리보기 제외',s.counts.test]]);
 show('dataset',s.rows+'행 · 시계열 입력 '+s.dimension+'개');
 const symbol=Object.keys(d.preview.frames[0].bars)[0];chart('spark',[d.preview.frames.map(f=>f.bars[symbol]?.close).filter(Number.isFinite)]);
 show('raw',d.preview.frames.slice(0,3));sync();status('훈련 구간 미리보기 · '+expected.slice(0,12))
}
async function train(job){
 try{
  const r=await task(job?'resume':'train',{recipe:recipe(),expected,id:job?.id,revision:job?.revision});
  status('실행 '+r.id.slice(0,8)+' · '+r.status)
 }finally{await refresh()}
}
function syncReport(){
 $('run').disabled=busy||!val('run');
 const unavailable=busy||!environments.jobReady(val('run'));
 for(const id of ['replay','future','timing'])$(id).disabled=unavailable;
 $('step').disabled=$('infer').disabled=unavailable||!report||report.id!==val('run')
}
function clearReport(){
 report=null;reportRevision++;
 $('step').max=0;$('step').value=0;
 for(const id of ['number','tiles','trace','comparison','learning','metrics'])$(id).replaceChildren();
 show('chart',val('run')?'검증 구간 재생을 누르면 시점별 판단을 볼 수 있어요.':'실험 설계에서 학습을 완료하면 결과를 재생할 수 있어요.');
 syncReport()
}
$('run').onchange=clearReport;
function display(){
 if(!report||report.id!==val('run')||$('step').disabled)return;
 const i=num('step'),p=report.policy,ds=p.decisions,curve=p.curve,index=new Map(curve.map((c,i)=>[c.ts,i]));
 const marks=ds.flatMap(d=>Object.values(d.actions).map(v=>[index.get(d.ts),'decision',v>0]));
 for(const e of p.ledger)if(['filled','partial'].includes(e.kind))marks.push([index.get(e.ts),'fill',e.side==='buy']);
 chart('chart',[curve.map(c=>c.equity),report.hold.curve.map(c=>c.equity)],marks,i);
 show('number',(i+1)+' / '+ds.length);
 const d=ds[i];if(d){
  const next=curve[i+1],change=next.equity-curve[i].equity;
  show('trace',{시각:new Date(d.ts*1000).toISOString(),제안:d.actions,현금:d.account.cash,보유:d.account.positions,예약:d.account.pending,
   한도와주문:p.ledger.filter(o=>o.ts===d.ts),다음봉처리:p.ledger.filter(o=>o.ts===next.ts&&o.submitted===d.ts),
   다음봉순자산변화:change,계좌손익률기준보상_pct:change*100/p.summary.capital})
 }
}
function draw(r,id,newPeriod){
 const p=r?.policy;
 if(!r?.metrics||!Array.isArray(p?.decisions)||!p.decisions.length||!Array.isArray(p.curve)||
    p.curve.length!==p.decisions.length+1||!Array.isArray(p.ledger)||!Array.isArray(r.hold?.curve)||
    r.hold.curve.length!==p.curve.length||!p.summary?.capital)
  throw Error('재생할 판단 기록과 계좌 내역을 확인할 수 없어요. 실험과 입력 조건을 확인해 주세요.');
 report={...r,id,newPeriod};syncReport();
 const m=r.metrics;tiles('tiles',[['정책 수익률',pct(m.return_pct)],['보유 대비',pretty(m.excess_pct)+'%p'],['최대 낙폭',pct(m.max_drawdown_pct)],['샤프지수',pretty(m.sharpe)],['체결',m.trades+'건']]);
 $('step').max=Math.max(0,r.policy.decisions.length-1);$('step').value=0;display();
 $('comparison').replaceChildren(table(['전략','수익률','수수료','매도세'],Object.entries(r.comparisons||{}).map(([k,v])=>[k,pct(v.return_pct),v.fees,v.taxes])));
 const j=info.jobs.find(x=>x.id===val('run'));show('learning',j?{학습:j.detail.metrics||'공유 Q 기준 전략',사용량:j.detail.usage||{},실행:j.id}:{});
 show('metrics',m)
}
async function replay(newPeriod=false){
 clearReport();
 const id=val('run'),revision=reportRevision;
 if(!id)throw Error('완료된 실험을 먼저 선택하세요.');
 const r=await task(newPeriod?'score':'replay',{id,recipe:recipe(),new_period:newPeriod});
 if(revision!==reportRevision||id!==val('run'))return;
 draw(r,id,newPeriod);
 if(newPeriod)status('새 기간 탐색 결과 · 재학습 0회')
}
$('step').oninput=()=>guard(display);
$('chart').onclick=e=>{if(!report||$('step').disabled)return;const b=$('chart').getBoundingClientRect();$('step').value=Math.round(((e.clientX-b.x)/b.width*810-86)/712*(report.policy.curve.length-1));display()};
click('preview',preview);click('train',()=>train());click('replay',replay);click('future',()=>replay(true));
for(const [id,cmd] of [['infer','step'],['timing','timing']])click(id,async()=>{
 const revision=reportRevision;
 const r=await task(cmd,{id:val('run'),recipe:recipe(),step:cmd==='step'?num('step'):null,new_period:report?.newPeriod??false});
 if(revision===reportRevision)show('trace',r.decision||r.scenarios)
});
async function review(id){
 reviewed=await api('review',{id});
 show('reviewDeps',environments.format(reviewed.environment?.requirements));
 show('sourceText',JSON.stringify(reviewed.project,null,2)+'\n'+reviewed.source);$('sourceReview').showModal()
}
function syncExample(){
 const p=info.projects.find(p=>p.id===val('exampleProject'));
 $('exampleForm').hidden=p?.schema!==1;$('goStudy').hidden=p?.schema!==2;
 environments.card('exampleEnv',p);$('codeView').disabled=!p;
 $('runCheck').disabled=$('exTrain').disabled=busy||!environments.runnable(p);
 $('exReplay').disabled=$('exInfer').disabled=busy||!environments.jobReady(val('exRun'));
 $('exCompare').disabled=busy||!environments.jobReady(val('exRun'))||!environments.jobReady(val('exOther'))||val('exRun')===val('exOther')
}
for(const id of ['exampleProject','exRun','exOther'])$(id).onchange=syncExample;
click('reloadProjects',refresh);click('review',()=>review(val('project')));click('codeView',()=>review(val('exampleProject')));
click('runCheck',async()=>show('exResult',await task('check',{project:val('exampleProject')})));
click('exTrain',async()=>{
 const job=await task('example_train',{project:val('exampleProject'),seed:num('exSeed'),epochs:num('exEpochs')});
 await refresh();$('exRun').value=job.id;syncExample();show('exResult',{id:job.id,status:job.status,metrics:job.detail.metrics})
});
click('exInfer',async()=>show('exResult',await task('example_step',{id:val('exRun'),step:num('exStep')})));
click('exReplay',async()=>show('exResult',await task('example_replay',{id:val('exRun')})));
click('exCompare',async()=>show('exResult',await task('example_compare',{left:val('exRun'),right:val('exOther')})));
click('dismiss',()=>$('sourceReview').close());
click('trust',async()=>{
 const {id,digest}=reviewed.project;
 try{await api('trust',{id,digest})}finally{$('sourceReview').close()}
 await refresh();status(environments.needsSetup(id)?'코드를 승인했어요. 환경 관리에서 설치할 패키지를 확인하세요.':'검토한 코드 버전을 승인했어요.')
});
function plan(r){planID=r.id;show('planSummary',r.count+'건 · 완료 '+r.completed+'건 · 남은 예산 '+r.remaining_budget+'회');show('batchInfo',r);$('batchRun').disabled=false}
async function plans(){const list=await task('batch_list');options('batches',[['','계획 선택'],...list.map(p=>[p.id,p.id.slice(0,10)])]);$('batches').value=planID}
click('estimate',async()=>{plan(await task('batch_plan',{recipes:JSON.parse(val('variants')).map(v=>merge(recipe(),v)),seeds:csv('seeds').map(Number)}));await plans()});
$('batches').onchange=()=>guard(async()=>{if(val('batches'))plan(await task('batch_status',{id:val('batches')}))});
for(const id of ['batchRun','retry'])click(id,async()=>{plan(await task('batch_run',{id:planID,retry:id==='retry'}));await refresh()});
click('rank',async()=>show('batchInfo',await task('batch_compare',{id:planID})));
click('stopBatch',async()=>{await api('batch_stop');status('현재 실험이 끝나면 중단합니다.')});
click('exit',async()=>{
 const s=await api('activity');
 if((s.busy||s.collecting)&&!confirm('현재 시세 수집을 중단하고 진행 중인 학습을 마친 뒤 종료할까요? 일괄 실험은 현재 항목까지만 실행됩니다.'))return;
 await api('exit');quitting=true;
 status(s.busy?'현재 작업을 마치고 종료합니다.':'연구실 연결이 종료됐어요. 창을 닫아도 됩니다.')
});
function activity(s){
 $('trayPanel').hidden=!s.tray;
 $('trayAction').hidden=!s.control;
 $('trayAction').dataset.action=s.control||'';
 show('trayAction',s.control==='resume'?'이어서 실행':'일시정지');
 const progress=s.total?' · '+s.done+' / '+s.total:'';
 show('trayNote',s.closing?'현재 작업 완료 후 종료합니다.':s.pausing?'안전하게 멈출 시점을 기다립니다.':
  s.control==='resume'?'일시정지 · 트레이에서 재개할 수 있어요.':
  s.busy?'백그라운드 실행 중'+progress:'트레이 실행 중 · 탭을 닫아도 연구실이 유지됩니다.')
}
click('trayAction',async()=>{await api('control',{action:$('trayAction').dataset.action});activity(await api('activity'))});
async function watch(){
 if(quitting)return;
 try{
  const s=await api('activity');activity(s);
  if(!busy&&observed!==s.serial){
   if(s.busy)status('다른 창 또는 트레이에서 작업 중입니다.');
   else{
    observed=s.serial;
    const last=await api('status');
    status(last.error||'백그라운드 작업이 끝났어요.',!!last.error);
    if(last.cmd==='batch_run'&&last.result)plan(last.result)
   }
   await refresh()
  }
  setTimeout(watch,1200)
 }catch(e){if(!quitting)status('연구실 연결이 종료됐어요. 실행기를 다시 열어 주세요.')}
}
environments.init();dm.init();
guard(async()=>{
 await refresh();const s=await api('activity');activity(s);
 if(s.tray){
  const saved=await api('last_form');
  if(saved){for(const k of fields)if(typeof saved[k]==='string')$(k).value=saved[k];sync()}
  setTimeout(watch,800)
 }
 if(location.pathname==='/datasets'){tab('data');return}
 if(s.busy||s.closing){status('진행 중인 백그라운드 작업에 연결했어요.');return}
 if(s.control==='resume'){status('이전 실행을 이어갈 수 있어요.');return}
 await plans();await preview()
});
