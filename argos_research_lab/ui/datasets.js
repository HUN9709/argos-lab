'use strict';
// Dataset actions run independently of the training queue. No credentials in forms or storage.
const dm=(()=>{
 const periods={'1m':'1분','5m':'5분','1h':'1시간','1d':'일봉'};
 const providers={kiwoom_kr:'키움 국내 모의',kiwoom_us:'키움 미국 모의',alpaca:'Alpaca Paper',csv:'Lab CSV',argos_csv:'ARGOS CSV',synthetic:'합성 시세',saved:'저장본'};
 const modes={temporary:'임시',cache:'캐시',persistent:'영구'};
 const names={open:'시가',high:'고가',low:'저가',close:'종가',volume:'거래량'};
 const accounts={cash:'현금',equity:'순자산',available_cash:'가용 현금',reserved_cash:'예약금',held:'보유 여부'};
 const byProject=id=>info?.projects.find(p=>p.id===id);
 const setting=id=>JSON.parse(val(id)||'{}');
 const set=(id,v)=>{$(id).value=v};
 const projectName=id=>id==='shared_q'?'공유 Q':id;
 const items=(symbols=[])=>symbols.slice(0,3).join(', ')+(symbols.length>3?' 외 '+(symbols.length-3)+'개':'');
 const title=d=>[items(d.symbols)||d.id.slice(0,9),periods[d.interval],modes[d.mode]].filter(Boolean).join(' · ');
 const specText=s=>s?s.inputs.map(g=>periods[g.interval]+' × '+(g.length||1)+'봉 · '+g.fields.map(f=>names[f]).join('·')).join(' / ')+(s.account?.length?' | '+s.account.map(a=>accounts[a]).join('·'):''):'가격 방향 · 보유 여부';
 let kind='broker',grant=null,loading=false,timer,focused='',revision=0,lastCheck=null,collecting=false,
     editTarget=null,latest='',drafts=new Map();
 function study(desc){
   let custom;
   try{custom=setting('extra').inputs}catch{}
   $('editStudy').disabled=!desc?.options?.editable_inputs;
   try{show('inputs',(custom&&desc?'실험 설정 · ':'')+specText(desc?(custom||desc.inputs):null))}
   catch{show('inputs','입력 규격을 확인하세요.')}
 }
 function init(){
   for(const b of document.querySelectorAll('[data-kind]'))b.onclick=()=>choose(b.dataset.kind);
   click('toData',()=>tab('data'));
   click('dmOpen',()=>window.open('/datasets#'+token,'_blank','noopener'));
   click('dmLimits',async()=>{await refresh();show('dmStorageError','');$('dmStorage').showModal()});
   click('dmCloseStorage',()=>$('dmStorage').close());
   click('saveLimits',async()=>{
     try{
       await api('limits',{max:Math.round(num('max')*1e9),free:Math.round(num('free')*1e9),policy:val('onFull')});
       await refresh();$('dmStorage').close();status('저장 설정을 반영했어요.')
     }catch(e){show('dmStorageError',e.message)}
   });
   click('dmRefresh',async()=>{await refresh();await monitor()});
   click('dmDemo',()=>{choose('synthetic');$('tickers').focus()});
   for(const key of ['provider','dmMarket'])$(key).onchange=()=>configure(true);
   $('dmFormat').onchange=csvHint;
   for(const key of ['dmInterval','dmExchange'])$(key).onchange=existing;
   $('dmRequest').oninput=invalidate;
   $('dmSelection').oninput=()=>{invalidateCheck();show('dmCheckState','조건을 바꿨어요. 다시 검사하세요.')};
   click('dmCheck',()=>inspect(focused,true));
   click('feed',prepare);
   click('dmAuthorize',authorize);
   click('dmStartJob',start);
   click('dmBack',()=>$('dmApproval').close());
   click('dmCancel',async()=>{await api('collect_cancel');await monitor()});
   click('dmCancelEdit',()=>$('dmEditor').close());
   click('dmAdd',()=>addGroup({interval:'1h',length:1,fields:['close']}));
   click('dmReset',()=>loadEditor(byProject(editTarget.id).inputs));
   click('dmApply',apply);
   $('dmEditor').oninput=width;
   click('editStudy',()=>openEditor(val('project'),setting('extra').inputs,true));
   $('project').addEventListener('change',()=>{
     const r=settingSafe();
     if(r?.inputs){delete r.inputs;set('extra',JSON.stringify(r));sync()}
   });
   $('saved').addEventListener('change',()=>fillSource(info.datasets.find(d=>d.id===val('saved'))));
   $('source').addEventListener('change',()=>{if(val('source')==='saved')fillSource(info.datasets.find(d=>d.id===val('saved')))});
   const now=new Date(),iso=d=>new Date(d.getTime()-60000*d.getTimezoneOffset()).toISOString().slice(0,10);
   now.setDate(now.getDate()-1);set('to',iso(now));now.setDate(now.getDate()-6);set('from',iso(now));
   choose('broker')
 }
 function settingSafe(){try{return setting('extra')}catch{return null}}
 function fillSource(d){
   if(!d?.symbols)return;
   set('market',d.market);set('interval',d.interval);set('symbols',(d.requested?.symbols||d.symbols).join(','));
   set('decision',d.interval==='1m'?'5m':d.interval);
   const r=settingSafe();
   if(r){r.selection={...d.requested,calendar:d.calendar||{}};delete r.selection.symbols;set('extra',JSON.stringify(r))}
   expected=null;sync()
 }
 function choose(next){
   kind=next;
   for(const b of document.querySelectorAll('[data-kind]'))b.classList.toggle('chosen',b.dataset.kind===kind);
   for(const e of document.querySelectorAll('#dmRequest [data-source]'))e.hidden=!e.dataset.source.split(' ').includes(kind);
   show('feed',kind==='broker'?'조회 예상량 확인':kind==='csv'?'CSV 가져오기':'합성 데이터셋 만들기');
   configure(true);csvHint()
 }
 function csvHint(){
   show('dmCsvHint',val('dmFormat')==='csv'?'UTF-8 · symbol,ts,open,high,low,close,volume 필수. ts는 봉 종료 시각(UTC 초 또는 시차 포함 ISO)입니다.':'UTF-8 · symbol,date,time,interval,open,high,low,close,volume 순서. 한국 시각 봉 시작을 종료 시각으로 바꿉니다. 별도 15:30 종가 표시는 제외합니다.')
 }
 function configure(reset){
   const provider=val('provider'),kr=kind==='broker'?provider==='kiwoom_kr':val('dmMarket')==='KR';
   $('dmExchangeBox').hidden=kind==='csv';
   options('dmExchange',(kr?['KRX']:['NASDAQ','NYSE','AMEX']).map(v=>[v,v]));
   $('dmExchange').disabled=kr;
   options('dmInterval',Object.entries(periods).filter(([k])=>kind==='synthetic'||k==='1m'||(kr&&k==='5m')));
   if(reset){
     set('dmInterval',kind==='broker'?'1m':'5m');
     set('tickers',kind==='synthetic'?'AAA,BBB':kr?'005930':'AAPL')
   }
   show('dmNotice',(kr?'한국 현지 정규장 · 동시호가 공백은 별도로 검사합니다.':'뉴욕 현지 정규장 · 가격은 0.0001 USD 단위입니다.')+' 기본 프로필의 모의 키를 사용합니다. 범위 승인 전에는 접속하지 않습니다.');
   existing();invalidate()
 }
 function invalidate(){grant=null;$('dmEstimate').hidden=true;show('query','')}
 function existing(){
   const list=(info?.datasets||[]).filter(d=>d.mode!=='temporary'&&d.provider===val('provider')&&d.interval===val('dmInterval')&&d.exchange===val('dmExchange'));
   options('dmExisting',[['','새로 수집'],...list.map(d=>[d.id,title(d)+' · '+d.id.slice(0,8)])])
 }
 function query(){
   const calendar=setting('dmHours');
   if(!calendar||Array.isArray(calendar)||typeof calendar!=='object')throw Error('단축장 날짜와 시간을 확인하세요.');
   for(const d of csv('dmClosed'))calendar[d]=null;
   return {provider:val('provider'),symbols:csv('tickers'),start:val('from'),end:val('to'),mode:val('dmMode'),
     exchange:val('dmExchange'),interval:val('dmInterval'),calendar,max_pages:num('dmPages'),saved:val('dmExisting')?[val('dmExisting')]:[]}
 }
 async function prepare(){
   if(loading||collecting)return;
   invalidate();loading=true;$('feed').disabled=true;
   try{
     if(kind==='broker'){
       const request=query(),p=await api('dataset_plan',{query:request});
       if(kind!=='broker'||JSON.stringify(request)!==JSON.stringify(query()))throw Error('조회 조건이 바뀌었습니다. 다시 계산하세요.');
       grant=p;const {token:unused,...summary}=p;
       show('query',summary);$('dmEstimate').hidden=false;
       tiles('dmPlanTiles',[['예상 행 수',pretty(p.expected_rows)],['최소 페이지',pretty(p.estimated_pages)]]);
       show('dmEstimateNote',pretty(p.stored_rows)+'행 재사용 · 신규 약 '+pretty(p.estimated_bytes/1000000)+' MB · 최대 '+pretty(p.max_pages)+'페이지. '+(p.exceeds_budget?'최소 페이지보다 한도가 낮아 일부만 수집됩니다.':'연속 조회에 따라 실제 페이지 수가 늘어날 수 있어요.'));
       show('dmAuthorize',p.missing_rows?'수집 범위 검토':'기존 자료로 구성');
       status('조회 계획을 확인했어요. 아직 증권사에 접속하지 않았습니다.')
     }else{
       const source=kind==='synthetic'?{type:kind,market:val('dmMarket'),symbols:csv('tickers'),start:val('from'),days:num('dmDays'),exchange:val('dmExchange'),interval:val('dmInterval')}:{type:val('dmFormat'),path:val('dmFile')};
       source.mode=val('dmMode');const created=await api('dataset_create',{source});
       await refresh();await inspect(created.id);
       status(pretty(created.count)+'행을 준비했어요.'+(created.excluded?' 15:30 별도 종가 표시 '+created.excluded+'행 제외.':''))
     }
   }finally{loading=false;$('feed').disabled=collecting}
 }
 function authorize(){
   const p=grant;if(!p)return;
   $('dmScope').replaceChildren(table(['항목','확인할 범위'],[
     ['공급자',providers[p.provider]+' · '+p.exchange+' · '+p.feed],['종목',p.symbols.join(', ')],
     ['기간',p.start+' ~ '+p.end+' · '+p.days.length+'거래일'],['원본',periods[p.interval]+' · '+p.timezone+' · 정규장'],
     ['휴장·단축장',Object.entries(p.calendar).map(([d,s])=>d+' '+(s?s.join('~'):'휴장')).join(', ')||'평일 기본값'],
     ['보관',modes[p.mode]+' · 기존 '+pretty(p.stored_rows)+'행 재사용'],['신규 조회',pretty(p.missing_rows)+'행 · 최대 '+p.max_pages+'페이지']
   ]));
   show('dmStartJob',p.missing_rows?'이 범위로 한 번 수집':'저장본 사용');
   $('dmApproval').showModal()
 }
 async function start(){
   const p=grant;$('dmApproval').close();invalidate();
   if(!p)throw Error('조회 조건을 다시 확인하세요.');
   const state=await api('collect_start',{token:p.token,fingerprint:p.fingerprint,confirmed:true});
   latest='';await monitor(state)
 }
 async function monitor(job){
   clearTimeout(timer);
   const s=job||await api('collect_status');
   collecting=['running','cancelling'].includes(s.state);$('feed').disabled=loading||collecting;
   $('dmProgress').hidden=s.state==='idle';if(s.state==='idle')return;
   $('dmCancel').hidden=!collecting;$('dmCancel').disabled=s.state==='cancelling';
   $('dmBar').max=s.total||1;$('dmBar').value=s.total?s.done:collecting?0:1;
   const summary=[providers[s.provider],s.symbol,collecting?s.day:'',pretty(s.pages)+'페이지 사용 (한도 '+pretty(s.max_pages)+')',
       s.report?pretty(s.report.count)+'행 · 누락 '+pretty(s.report.missing_rows)+'행':'',s.message].filter(Boolean).join(' · ');
   show('dmState',summary);
   if(collecting){timer=setTimeout(()=>guard(()=>monitor()),650);return}
   const final=[s.fingerprint,s.dataset_id,s.state].join('/');
   if(latest!==final){
     latest=final;
     if(s.dataset_id){await refresh();if(info.datasets.some(d=>d.id===s.dataset_id))await inspect(s.dataset_id)}
     status(summary,s.state==='failed')
     if(s.state!=='failed'&&s.report?.missing_rows)$('status').className='dmPartial'
   }
 }
 async function enter(){
   document.title='데이터셋 관리 · ARGOS Lab';
   await refresh();status('보관한 시세를 선택하거나 새 데이터셋을 만드세요.');await monitor()
 }
 function library(list){
   const data=[...list].reverse();
   const previous=val('saved');
   options('saved',data.map(d=>[d.id,title(d)+' · '+d.id.slice(0,9)]));
   if(previous&&!data.some(d=>d.id===previous)&&val('source')==='saved'){
     set('saved','');expected=null;clearReport()
   }
   existing();
   if(focused&&!data.some(d=>d.id===focused)){
     focused='';invalidateCheck();$('dmDetails').hidden=true;$('dmGuide').hidden=false;show('dmRef','')
   }
   show('dmCount',data.length+'개');$('dmEmpty').hidden=!!data.length;
   const meter=el('progress');meter.max=info.storage.max_bytes;meter.value=info.storage.bytes;
   meter.setAttribute('aria-label','저장 한도 사용량');$('dmUsage').replaceChildren(meter);
   const listNode=$('dmList');listNode.replaceChildren();
   if(!data.length)return;
   const rows=data.map(d=>{
     const link=btn(d.symbols?items(d.symbols):d.id.slice(0,10),()=>inspect(d.id));
     link.className='dmPick';link.dataset.ref=d.id;link.title=d.id;
     link.setAttribute('aria-pressed',d.id===focused);
     const cell=el('div');cell.append(link,el('div',(providers[d.provider]||'저장본')+(d.interval?' · '+periods[d.interval]:''),'dmMuted'));
     const action=el('div');action.append(el('div',modes[d.mode]+(d.protected?' · 보호':''),'dmMode'));
     if(d.mode==='temporary')action.append(btn('해제',async()=>{
       if(!confirm('임시 원본을 메모리에서 해제할까요? 이 버전으로 다시 실행할 수 없게 됩니다.'))return;
       await api('dataset_discard',{id:d.id});await refresh();status('임시 원본을 해제했어요.')
     }));
     const count=el('div',pretty(d.count));
     if(d.missing)count.append(el('div',pretty(d.missing)+' 누락','dmWarn'));
     return [cell,d.start?d.start+' ~ '+d.end:'선택 후 확인',count,action]
   });
   listNode.append(table(['종목 · 출처','현지 기간','행 수','보관'],rows))
 }
 function invalidateCheck(){
   revision++;lastCheck=null;$('dmMatches').replaceChildren()
 }
 function selection(meta){
   const start=val('dmStart'),end=val('dmEnd'),calendar={...meta.calendar};
   if(!start||!end||start>end)throw Error('사용 기간을 확인하세요.');
   if(val('dmSession')==='continuous'){
     if(meta.market!=='KR'||meta.interval==='1d')throw Error('국내 분봉에서 사용할 수 있어요.');
     for(let t=Date.parse(start);t<=Date.parse(end);t+=86400000){
       const date=new Date(t),key=date.toISOString().slice(0,10);
       if(date.getUTCDay()%6===0||calendar[key]===null)continue;
       const [open,close]=calendar[key]||['09:00','15:30'];
       calendar[key]=[open,close<'15:20'?close:'15:20']
     }
   }
   const query={start,end,calendar,decision:val('dmDecision'),symbols:csv('dmSymbols'),intraday:val('dmHold')==='intraday'};
   if(val('dmTrainEnd')||val('dmValEnd')){
     if(!val('dmTrainEnd')||!val('dmValEnd'))throw Error('학습 종료일과 검증 종료일을 함께 지정하세요.');
     query.train_end=val('dmTrainEnd');query.validation_end=val('dmValEnd')
   }
   return query
 }
 let current;
 async function inspect(id,again=false){
   const item=info.datasets.find(d=>d.id===id);if(!item)throw Error('데이터셋 목록을 갱신해 주세요.');
   if(!again){
     focused=id;drafts.clear();current=item;
     for(const node of document.querySelectorAll('.dmPick'))node.setAttribute('aria-pressed',node.dataset.ref===id);
     $('dmGuide').hidden=true;$('dmDetails').hidden=false;$('dmSelection').hidden=true;
     $('dmSummary').replaceChildren();$('dmGaps').hidden=true;show('dmNote','');show('dmRef',id.slice(0,12));
     set('dmFeatures','');set('dmTrainEnd','');set('dmValEnd','');set('dmHold','carry');
   }
   invalidateCheck();const rev=revision;show('dmCheckState','시세와 입력 규격을 확인하고 있어요…');
   try{
     const request={id};
     if(again){
       request.selection=selection(current);request.features=val('dmFeatures')||undefined;
       request.overrides=Object.fromEntries(drafts)
     }
     const result=await api('dataset_check',request);
     if(rev!==revision)return;
     const d=current=result.meta;
     if(!again){
       const request=d.requested||d;
       set('dmStart',request.start);set('dmEnd',request.end);set('dmSymbols',request.symbols.join(','));
       options('dmDecision',Object.entries(periods));set('dmDecision',result.selection.decision);
       set('dmSession','full');$('dmSession').disabled=d.market!=='KR'||d.interval==='1d';
       $('dmSelection').hidden=false
     }
     tiles('dmSummary',[['원본',d.exchange+' · '+periods[d.interval]],['종목',d.symbols.length+'개'],['시세가 있는 날',d.days+'일'],['시세',pretty(d.count)+'행']]);
     show('dmNote',[d.start+' ~ '+d.end,d.timezone,d.scale===10000?'가격 단위 0.0001 USD':'',
       d.missing?'요청 범위에서 '+pretty(d.missing)+'행 누락. 빈 봉은 자동으로 채우지 않습니다.':'',
       d.missing&&d.market==='KR'?'장 마감 구간이 비어 있으면 국내 09:00~15:20을 선택하고 다시 검사하세요.':'',
       d.excluded?'15:30 종가 표시 '+d.excluded+'행 제외':''].filter(Boolean).join(' · '));
     $('dmGaps').hidden=!d.gaps?.length;
     if(d.gaps?.length)$('dmGapTable').replaceChildren(table(['종목','날짜','누락 (최대 100건 표시)'],d.gaps.map(g=>[g.symbol,g.day,g.missing])));
     lastCheck=result;renderMatches(result)
   }catch(e){if(rev===revision)show('dmCheckState',e.message);throw e}
 }
 function renderMatches(result){
   const matches=result.algorithms,ok=matches.filter(a=>a.compatible).length;
   show('dmCheckState',ok+' / '+matches.length+'개 호환 · 입력 검사만 수행');
   const rows=matches.map(a=>{
     const action=el('div',null,'dmActions'),proj=byProject(a.id),verified=a.id==='shared_q'||proj?.trusted;
     const apply=btn('실험 설계',()=>use(a));apply.disabled=!a.compatible;apply.className='dmUse';
     if(a.editable)action.append(btn('입력 편집',()=>openEditor(a.id,a.inputs,false)));
     action.append(apply);
     const spec=el('div');spec.append(el('b',projectName(a.id)),el('div',specText(a.inputs),'dmMuted'));
     if(!verified)spec.append(el('div','실행 전 코드 승인 필요','dmMuted'));
     if(environments.needsSetup(a.id))spec.append(el('div','패키지 설치 필요','dmMuted'));
     const check=el('div');check.append(el('b',a.compatible?'사용 가능':'조건 확인',a.compatible?'dmOk':'dmWarn'));
     const s=a.spans;
     check.append(el('div',a.compatible?[s.train,s.validation,s.test].map(pretty).join(' / '):a.reason,'dmMuted'));
     return [spec,check,action]
   });
   $('dmMatches').replaceChildren(table(['알고리즘 · 입력','학습 / 검증 / 평가','작업'],rows),el('p','시점 수는 예열과 구간 분리를 반영합니다. 단일 종목 Q 예제는 합성 전용입니다.','dmMuted'))
 }
 async function use(a){
   if(!lastCheck||!lastCheck.algorithms.includes(a)||!a.compatible)throw Error('조건을 다시 검사하세요.');
   const d=lastCheck.meta,q={...lastCheck.selection};
   const extra=setting('extra');
   if(!extra||typeof extra!=='object'||Array.isArray(extra))throw Error('실험 설계의 레시피를 확인하세요.');
   for(const k of ['project','inputs','features','source'])delete extra[k];
   set('source','saved');set('saved',focused);set('project',a.id);set('market',d.market);
   set('interval',d.interval);set('decision',q.decision);
   set('symbols',(q.symbols||d.symbols).join(','));set('session',q.intraday?'intraday':'carry');
   delete q.intraday;delete q.decision;delete q.symbols;
   extra.selection=q;
   if(extra.account)delete extra.account.session_mode;
   if(drafts.has(a.id))extra.inputs=a.inputs;
   if(val('dmFeatures'))extra.features=val('dmFeatures');
   set('extra',JSON.stringify(extra,null,2));expected=null;clearReport();sync();tab('study');
   if(environments.needsSetup(a.id)){
     status('데이터셋을 선택했어요. 코드를 승인한 뒤 환경 관리에서 패키지를 준비하고 입력을 미리 확인하세요.');
     return
   }
   await preview();
   status('선택한 자료와 '+projectName(a.id)+' 입력을 적용했어요. 기존 가상 자본·비용 설정을 확인하세요.'+(d.scale===10000?' 금액 10,000단위가 1 USD입니다.':''))
 }
 function choices(box,source,checked){
   box.replaceChildren();
   for(const [key,name] of Object.entries(source)){
     const label=el('label'),c=el('input');c.type='checkbox';c.value=key;c.checked=checked.includes(key)||key==='held';c.disabled=key==='held';
     label.append(c,document.createTextNode(name));box.append(label)
   }
 }
 const checked=box=>Array.from(box.querySelectorAll('input:checked'),e=>e.value);
 function field(box,label,cls,values,value){
   const holder=el('label',label),control=el(values?'select':'input',null,cls);
   if(values){for(const [k,v] of Object.entries(values))control.add(new Option(v,k))}
   else{control.type='number';control.min=1;control.max=4096}
   control.value=value;holder.append(control);box.append(holder)
 }
 function addGroup(g){
   const box=el('div',null,'dmGroup'),row=el('div',null,'dmRow');
   field(row,'주기','period',periods,g.interval);field(row,'봉 수','length',null,g.length||1);
   field(row,'누락 처리','missing',{error:'필수 · 중단',zero:'선택 · 0',carry:'선택 · 직전 값'},g.required===false?(g.missing||'zero'):'error');
   row.append(btn('삭제',()=>{box.remove();width()}));
   const fields=el('div',null,'dmChecks');choices(fields,names,g.fields);
   box.append(row,fields);$('dmGroups').append(box);width()
 }
 function groups(){
   return Array.from($('dmGroups').children,g=>{
     const length=Number(g.querySelector('.length').value),fields=checked(g),missing=g.querySelector('.missing').value;
     return {interval:g.querySelector('.period').value,length,fields,required:missing==='error',missing,dimension:length*fields.length}
   })
 }
 function width(){
   show('dmEditError','');
   const list=groups(),n=list.reduce((t,g)=>t+g.dimension,0);
   $('dmAdd').disabled=list.length>=16;
   show('dmWidth','시세 '+pretty(n)+'개 + 계좌 '+checked($('dmAccount')).length+'개 · 외부 입력 포함 시세 최대 512개')
 }
 function openEditor(id,spec,study){
   const p=byProject(id);if(!p?.options?.editable_inputs)throw Error('입력이 고정된 프로젝트입니다.');
   editTarget={id,study};show('dmEditTitle',projectName(id)+' 입력 규격');
   loadEditor(spec||p.inputs);$('dmEditor').showModal()
 }
 function loadEditor(s){
   show('dmEditError','');$('dmGroups').replaceChildren();choices($('dmAccount'),accounts,s.account||[]);
   s.inputs.forEach(addGroup);width()
 }
 async function apply(){
   const inputs=groups(),account=checked($('dmAccount')),spec={schema:1,inputs,account};
   if(inputs.some(g=>!g.fields.length||!Number.isInteger(g.length)||g.length<1||g.length>4096)){
     show('dmEditError','각 주기의 봉 수와 시세 항목을 확인하세요.');return
   }
   if(!inputs.some(g=>g.required)||inputs.length>16||inputs.reduce((t,g)=>t+g.dimension,0)>512){
     show('dmEditError','최소 한 그룹은 필수여야 합니다. 16그룹, 시세 입력 512개까지 설정할 수 있어요.');return
   }
   $('dmEditor').close();
   if(editTarget.study){
     const extra=setting('extra');extra.inputs=spec;set('extra',JSON.stringify(extra,null,2));
     expected=null;clearReport();sync();
     if(environments.needsSetup(editTarget.id))status('입력을 적용했어요. 프로젝트 환경을 준비한 뒤 미리 확인하세요.');
     else await preview()
   }else{
     drafts.set(editTarget.id,spec);await inspect(focused,true)
   }
 }
 return {init,enter,study,library}
})();
