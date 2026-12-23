'use strict';

// A project trust decision never authorizes an installation. The installation
// grant stays in this window and is discarded on dismissal or a source change.
const environments=(()=>{
 const labels={builtin:'추가 설치 없음',missing:'설치 필요',ready:'준비 완료',changed:'다시 확인 필요'};
 const sources={offline:'오프라인 · 로컬 휠 파일',pypi:'온라인 · pypi.org'};
 const find=id=>info?.projects.find(p=>p.id===id);
 const ready=p=>p?.environment?.ready===true||p?.environment?.state==='builtin';
 const runnable=p=>!!p?.trusted&&ready(p);
 const needsSetup=id=>!!id&&id!=='shared_q'&&!ready(find(id));
 const format=pins=>pins?.length?pins.join('\n'):'추가 패키지 없음';
 let selected=null,grant=null,revision=0,installing=false;
 function badge(node,p){
   node.classList.toggle('ready',ready(p));
   node.textContent=labels[p?.environment?.state]||'상태 확인 필요'
 }
 function description(p){
   const env=p.environment;
   if(!env)return '목록을 갱신해 실행 환경을 확인하세요.';
   const pins=env.requirements||[];
   const packages=pins.slice(0,2).join(', ')+(pins.length>2?' 외 '+(pins.length-2)+'개':'');
   const about=env.state==='builtin'?'처음 실행할 때 프로젝트 전용 환경을 만듭니다.':packages;
   const note=!p.trusted?'실행 전 코드를 검토하고 승인하세요.':!ready(p)?'환경을 준비한 뒤 실행하세요.':'';
   return [about,note].filter(Boolean).join(' ')
 }
 function card(box,p){
   const panel=$(box);panel.hidden=!p;if(!p)return;
   badge(panel.querySelector('.envBadge'),p);
   panel.querySelector('p').textContent=description(p);
   panel.querySelector('button').disabled=busy||installing
 }
 function jobReady(id){
   if(!id)return false;
   const project=info?.jobs.find(j=>j.id===id)?.spec.project;
   if(!project)return false;
   if(project.id==='shared_q')return true;
   const current=find(project.id);
   return runnable(current)&&current.digest===project.digest
 }
 function check(cmd,args){
   const recipes=cmd==='batch_plan'?args.recipes:(args.recipe?[args.recipe]:[]);
   for(const r of recipes){
     if(needsSetup(r.project))throw Error(r.project+' 프로젝트의 환경 관리에서 의존성을 먼저 설치하세요.')
   }
   if(['example_train','check'].includes(cmd)&&!runnable(find(args.project))){
     throw Error('프로젝트 코드를 승인하고 실행 환경을 준비하세요.')
   }
 }
 function message(note,bad=false){
   show('envStatus',note);$('envStatus').classList.toggle('error',bad)
 }
 function discard(){
   revision++;grant=null;
   $('envConfirmation').hidden=$('envInstall').hidden=true;
   $('envInstall').disabled=true;$('envConsent').checked=false;
   $('envSummary').replaceChildren();$('envWheelList').open=false;show('envWheels','');
   $('envPlan').disabled=false;message('')
 }
 function changeSource(){
   discard();const offline=val('envSource')==='offline';
   $('envWheelhouse').hidden=!offline;
   show('envWheelhouse',info.wheels||'작업 공간의 wheels 폴더');
   show('envSourceNote',offline?
     '필요한 패키지와 추가 의존성의 .whl 파일을 아래 폴더에 넣으세요. 인터넷에 연결하지 않습니다.':
     '설치를 승인하면 PyPI에서 패키지와 추가 의존성을 다운로드합니다.')
 }
 function details(p){
   const env=p.environment;
   show('envTitle',p.id+' · 프로젝트 환경');badge($('envBadge'),p);
   show('envDescription',env?.message||description(p));
   const facts=[['코드 승인',p.trusted?'승인 완료':'승인 필요'],['프로젝트 지문',p.digest.slice(0,16)]];
   if(env?.python)facts.push(['Python',env.python]);
   if(env?.source)facts.push(['설치 출처',sources[env.source]]);
   if(env?.key&&env.key!==p.digest)facts.push(['환경 지문',env.key.slice(0,16)]);
   $('envFacts').replaceChildren(table([],facts));
   $('envFramework').hidden=!env?.framework?.length;
   $('envFramework').open=false;show('envBasePins',format(env?.framework));
   show('envRequirements',format(env?.requirements));
   $('envResolved').hidden=!env?.packages?.length;
   $('envResolved').open=false;
   show('envPackages',format(env?.packages));
   $('envReview').hidden=p.trusted;
   $('envSetup').hidden=!p.trusted||!env?.requirements?.length||ready(p);
   $('envSource').disabled=false;$('envSource').value='offline';changeSource();
   if(!p.trusted)message('코드 검토에서 이 버전을 승인한 뒤 환경을 준비하세요.')
 }
 function open(id){
   const p=find(id);
   if(!p||installing||busy)throw Error('프로젝트 목록과 현재 작업을 확인하세요.');
   selected=p;details(p);$('envDialog').showModal()
 }
 async function plan(){
   if(!selected?.trusted||installing)return;
   discard();const generation=revision,p=selected,source=val('envSource');
   $('envPlan').disabled=true;message('설치할 패키지와 Python 버전을 확인하고 있어요.');
   try{
     const review=await api('env_plan',{id:p.id,source});
     if(revision!==generation)return;
     if(review.id!==p.id||review.digest!==p.digest||review.source!==source||!review.key||!review.token||
         !review.requirements?.length||JSON.stringify(review.requirements)!==JSON.stringify(p.environment.requirements))
       throw Error('프로젝트가 변경되었습니다. 창을 닫고 목록을 갱신한 뒤 다시 검토하세요.');
     const facts=[['프로젝트',p.id+' · '+p.digest.slice(0,12)],['Python',review.python],
       ['출처',sources[source]],['직접 의존성',review.requirements.join(', ')],['환경 지문',review.key.slice(0,16)]];
     $('envWheelList').hidden=source!=='offline';
     if(source==='offline'){
       facts.splice(3,0,['폴더',review.wheelhouse||info.wheels]);
       show('envWheels',Object.entries(review.wheels||{}).map(([name,hash])=>name+'\n'+hash).join('\n\n')||'사용 가능한 휠이 없습니다.')
     }
     $('envSummary').replaceChildren(table([],facts));grant=review;
     $('envInstall').hidden=$('envConfirmation').hidden=false;
     message('설치할 환경을 확인하세요. 아직 설치를 시작하지 않았습니다.');
     $('envConsent').focus({preventScroll:true});
     $('envDialog').scrollTop=$('envDialog').scrollHeight
   }catch(e){if(revision===generation)message(e.message,true)}
   finally{if(revision===generation)$('envPlan').disabled=false}
 }
 async function install(){
   const approved=grant;
   if(!approved||installing||!$('envConsent').checked||approved.source!==val('envSource')||
      approved.digest!==selected?.digest||approved.id!==selected.id)return;
   discard();installing=true;
   $('envPlan').disabled=$('envSource').disabled=true;
   message('전용 환경을 만들고 패키지를 검증하고 있어요. 이 창을 닫아도 설치가 계속됩니다.');
   let error=null;
   try{
     await task('env_install',{id:approved.id,key:approved.key,token:approved.token,confirmed:true});
     if(val('project')===approved.id){expected=null;clearReport()}
   }catch(e){error=e}
   finally{installing=false}
   try{await refresh()}catch(e){error=error||e}
   const p=find(approved.id);
   if(!error&&(!ready(p)||p.digest!==approved.digest))error=Error('새 환경을 확인할 수 없습니다. 목록 갱신 후 다시 확인하세요.');
   const result=error?error.message:approved.id+' 전용 환경을 준비했습니다. 설치된 버전을 확인할 수 있어요.';
   if($('envDialog').open&&selected?.id===approved.id){
     if(p&&p.digest===approved.digest){
       selected=p;details(p);
       if(error){$('envSource').value=approved.source;changeSource()}
       else $('envResolved').open=true
     }else $('envSetup').hidden=true;
     message(result,!!error)
   }
   status(result,!!error)
 }
 function init(){
   click('studyEnvironment',()=>open(val('project')));
   click('manageEnvironment',()=>open(val('exampleProject')));
   click('envReview',()=>{const id=selected.id;$('envDialog').close();return review(id)});
   click('envClose',()=>$('envDialog').close());
   $('envDialog').onclose=()=>{discard();selected=null};
   $('envSource').onchange=changeSource;
   $('envConsent').onchange=()=>{$('envInstall').disabled=!grant||!$('envConsent').checked};
   click('envPlan',plan);click('envInstall',install)
 }
 return {init,card,ready,runnable,jobReady,needsSetup,format,check}
})();
