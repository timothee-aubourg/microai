'use strict';
/* The reader: one text, one picture that changes with the step. SCENES[lesson id]() gives {open?:fn, steps:[scene...]}; scene = {ctl(box),draw(c,w,h,t),say(),enter(),drag,live,group} */
var $=(q,r=document)=>r.querySelector(q),$$=(q,r=document)=>[...r.querySelectorAll(q)];const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
const el=(n,a={},...k)=>{const e=document.createElement(n);for(const i in a)i.startsWith('on')?e.addEventListener(i.slice(2),a[i]):e.setAttribute(i,a[i]);e.append(...k);return e};
const SCENES={};let lang='en',lesson=null,sc=[],cur=-1,prev=-1,mix=1,need=true,t0=0,W=0,H=0,last='';
const _=(en,fr)=>lang==='fr'?fr:en,NB='\u202f';
const nf=(x,d=0)=>{let s=Math.abs(x)<.5*10**-d?(0).toFixed(d):x.toFixed(d);let[a,b]=s.split('.');a=a.replace(/\B(?=(\d{3})+(?!\d))/g,_(',',NB));return(b?a+_('.',',')+b:a).replace('-','−')};
const UI={
 seg(box,items,get,set,name=''){const s=el('div',{class:'seg',role:'group','aria-label':name});const up=()=>[...s.children].forEach((b,i)=>b.setAttribute('aria-pressed',items[i][0]===get()));items.forEach(([v,t])=>s.append(el('button',{type:'button',onclick(){set(v);up();dirty()}},t)));up();box.append(s)},
 range(box,name,min,max,step,get,set,fmt){const o=el('output',{},fmt(get())),i=el('input',{type:'range',min,max,step,'aria-label':name,oninput(){set(+i.value);o.textContent=fmt(get());dirty()}});i.value=get();box.append(el('label',{},name,i,o))},
 keys(box,list,get,set){const s=el('div',{class:'keys',role:'group','aria-label':'Choose a letter'});const up=()=>[...s.children].forEach((b,i)=>b.setAttribute('aria-pressed',list[i]===get()));list.forEach(c=>s.append(el('button',{type:'button',onclick(){set(c);up();dirty()}},c)));up();box.append(s)}};
const dirty=()=>{need=true;said()},restart=()=>{t0=performance.now();need=true};
const cv=$('.stage canvas'),say=$('.say'),ctl=$('.ctl'),cover=$('.cover'),film=$('.film'),video=$('.film video'),BOOKS=JSON.parse($('#book').textContent),AT=document.currentScript.dataset;
function said(){const s=sc[cur],x=s&&s.say?s.say():'';if(x!==last)say.innerHTML=last=x}
function go(i,force){if(i===cur&&!force)return;prev=force?-1:cur;cur=i;mix=still||force?1:0;ctl.textContent='';const s=sc[i];if(s.enter)s.enter();if(s.ctl)s.ctl(ctl);ctl.classList.toggle('two',ctl.children.length>1);cover.classList.toggle('on',i===0&&!!lesson.film);cv.classList.toggle('drag',!!s.drag);t0=performance.now();stopFilm();last=null;dirty()}
function size(){const r=cv.parentElement.getBoundingClientRect(),d=Math.min(devicePixelRatio||1,2);W=r.width;H=r.height;cv.width=W*d;cv.height=H*d;cv.getContext('2d').setTransform(d,0,0,d,0,0);need=true}
let lt=0;function tick(t){const dt=Math.min(.05,(t-lt)/1000);lt=t;const s=sc[cur];if(s){if(mix<1){mix=Math.min(1,mix+dt/.45);need=true}
 if((need||s.live)&&!film.classList.contains('on')&&W){need=false;const c=cv.getContext('2d');c.clearRect(0,0,W,H);const e=mix*mix*(3-2*mix),p=sc[prev],x=mix<1&&p&&p!==s&&(!p.group||p.group!==s.group);
  if(x&&p.draw){c.globalAlpha=1-e;c.save();p.draw(c,W,H,0);c.restore()}
  if(s.draw){c.globalAlpha=x?e:1;c.save();s.draw(c,W,H,still?1e4:Math.max(0,t-t0)/1000);c.restore()}c.globalAlpha=1;if(s.live)said()}}requestAnimationFrame(tick)}
let stopAt=0;function openFilm(a,b){const f=lesson.film;
 if(video.dataset.f!==f){video.preload='auto';video.src=AT.films+f+'.mp4';video.dataset.f=f}stopAt=b||0;film.classList.add('on');const go=()=>{video.currentTime=a;video.play().catch(()=>{})};video.readyState?go():video.addEventListener('loadedmetadata',go,{once:true})}
function stopFilm(){video.pause();film.classList.remove('on');need=true}
video.addEventListener('timeupdate',()=>{if(stopAt&&video.currentTime>stopAt){stopAt=0;video.pause()}});
let steps=[],bar=null,sideFill=null,B0=null;const main=$('main.lesson'),end=()=>cur===steps.length;
function step(k){k=Math.max(0,Math.min(steps.length,k));const was=main.hidden;steps.forEach((s,i)=>{s.hidden=i!==k});main.hidden=k===steps.length;$('.after').hidden=k!==steps.length;if(k<steps.length){if(was)size();go(k,was||cur<0)}else{stopFilm();cur=k}
 const u=B0.ui,i=B0.lessons.indexOf(lesson),nx=B0.lessons[i+1],nm=s=>{const h=s&&$('h2',s);return h?h.textContent:''},fr=lang==='fr';
 bar(k+1,steps.length+1,k<steps.length-1?[_('Next','Suivant'),nm(steps[k+1])]:k<steps.length?[_('Next','Suivant'),_('What to remember','À retenir')]:nx?[_('Next lesson','Leçon suivante'),nx.title]:[_('Next chapter','Chapitre suivant'),AT.nextTitle],k===0&&i===0);
 const ch=+document.body.dataset.ch,L=B0.lessons.length;if(ch)M.place(ch,[location.hash,i*100+k+1,(L-1)*100+steps.length+1,i+1,k+1]);shelf(k,nm);M.lessonAt=i;if(M.tocAt)M.tocAt(i);window.dispatchEvent(new Event('step'));scrollTo(0,0)}
/* the right panel: the film of the lesson, or the part of it that belongs to this step, and the words that each step explains */
const addr=(L,k)=>'#'+lang+'/'+L.id+(k?'/'+(k<0?'end':'s'+k):''),mmss=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
function shelf(k,nm){const p=steps[k]&&$('.part',steps[k]),len=(($('.play',main)||{}).textContent||'').match(/\d+:\d+/);
 const play=()=>p?openFilm(+p.dataset.from,+p.dataset.to):openFilm(0),go=()=>{if(!main.hidden)return play();addEventListener('step',()=>setTimeout(play),{once:true});location.hash=addr(lesson,0)};
 const arts=lesson.film?[{film:true,kind:'Film',title:lesson.title,more:p?_('from ','à partir de ')+mmss(+p.dataset.from):len?len[0]:'',shot:el('img',{src:AT.films+lesson.film+'.jpg',alt:''}),go}]:[];
 const nodes=steps.map((s,i)=>({k:i,href:addr(lesson,i),name:i?nm(s):lesson.title,film:!i&&!!lesson.film,ideas:i?[...new Set($$('p > b',s).map(b=>b.textContent.trim().replace(/[.,:;]$/,'')))]:[]}));
 sideFill({cur:k,arts,nodes:[...nodes,{k:steps.length,href:addr(lesson,-1),name:_('What to remember','À retenir'),ideas:[]}]})}
function move(d){const i=B0.lessons.indexOf(lesson),k=cur+d;
 if(k<0){if(i>0)location.hash=addr(B0.lessons[i-1],-1);return}if(k>steps.length){if(i+1<B0.lessons.length)location.hash=addr(B0.lessons[i+1],0);else location.href=AT.next;return}
 location.hash=k===steps.length?addr(lesson,-1):addr(lesson,k)}
/* address: #lesson or #lesson/s3, with ?fr in front for French, so that every lesson has a link */
function route(){const m=location.hash.slice(1).match(/^(?:(en|fr)\/)?([a-z]*)(?:\/(\w+))?$/)||[];const l=m[1]&&BOOKS[m[1]]?m[1]:lang,B=BOOKS[l],L=B.lessons.find(x=>x.id===m[2])||B.lessons[0];if(L!==lesson||l!==lang){lang=l;show(B,L)}B0=B;const q=m[3]||'';step(q==='end'?steps.length:/^s\d+$/.test(q)?+q.slice(1):0)}
function show(B,L){lesson=L;const u=B.ui,i=B.lessons.indexOf(L),nx=B.lessons[i+1];document.documentElement.lang=lang;document.title=L.title+' · '+B.brand;const h=(id,s)=>'#'+lang+'/'+id+(s?'/'+s:'');
 $('.text').innerHTML=L.main;$('.after').innerHTML='<div>'+L.end+L.asks+'</div><div>'+L.more+'</div>';
 $('.film .link').textContent=u.filmclose;cover.setAttribute('aria-label',L.film?$('.play').textContent:'');if(L.film)cover.style.backgroundImage='url('+AT.films+L.film+'.jpg)';
 const S=SCENES[L.id]();sc=[S.open||{draw:S.steps[0].draw,live:S.steps[0].live,enter:S.steps[0].enter,group:S.steps[0].group},...S.steps];steps=$$('[data-step]');cur=prev=-1;last=null;
 $$('.play').forEach(b=>b.onclick=()=>openFilm(0));$$('.part').forEach(b=>b.onclick=()=>openFilm(+b.dataset.from,+b.dataset.to));
 $$('.ask').forEach(a=>{const i=$('input',a),s=$('span',a);i.addEventListener('input',()=>{const v=parseFloat(i.value.replace(/\s/g,'').replace(',','.').replace('−','-'));s.className='';if(!i.value.trim()||isNaN(v)){s.textContent='';return}const ok=Math.abs(v-+a.dataset.answer)<=+a.dataset.tol;s.textContent=ok?a.dataset.yes:a.dataset.hint;s.className=ok?'ok':''})})}
cover.onclick=()=>openFilm(0);$('.film .link').onclick=stopFilm;
let grab=null;const pt=e=>{const r=cv.getBoundingClientRect();return[e.clientX-r.left,e.clientY-r.top]};
cv.addEventListener('pointerdown',e=>{const s=sc[cur];if(!s.drag)return;grab=s.drag.find(pt(e),W,H);if(grab!=null){cv.setPointerCapture(e.pointerId);e.preventDefault()}});
cv.addEventListener('touchstart',e=>{const s=sc[cur];if(s.drag&&s.drag.find(pt(e.touches[0]),W,H)!=null)e.preventDefault()},{passive:false});
cv.addEventListener('pointermove',e=>{if(grab==null)return;sc[cur].drag.move(grab,pt(e),W,H);dirty()});for(const n of['pointerup','pointercancel'])cv.addEventListener(n,()=>grab=null);
function start(){lang=Object.keys(BOOKS)[0];size();bar=M.stepBar(_,move);sideFill=M.sidePanel(_,_('This lesson','Cette leçon'));addEventListener('resize',()=>{if(!main.hidden)size()});addEventListener('hashchange',route);document.fonts&&document.fonts.ready.then(()=>need=true);route();requestAnimationFrame(tick)}
/* drawing helpers */
const TAU=2*Math.PI;
function arrow(c,x0,y0,x1,y1,col,w=4,head=15){const L=Math.hypot(x1-x0,y1-y0);if(L<2)return;const u=[(x1-x0)/L,(y1-y0)/L],h=Math.min(head,L*.7);c.strokeStyle=c.fillStyle=col;c.lineWidth=w;c.lineCap='round';c.beginPath();c.moveTo(x0,y0);c.lineTo(x1-u[0]*h*.8,y1-u[1]*h*.8);c.stroke();c.beginPath();c.moveTo(x1,y1);c.lineTo(x1-u[0]*h-u[1]*h*.42,y1-u[1]*h+u[0]*h*.42);c.lineTo(x1-u[0]*h+u[1]*h*.42,y1-u[1]*h-u[0]*h*.42);c.fill()}
function txt(c,s,x,y,o={}){c.font=`${o.w||600} ${o.s||17}px ${o.m?'ui-monospace,Consolas,monospace':'"Libre Franklin",system-ui,sans-serif'}`;c.textAlign=o.a||'left';c.textBaseline=o.b||'middle';c.fillStyle=o.c||'#fff';c.fillText(s,x,y)}
const BLUE='#6FB0FF',GOLD='#FFB347',PINK='#FF6FAE',GREEN='#5FE0B0',PALE='#C9D5F5';
