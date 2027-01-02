{
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)];
const store={get(k){try{return localStorage.getItem(k)}catch(e){return null}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
const DATA=JSON.parse($('#chart-data').textContent);

/* ---- is this page old? (it is rebuilt once a day) */
{const s=$('#stamp'),t=Date.parse(s.dataset.t),h=(Date.now()-t)/36e5;
 if(h>30){s.classList.add('old');s.textContent='This page is '+Math.round(h/24*10)/10+' days old. Ask for a fresh check before you act.'}}

/* ---- price chart: one line for the price, one for the 50-day average */
const NS='http://www.w3.org/2000/svg';
const el=(n,a,p)=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);p&&p.append(e);return e};
const money=(v,c)=>{const n=v>=1000?Math.round(v).toLocaleString('en-US'):v>=1?v.toFixed(2):v.toFixed(4);return c==='USD'?'$'+n:n+' '+c};
const MON=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const nice=d=>+d.slice(8)+' '+MON[+d.slice(5,7)-1];
function draw(box){
  const a=DATA.a[box.dataset.chart],W=box.clientWidth;
  if(!W)return;
  if(!a){box.textContent='Not enough price history for a chart yet.';return}
  const all=a[2],avg=[];let sum=0;
  all.forEach((v,i)=>{sum+=v;if(i>=50)sum-=all[i-50];avg.push(i>=49?sum/50:null)});
  if(a[3])avg[avg.length-1]=a[3]; /* the engine's own average, as in the text */
  const from=Math.max(49,all.length-130),c=all.slice(from),m=avg.slice(from),d=DATA.dates[a[0]].slice(from),n=c.length;
  const H=+box.dataset.h,L=4,R=62,T=26,B=24,lo=Math.min(...c,...m),hi=Math.max(...c,...m),pad=(hi-lo)*.06||1;
  const x=i=>L+(W-L-R)*i/(n-1),y=v=>T+(H-T-B)*(1-(v-lo+pad)/(hi-lo+2*pad));
  const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,height:H,role:'img'});
  svg.setAttribute('aria-label',`Price over the last ${n} sessions. Now ${money(c[n-1],a[1])}; 50-day average ${money(m[n-1],a[1])}.`);
  const text=(s,at)=>{const t=el('text',{'font-size':13,fill:'var(--ink-2)',...at},svg);t.textContent=s;return t};
  const raw=(hi-lo)/3,mag=10**Math.floor(Math.log10(raw)),step=[1,2,2.5,5,10].find(k=>k*mag>=raw)*mag;
  if(hi-lo>hi*1e-6)for(let v=Math.ceil(lo/step)*step;v<=hi;v+=step){el('line',{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:'var(--line)'},svg);
    text(money(v,a[1]==='USD'?'USD':'').trim(),{x:W-R+8,y:y(v)+4})}
  const seen=new Set();let lastX=-99;
  d.forEach((s,i)=>{const k=s.slice(0,7);if(seen.has(k))return;seen.add(k);if(i&&x(i)-lastX>52&&x(i)<W-R-16){lastX=x(i);text(MON[+s.slice(5,7)-1],{x:x(i),y:H-4})}});
  const path=q=>q.map((v,i)=>(i?'L':'M')+x(i).toFixed(1)+' '+y(v).toFixed(1)).join('');
  el('path',{d:path(m),fill:'none',stroke:'var(--ink-2)','stroke-width':2,'stroke-linejoin':'round'},svg);
  el('path',{d:path(c),fill:'none',stroke:'var(--accent)','stroke-width':2.5,'stroke-linejoin':'round'},svg);
  el('circle',{cx:x(n-1),cy:y(c[n-1]),r:5,fill:'var(--accent)',stroke:'var(--card)','stroke-width':2},svg);
  /* legend, in text ink, with a swatch of each line */
  [['Price','var(--accent)',0],['50-day average','var(--ink-2)',66]].forEach(([s,col,dx])=>{el('line',{x1:L+dx,x2:L+dx+14,y1:9,y2:9,stroke:col,'stroke-width':3},svg);text(s,{x:L+dx+19,y:13})});
  const cur=el('line',{y1:T,y2:H-B,stroke:'var(--ink-2)',visibility:'hidden'},svg),dot=el('circle',{r:4.5,fill:'var(--accent)',stroke:'var(--card)','stroke-width':2,visibility:'hidden'},svg);
  const tip=document.createElement('div');tip.className='tip';tip.hidden=true;
  const move=e=>{const r=svg.getBoundingClientRect(),i=Math.max(0,Math.min(n-1,Math.round((e.clientX-r.left-L)/(W-L-R)*(n-1))));
    for(const [k,v] of [['x1',x(i)],['x2',x(i)],['visibility','visible']])cur.setAttribute(k,v);
    for(const [k,v] of [['cx',x(i)],['cy',y(c[i])],['visibility','visible']])dot.setAttribute(k,v);
    tip.hidden=false;tip.textContent=`${nice(d[i])}: ${money(c[i],a[1])}, average ${money(m[i],a[1])}`;
    tip.style.left=Math.max(0,Math.min(W-tip.offsetWidth,x(i)-tip.offsetWidth/2))+'px'};
  const out=()=>{tip.hidden=true;cur.setAttribute('visibility','hidden');dot.setAttribute('visibility','hidden')};
  svg.addEventListener('pointermove',move);svg.addEventListener('pointerdown',move);svg.addEventListener('pointerleave',out);
  box.replaceChildren(svg,tip);
}
const big=$('#bigchart');
const sizes=new ResizeObserver(es=>es.forEach(e=>{const b=e.target,w=b.clientWidth;if(w&&b._w!==w){b._w=w;draw(b)}}));

/* ---- tabs */
const pick=(b,f)=>{$$('[role=tab]',b.parentNode).forEach(t=>{const on=t===b;t.setAttribute('aria-selected',on);t.tabIndex=on?0:-1});f(b)};
$$('[role=tablist]').forEach(list=>{
  const tabs=$$('[role=tab]',list),act=b=>{if(b.dataset.chart&&big){big.dataset.chart=b.dataset.chart;draw(big)}
    else tabs.forEach(t=>{$('#'+t.getAttribute('aria-controls')).hidden=t!==b})};
  tabs.forEach((b,i)=>{b.addEventListener('click',()=>pick(b,act));
    b.addEventListener('keydown',e=>{const s={ArrowRight:1,ArrowLeft:-1}[e.key];if(s){const t=tabs[(i+s+tabs.length)%tabs.length];t.focus();pick(t,act)}})})});
if(big){big.dataset.chart=$('[data-chart][aria-selected=true]').dataset.chart;sizes.observe(big)}
$$('.asset .chart').forEach(b=>sizes.observe(b));
$$('.all').forEach(b=>b.addEventListener('click',()=>{$$('.asset[hidden]',b.parentNode).forEach(a=>a.hidden=false);b.hidden=true}));

/* ---- a link to something inside a folded part opens that part */
const open=()=>{let n=location.hash.length>1&&document.getElementById(location.hash.slice(1));const t=n;
  while(n){if(n.tagName==='DETAILS')n.open=true;n=n.parentElement}if(t)t.scrollIntoView()};
addEventListener('hashchange',open);if(location.hash)open();

/* ---- ticks: a reminder on this device only */
const todo=$('#todo'),key=todo&&todo.dataset.key;
if(key){const k='advisor.steps.'+key,saved=(store.get(k)||'').split(','),boxes=$$('.steps input',todo);
  boxes.forEach((b,i)=>{b.checked=saved.includes(String(i));b.addEventListener('change',()=>store.set(k,boxes.map((x,j)=>x.checked?j:'').filter(x=>x!=='').join(',')))})}

/* ---- answers: saved with the page, read by the daily check */
const asks=$$('.ask'),h1=$('#h1'),h1Was=h1.textContent,line=$('#sub');
const shown=new Date().toLocaleDateString('en-GB',{day:'numeric',month:'long'});
const btns=ask=>$$('.btns button',ask),say=(ask,t)=>{$('.say',ask).textContent=t};
function show(ask,ans){
  ask._ans=ans;
  btns(ask).forEach(b=>{const on=!!ans&&b.dataset.a===ans.answer;b.disabled=false;b.classList.toggle('on',on);b.setAttribute('aria-pressed',on)});
  say(ask,ans?`Saved${typeof ans.day==='string'?' on '+ans.day:''}. I'll read it at the next daily check. Tap the other button to change it.`:'Tap a button to tell me.');
  /* only when the headline IS the to-do list: a warning is never replaced */
  if(!ask.closest('#todo')||!h1.hasAttribute('data-todo'))return;
  const r=$('#result'),done=ans&&ans.answer==='done';
  h1.textContent=ans?(done?'Done. Nothing else on this list.':'Skipped. Nothing else on this list.'):h1Was;
  line.hidden=!!ans;$('.list',todo).hidden=!!ans;r.hidden=!ans;
  r.textContent=!ans?'':done?'Well done. Don\'t buy again this month.':'That\'s fine. Don\'t add it to next month.';
}
(async()=>{
  const db=window.claude&&claude.use?await claude.use('db').catch(()=>null):null;
  if(!db||!asks.length)return;
  const known=(ask,d)=>d&&typeof d==='object'&&btns(ask).some(b=>b.dataset.a===d.answer);
  db.collection('answers').onSnapshot(snap=>{
    const got={};snap.docs.forEach(d=>{if(!d.metadata?.hasPendingWrites)got[d.id]=d.data()});
    asks.forEach(a=>{$('.btns',a).hidden=false;if(a._busy)return;const g=got[a.dataset.q];
      if(known(a,g))show(a,g);else if(a._ans===undefined)show(a,null)})
  },()=>asks.forEach(a=>{$('.btns',a).hidden=true;say(a,'I can\'t save answers here. Reply in the chat instead.')}));
  asks.forEach(ask=>btns(ask).forEach(b=>b.addEventListener('click',async()=>{
    const old=ask._ans||null,ans={answer:b.dataset.a,about:ask.dataset.about||'',at:new Date().toISOString(),day:shown};
    ask._busy=true;btns(ask).forEach(x=>x.disabled=true);say(ask,'Saving...');
    const slow=new Promise((_,no)=>setTimeout(()=>no('slow'),12000));
    try{await Promise.race([db.doc('answers/'+ask.dataset.q).set(ans),slow]);show(ask,ans)}
    catch(e){show(ask,old);say(ask,e==='slow'?'Not saved yet. Try again, or reply in the chat.':'That didn\'t save. Try again, or reply in the chat.')}
    ask._busy=false;
  })));
})();
}
