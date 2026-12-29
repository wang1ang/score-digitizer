/* Score player. Each page of a piece is a small data file that calls Score.add({...}); Score.mount(element) shows and plays them in order.
   Page data: w,h size of the drawing; staff,tab y of the lines per row; sx bar x -> drawing x; open,capo tuning; bpm;
   ink (everything drawn once), lines (straight lines), shapes + places (templates and [shape,x,y]), play order of the bars, optional; bars (n notes: string.fret after g grace, l slurred, n harmonic, r harmonic of a stopped string, t harmonic tapped over a held fret (string.held.tapped), x muted string, d7.0 a knock on the body; low strings of the bass voice, x, t times, len length in eighths if not 6, quiet times when all strings stop, row if not 3 bars to a row, a arpeggio, gx grace offset, start / first / end: repeat starts here, 1st ending starts here, repeat ends after this bar). */
const Score=(()=>{
const CSS=`
:root{--paper:#fbf7ee;--ink:#1d1a17;--hi:#c4512d}
*{box-sizing:border-box}body{margin:0;padding-bottom:80px;background:#d9d3c7;color:var(--ink);font:15px/1.4 -apple-system,"PingFang SC",sans-serif}
.page{display:block;width:min(1100px,calc(100% - 32px));margin:16px auto;background:var(--paper);box-shadow:0 2px 14px #0003}
.ink{fill:var(--ink);fill-rule:evenodd}
.cur{fill:var(--hi);opacity:.16}.hit{fill:none;stroke:var(--hi);stroke-width:2.5}
.m{fill:transparent;cursor:pointer}.m:hover{fill:#c4512d0d}
nav{position:fixed;bottom:0;left:0;right:0;display:flex;flex-wrap:wrap;gap:10px 22px;justify-content:center;align-items:center;padding:12px 16px;background:#fffdf8;border-top:1px solid #cfc7b8}
button{font:inherit;padding:8px 20px;border:1px solid var(--ink);border-radius:6px;background:none;color:inherit;cursor:pointer}
button:disabled{opacity:.5}
#play{background:var(--ink);color:#fff;min-width:88px}label{display:flex;gap:8px;align-items:center}output{min-width:2.2em;font-variant-numeric:tabular-nums}
input{accent-color:var(--hi)}:focus-visible{outline:3px solid var(--hi);outline-offset:2px}
@media print{nav,.cur,.hits{display:none}body,.page{background:#fff;margin:0;width:100%;box-shadow:none}}
`;
/*CORE*/
function build(M,OPEN,CAPO){ // bars -> notes; b = time in eighths from the first bar
  const ev=[];let at=0;M.forEach((m,mi)=>{const from=at;at+=m.len||6;m.n.forEach((slot,p)=>{
  const t=slot.split(' ').filter(Boolean),arp=t.length>1&&p===m.a-1;
  const grace=t.some(q=>q[0]==='g');
  t.forEach(q=>{let k='';if(/[a-z]/.test(q[0])){k=q[0];q=q.slice(1)}
    const[s,f,at_]=q.split('.').map(Number);let b=from+(m.t?m.t[p]:p);
    if(k==='l'&&grace)b+=.25;
    if(arp)b+=(5-s)*.1;
    ev.push({b,s,f,k,m:mi,p,low:(m.low?.[p]||'').split(' ').includes(s+''),midi:k==='d'?0:OPEN[s]+(k==='n'?{5:24,7:19,19:19,12:12,4:28,9:28}[f]:k==='r'?f+12:k==='t'?f+{12:12,14:12,7:19,19:19,5:24,24:24,4:28,9:28,16:28}[at_-f]:f)+CAPO,...(k==='t'?{up:at_-f}:{}),v:k==='l'?.55:k==='g'?.6:k==='x'?.5:s>=5?.85:.8})})});(m.quiet||[]).forEach(t=>ev.push({b:from+t,s:0,k:'x',m:mi,p:0}))});
  return ev.sort((a,b)=>a.b-b.b)}
/*END*/
const NOTES={},sounds=o=>Object.assign(NOTES,o);         // "string midi" -> recorded note (mp3, base64), see guitar.js: the same pitch sounds different on another string
const PART={12:2,14:2,7:3,19:3,5:4,24:4,4:5,9:5,16:5};                      // harmonics: touched fret -> which partial of the string is left
function pick(e){ // the recording for a note: same string, closest pitch (bent if needed). A harmonic is made from the plain note it is played on
  const h=e.k==='n'?PART[e.f]:e.k==='r'?2:e.k==='t'?PART[e.up]:1,m=e.midi-(h>1?{2:12,3:19,4:24,5:28}[h]:0);
  const r=Object.keys(NOTES).map(k=>k.split(' ').map(Number)).filter(q=>q[0]===e.s).reduce((a,b)=>Math.abs(b[1]-m)<Math.abs(a[1]-m)?b:a);
  return{key:r.join(' '),h,rate:2**((m-r[1])/12),hz:440*2**((r[1]-69)/12)}}
const used=pages=>[...new Set(pages.flatMap(p=>build(p.bars,p.open,p.capo)).filter(e=>e.s&&e.k!=='d').map(e=>pick(e).key))];
const pages=[],NS='http://www.w3.org/2000/svg',PER_ROW=3;
const add=p=>pages.push(p);
function sequence(pages){ // the whole piece as it is played, repeats included: bar numbers in order, and every note
  const bars=pages.flatMap(p=>p.bars.map(m=>({m,p}))),order=[],notes=[];let from=0,first=-1;
  bars.forEach(({m},i)=>{if(m.start){from=i;first=-1}if(m.first)first=i;order.push(i);if(m.end)for(let k=from;k<(first<0?i+1:first);k++)order.push(k);
    if(m.ds){const find=(n,a)=>bars.findIndex((b,j)=>j>=a&&b.m[n]),s=find('segno',0),c=find('to_coda',s);for(let k=s;k<=c;k++)order.push(k)}});   // back to the sign, then on to the coda (the bar after this one)
  if(pages[0].play)order.splice(0,Infinity,...pages[0].play);      // too many jumps for signs: the order is written out
  const len=order.map(i=>bars[i].m.len||6),starts=[0];len.forEach((n,k)=>starts.push(starts[k]+n));
  order.forEach((i,k)=>{for(const e of build([bars[i].m],bars[i].p.open,bars[i].p.capo))notes.push({...e,b:e.b+starts[k],m:i})});
  return{order,len,starts,notes:notes.sort((a,b)=>a.b-b.b)}}
function mount(root){
document.head.append(Object.assign(document.createElement('style'),{textContent:CSS}));
root.insertAdjacentHTML('beforeend',`<main></main><nav><button id="play" disabled>载入中</button><button id="stop">回到开头</button><label>速度 <input id="bpm" type="range" min="40" max="140" value="${pages[0].bpm}"><output id="bo">${pages[0].bpm}</output></label><label><input id="loop" type="checkbox">循环</label><span>点任意小节，从那里开始</span></nav>`);
const $=i=>document.getElementById(i),M=[],{order,starts,notes:EV}=sequence(pages);
pages.forEach((p,k)=>{
  const id=i=>`p${k}s${i}`;
  root.querySelector('main').insertAdjacentHTML('beforeend',`<svg class="page" viewBox="0 -20 ${p.w} ${p.h+30}" role="img" aria-label="${p.title} 吉他谱"><defs>${p.shapes.map((d,i)=>`<path id="${id(i)}" d="${d}"/>`).join('')}</defs><rect class="cur" width="26" rx="5" visibility="hidden"/><path class="ink" d="${p.ink}"/><g class="ink">${p.places.map(([i,x,y])=>`<use href="#${id(i)}" x="${x}" y="${y}"/>`).join('')}</g><path class="ink" style="fill-rule:nonzero" d="${p.lines}"/><g class="hits"></g><g class="ms"></g></svg>`);
  const svg=root.querySelector('main').lastElementChild;
  p.cur=svg.querySelector('.cur');p.hits=svg.querySelector('.hits');p.ms=svg.querySelector('.ms');
  p.bars.forEach((m,i)=>M.push({...m,pg:p,row:m.row??(i/PER_ROW|0),next:p.bars[i+1]&&(p.bars[i+1].row??((i+1)/PER_ROW|0))===(m.row??(i/PER_ROW|0))?p.bars[i+1]:null}))});
const END=starts.at(-1),nth=b=>starts.findLastIndex((s,k)=>k<order.length&&s<=b),at=b=>M[order[nth(b)]],bar=i=>seek(starts[order.indexOf(i)]);
let ac,out,bufs=new Map(),playing=false,pos=0,t0=0,next=0,timer,str={};
const eighth=()=>30/+$('bpm').value;
const now=()=>playing?pos+Math.max(0,ac.currentTime-t0)/eighth():pos;
async function load(){const c=new OfflineAudioContext(1,1,48000),got={},made={};
  await Promise.all(used(pages).map(async n=>got[n]=await c.decodeAudioData(Uint8Array.from(atob(NOTES[n]),q=>q.charCodeAt(0)).buffer)));
  for(const e of EV)if(e.k==='d')bufs.set(e,{buf:made.knock??=knock(c),rate:1});else if(e.s){const{key,h,rate,hz}=pick(e);bufs.set(e,{buf:h>1?made[key+' '+h]??=harmonic(c,got[key],h,hz):got[key],rate})}}
function harmonic(c,b,h,hz){ // h copies a fraction of a vibration apart: only every h-th partial of the string is left, as when it is touched at a node
  const x=b.getChannelData(0),T=c.sampleRate/hz,o=c.createBuffer(1,x.length,c.sampleRate),y=o.getChannelData(0);let p=0,q=0;const n=Math.min(x.length,c.sampleRate/2|0);
  for(let i=0;i<x.length;i++)for(let k=0;k<h;k++){const u=i-k*T/h,a=Math.floor(u);if(a>=0)y[i]+=(x[a]+(x[Math.min(a+1,x.length-1)]-x[a])*(u-a))/h}
  for(let i=0;i<n;i++){p+=x[i]**2;q+=y[i]**2}const g=.8*Math.sqrt(p/q);for(let i=0;i<y.length;i++)y[i]*=g;return o}
function knock(c){ // the palm or thumb on the body of the guitar: a low, short thump with a little skin on wood
  const o=c.createBuffer(1,c.sampleRate*.3|0,c.sampleRate),y=o.getChannelData(0);let z=0;
  for(let i=0;i<y.length;i++){const t=i/c.sampleRate;z+=.12*(Math.random()*2-1-z);y[i]=Math.min(1,t/.002)*(.75*Math.sin(2*Math.PI*(95*t+.6*(1-Math.exp(-t/.02))))*Math.exp(-t/.06)+.3*Math.sin(2*Math.PI*205*t)*Math.exp(-t/.035)+1.2*z*Math.exp(-t/.018))}
  return o}
function room(c){ // a little room around the guitar
  const o=c.createGain(),comp=c.createDynamicsCompressor(),cv=c.createConvolver(),w=c.createGain(),lo=c.createBiquadFilter(),L=c.sampleRate*1.8|0,ir=c.createBuffer(2,L,c.sampleRate);
  for(let k=0;k<2;k++){const d=ir.getChannelData(k);for(let i=0;i<L;i++)d[i]=(Math.random()*2-1)*Math.pow(1-i/L,4)}
  o.gain.value=1.1;comp.threshold.value=-14;comp.ratio.value=3;cv.buffer=ir;w.gain.value=.2;lo.type='lowpass';lo.frequency.value=3500;
  o.connect(comp);o.connect(lo);lo.connect(cv);cv.connect(w);w.connect(comp);comp.connect(c.destination);return o}
function init(){if(ac)return;ac=new AudioContext();out=room(ac)}
function sound(c,o,e,t){const n=c.createBufferSource(),g=c.createGain(),{buf,rate}=bufs.get(e),soft=e.k==='l';
  n.buffer=buf;n.playbackRate.value=rate;
  if(soft){g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(e.v,t+.012)}else g.gain.setValueAtTime(e.v,t);      // hammered or pulled: no pick attack
  if(e.k==='x'&&e.s){const f=c.createBiquadFilter();f.type='lowpass';f.frequency.value=1400;n.connect(f);f.connect(g);g.gain.setTargetAtTime(0,t+.015,.022)}else n.connect(g);      // a muted string: only the stroke is left
  g.connect(o);n.start(t,soft?.02:0);return{n,g}}
function stop(o,t){o.g.gain.setTargetAtTime(0,t,.03);o.n.stop(t+.25)}
function damp(s,t){if(str[s]){stop(str[s],t);delete str[s]}}
function fire(e,t){if(!e.s){for(const s in str)damp(s,t);return}damp(e.s,t);str[e.s]=sound(ac,out,e,t)}
async function render(){ // the whole piece as audio
  await ready;const e8=eighth(),c=new OfflineAudioContext(2,((END+2)*e8+5)*48000|0,48000),o=room(c),last={};
  for(const e of EV){const t=.1+e.b*e8;if(!e.s){for(const s in last)stop(last[s],t);continue}if(last[e.s])stop(last[e.s],t);last[e.s]=sound(c,o,e,t)}
  return c.startRendering()}
function tick(){const e8=eighth();while(next<EV.length){const t=t0+(EV[next].b-pos)*e8;if(t>ac.currentTime+.15)break;fire(EV[next],Math.max(t,ac.currentTime));next++}
  if(now()>=END){if($('loop').checked){pos=0;t0=ac.currentTime;next=0}else if(now()>=END+4){halt();pos=0;draw()}}}
function start(){init();ac.resume();t0=ac.currentTime+.08;next=EV.findIndex(e=>e.b>=pos-1e-6);if(next<0){pos=0;next=0}playing=true;$('play').textContent='暂停';timer=setInterval(tick,25);loop()}
function halt(){pos=Math.min(now(),END);playing=false;clearInterval(timer);if(ac)for(const s in str)damp(s,ac.currentTime);$('play').textContent='播放'}
function seek(b){const p=playing;if(p)halt();pos=b;if(p)start();draw()}
const top=m=>m.pg.staff[m.row]-32,tall=m=>m.pg.tab[m.row][5]-m.pg.staff[m.row]+48;
function xy(b){b=Math.min(b,END-.001);const m=at(b),p=b-starts[nth(b)],x=m.x,T=m.t||[0,1,2,3,4,5,6,7,8,9,10,11];let i=x.length-1;while(T[i]>p+1e-6)i--;const a=x[i],z=i<x.length-1?x[i+1]:m.next?m.next.x[0]:a+40,e=i<x.length-1?T[i+1]:m.len||6;return[m,(a+(z-a)*(p-T[i])/(e-T[i])-12)*m.pg.sx]}
function draw(){const b=now(),[m,x]=xy(b),c=m.pg.cur;
  for(const p of pages){p.cur.setAttribute('visibility',p===m.pg&&(playing||pos>0)?'visible':'hidden');p.hits.textContent=''}
  c.setAttribute('x',x-13);c.setAttribute('y',top(m));c.setAttribute('height',tall(m));
  const last={};if(playing)for(const e of EV)if(e.s&&e.b<=b&&e.b>b-1)last[e.s]=e;
  for(const s in last)if(s<7){const e=last[s],n=M[e.m],q=document.createElementNS(NS,'circle');let hx=n.x[e.p];if(e.k==='g')hx-=n.gx;q.setAttribute('class','hit');q.setAttribute('cx',(hx-12)*n.pg.sx);q.setAttribute('cy',n.pg.tab[n.row][e.s-1]+2);q.setAttribute('r',12);n.pg.hits.append(q)}}
let lastRow='';function loop(){if(!playing)return;draw();const m=at(Math.min(now(),END-1)),r=pages.indexOf(m.pg)+'.'+m.row;if(r!==lastRow){lastRow=r;m.pg.cur.scrollIntoView({block:'center',behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'auto':'smooth'})}requestAnimationFrame(loop)}
M.forEach((m,i)=>{const q=document.createElementNS(NS,'rect'),a=(m.x[0]-28)*m.pg.sx,z=m.next?(m.next.x[0]-28)*m.pg.sx:m.pg.w;for(const[k,v]of Object.entries({class:'m',x:a,width:z-a,y:top(m),height:tall(m)}))q.setAttribute(k,v);q.onclick=()=>bar(i);m.pg.ms.append(q)});
$('play').onclick=()=>{playing?halt():start();draw()};$('stop').onclick=()=>{lastRow='';seek(0);scrollTo({top:0})};
let old=pages[0].bpm;$('bpm').oninput=e=>{const v=e.target.value;if(playing){const c=ac.currentTime,b=pos+(c-t0)/(30/old);pos=b;t0=c}old=+v;$('bo').textContent=v};
addEventListener('keydown',e=>{if(e.code==='Space'&&e.target.tagName!=='BUTTON'&&e.target.tagName!=='INPUT'){e.preventDefault();$('play').click()}});
const ready=load().then(()=>{$('play').disabled=false;$('play').textContent='播放'});
return{seek,bar,render,ready,order,end:END,notes:EV,get audio(){return ac},get output(){return out}}}
return{add,sounds,used,mount,build,sequence,pages}})();
