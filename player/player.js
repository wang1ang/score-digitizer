/* Score player. Each page of a piece is a small data file that calls Score.add({...}); the page shows and plays them in order; Score.opened gives the player. One page for all: computer, phone, and the Xiaohongshu mini tool, so no inline script and no network here.
   Page data: w,h size of the drawing; staff,tab y of the lines per row; sx bar x -> drawing x; open,capo tuning; bpm;
   ink (everything drawn once, in strips of the page), lines (straight lines), shapes + places (templates and [shape,x,y]), play order of the bars, optional; bars (n notes: string.fret after g grace, l slurred, n harmonic, r harmonic of a stopped string, t harmonic tapped over a held fret (string.held.tapped), x muted string, d7.0 a knock on the body; low strings of the bass voice, x, t times, len length in eighths if not 6, quiet times when all strings stop, row if not 3 bars to a row, a arpeggio, gx grace offset, y {string: y} of the note heads where there is no TAB, pizz true or times: played with the palm on the bridge, bend times: pulled up a little and back at once, start / first / end: repeat starts here, 1st ending starts here, repeat ends after this bar). */
const Score=(()=>{
const lack=(o,k,f)=>{if(!o[k])Object.defineProperty(o,k,{value:f,configurable:true,writable:true})};       // newer syntax is rewritten when the player is copied (page.py); these three functions are not
lack(Array.prototype,'at',function(i){return this[i<0?this.length+i:i]});
lack(Array.prototype,'findLastIndex',function(f){let i=this.length;while(i--&&!f(this[i],i,this));return i});
lack(Array.prototype,'flatMap',function(f){return [].concat(...this.map(f))});
/*CORE*/
const MUTE=.45;      // how much pitch is left in a frailed string
function hand(n,p){ // where the left hand lies over the muted strings: the lowest fret it stops there, or just before (two slots), or next
  const fr=i=>n[i].split(' ').filter(q=>/^l?\d/.test(q)).map(q=>+q.split('.')[1]).filter(Boolean);let got=[],k=0;
  for(let i=p;i>=0&&k<2;i--)if(fr(i).length){got.push(...fr(i));k++;if(i===p)break}
  for(let i=p+1;i<n.length&&!got.length;i++)got=fr(i);
  return got.length?Math.min(...got):0}
const beat=(A,t)=>{const part=[A?.[Math.floor(t)]||0].flat();return part[Math.floor(t%1*part.length)]};      // dB of the beat at this time of the bar
function build(M,OPEN,CAPO,ACCENT,BPM=126,ROLL,SWEEP){ // bars -> notes; b = time in eighths from the first bar; ACCENT = dB for each eighth of the bar, or a list of them for its parts, one for the whole piece; ROLL = ms from string to string in an arpeggio, if the recording was measured: then it begins just before the beat; SWEEP = [ms from string to string in a strum of two to four strings (22 ms in all at most: slower sounds like an arpeggio; over more strings the hand is heard anyway), dB each string is weaker than the one struck before it]: this is what tells up from down
  const speed=BPM/126,tell=n=>SWEEP&&n>1&&n<5,cross=n=>tell(n)?Math.min(SWEEP[0],22/(n-1))*BPM/3e4:.026*speed;                                                     // the hand crosses the strings equally fast whatever the tempo
  const ev=[];let at=0;M.forEach((m,mi)=>{const from=at;at+=m.len||6;m.n.forEach((slot,p)=>{
  const t=slot.split(' ').filter(Boolean),arp=t.length>1&&p===m.a-1;
  const grace=t.some(q=>q[0]==='g'),frail=t.includes('d7.4'),way=m.r?.[p]||(frail?'^':''),on=t.filter(q=>q[0]!=='d').map(q=>+q.match(/\d/)[0]);      // way of the stroke: ^ from the low strings up, v back; A and V the same as an arpeggio, slow enough to hear every string, begun early if there is no room; frailed: one stroke over all the muted strings
  const here=k=>m[k]?.includes(m.t?m.t[p]:p),tight=here('tight');      // tight: the strings all but together, and the hand on the wood with them, not before (a recorded string takes 30 ms to speak)
  const gap=tight?8*BPM/3e4/Math.max(1,on.length-1):cross(on.length),when=i=>m.t?m.t[i]??(m.len||6):i<m.n.length?i:m.len||6,wide=ROLL?ROLL*BPM/3e4:.24*speed,early='AV'.includes(way||0)?ROLL?wide*(on.length-1)*.3:Math.max(0,wide*(on.length-1)-.75*(when(p+1)-when(p))):0;
  const xs=t.filter(q=>q[0]==='x').map(q=>+q[1]),lead=way==='v'?Math.min(...xs):Math.max(...xs),deep=xs.reduce((a,b)=>a+b,0)/xs.length>4.4,at_hand=frail&&!deep?hand(m.n,p):0;
  const slow='AV'.includes(way||0),at0=(m.t?m.t[p]:p)+.01,loud=m.hit?.includes(+(at0-.01).toFixed(3))?Math.max(0,...(ACCENT||[]).flat())+2:beat(ACCENT,at0),db=slow&&ACCENT?Math.max(loud,ACCENT.flat().reduce((a,b)=>a+b)/ACCENT.flat().length):loud;      // a printed > (hit) is louder than any beat; an arpeggio is never weaker than the average: over the same chord still ringing it would not be heard
  t.forEach(q=>{let k='';if(/[a-z]/.test(q[0])){k=q[0];q=q.slice(1)}
    const[s,f,at_]=q.split('.').map(Number);let b=from+(m.t?m.t[p]:p);
    if(k==='l'&&grace)b+=.25;
    if(k==='d'&&f===4)return;
    if(k==='d'&&tight)b+=30*BPM/3e4;
    if(way&&way!=='-'&&k!=='d')b+=on.filter(o=>'^A'.includes(way)?o>s:o<s).length*('AV'.includes(way)?wide:gap)-early;
    if(k==='x'&&frail)b=from+(m.t?m.t[p]:p);
    if(arp)b+=(5-s)*.1;
    const goal=o=>{const q=o?.[+(at0-.01).toFixed(3)]?.split(' ').find(q=>+q.split('.')[0]===s);return q&&k!=='d'?q.split('.')[1]-f:0},to=goal(m.to),begin=goal(m.from);      // the finger stays on the string and slides: to = on to that fret until the next stroke, from = up or down to this note from there; both in frets
    ev.push({b,...(to?{to,till:from+when(p+1)-b,...(here('clear')?{clear:1}:{}),...(here('fade')?{fade:1}:{})}:{}),...(begin?{begin}:{}),...(k!=='d'&&(m.pizz===true||here('pizz'))?{pizz:1}:{}),...(here('bend')?{bend:1}:{}),...(ROLL&&early?{on:from+(m.t?m.t[p]:p)}:{}),s,f,k,m:mi,p,low:(m.low?.[p]||'').split(' ').includes(s+''),midi:k==='d'?0:OPEN[s]+(k==='n'?{5:24,7:19,19:19,12:12,4:28,9:28}[f]:k==='r'?f+12:k==='t'?f+{12:12,14:12,7:19,19:19,5:24,24:24,4:28,9:28,16:28}[at_-f]:f)+CAPO,...(k==='t'?{up:at_-f}:{}),...(k==='x'&&frail?{frail:deep?3:way==='v'?2:1,...(deep?{}:{midi:OPEN[s]+at_hand+CAPO,mute:MUTE*(way==='v'?.75:1)*10**(db/20),late:xs.filter(o=>way==='v'?o<s:o>s).length*gap})}:{}),v:(k==='l'?.55:k==='g'?.6:k==='x'?frail?s===lead?(xs.length>1?.45:.3)*(way==='v'?.75:1):0:.5:s>=5?.85:.8)*10**(db/20)*(tell(on.length)&&'^v'.includes(way||0)&&!frail?10**(SWEEP[1]*((on.length-1)/2-on.filter(o=>way==='v'?o<s:o>s).length)/20):way==='v'&&s>=5?.7:1)})})});(m.quiet||[]).forEach(t=>ev.push({b:from+t,s:0,k:'x',m:mi,p:0}))});
  return ev.sort((a,b)=>a.b-b.b)}
/*END*/
const NOTES={},sounds=o=>Object.assign(NOTES,o);         // "string midi" -> recorded note (mp3, base64), see guitar.js: the same pitch sounds different on another string
const PART={12:2,14:2,7:3,19:3,5:4,24:4,4:5,9:5,16:5};                      // harmonics: touched fret -> which partial of the string is left
function pick(e){ // the recording for a note: same string, closest pitch (bent if needed). A harmonic is made from the plain note it is played on
  const h=e.k==='n'?PART[e.f]:e.k==='r'?2:e.k==='t'?PART[e.up]:1,m=e.midi-(h>1?{2:12,3:19,4:24,5:28}[h]:0);
  const r=Object.keys(NOTES).map(k=>k.split(' ').map(Number)).filter(q=>q[0]===e.s).reduce((a,b)=>Math.abs(b[1]-m)<Math.abs(a[1]-m)?b:a);
  return{key:r.join(' '),h,rate:2**((m-r[1])/12),hz:440*2**((r[1]-69)/12)}}
const STROKES=Array.from({length:12},(_,i)=>'0 '+(i+1));      // strokes over muted strings, 1-4 up from the low strings, 5-8 back, 9-12 over the low strings, taken in turn: the same one twice running sounds like a machine
const used=pages=>[...new Set(pages.flatMap(p=>build(p.bars,p.open,p.capo)).filter(e=>e.s&&e.k!=='d').flatMap(e=>e.frail?[...STROKES,...(e.mute?[pick(e).key]:[])]:pick(e).key))];
const pages=[],NS='http://www.w3.org/2000/svg',PER_ROW=3;
const add=p=>pages.push(p);
function sequence(pages){ // the whole piece as it is played, repeats included: bar numbers in order, and every note
  const bars=pages.flatMap(p=>p.bars.map(m=>({m,p}))),order=[],notes=[];let from=0,first=-1;
  bars.forEach(({m},i)=>{if(m.start){from=i;first=-1}if(m.first)first=i;order.push(i);if(m.end)for(let k=from;k<(first<0?i+1:first);k++)order.push(k);
    if(m.ds){const find=(n,a)=>bars.findIndex((b,j)=>j>=a&&b.m[n]),s=find('segno',0),c=find('to_coda',s);for(let k=s;k<=c;k++)order.push(k)}});   // back to the sign, then on to the coda (the bar after this one)
  if(pages[0].play)order.splice(0,Infinity,...pages[0].play);      // too many jumps for signs: the order is written out
  const len=order.map(i=>bars[i].m.len||6),starts=[0];len.forEach((n,k)=>starts.push(starts[k]+n));
  order.forEach((i,k)=>{for(const e of build([bars[i].m],bars[i].p.open,bars[i].p.capo,pages[0].accent,pages[0].bpm,pages[0].roll,pages[0].sweep))notes.push({...e,b:e.b+starts[k],k_:k,...(e.on===undefined?{}:{on:e.on+starts[k]}),m:i})});
  notes.sort((a,b)=>a.b-b.b);
  const held=pages[0].held;      // dB of a stroke between the beats that rings on over the next one: it stands for that beat, so it is not weak like the others there
  if(held!==undefined){const on=e=>{const m=bars[e.m].m;return starts[e.k_]+(m.t?m.t[e.p]:e.p)},own=notes.filter(e=>e.s&&e.k!=='d'),times=[...new Set(own.map(on))].sort((a,b)=>a-b);
    for(const e of own){const t=on(e),u=t-starts[e.k_];if(u%1>.4&&(times[times.indexOf(t)+1]??1/0)-t>=.99&&!bars[e.m].m.hit?.includes(u))e.v*=10**((held-beat(pages[0].accent,u+.01))/20)}}
  for(const e of notes){const v=bars[e.m].m.loud?.[e.p];if(v&&e.s&&e.s<7&&e.k!=='x')e.v*=10**(v/20)}      // follow.py: how much stronger the original recording plays this stroke
  for(const e of notes)delete e.k_;
  for(const e of notes)if(e.f>0&&(!e.k||e.k==='l')){const q=notes.find(o=>o.b>e.b+.01&&o.b<e.b+.3&&o.midi===e.midi&&o.s!==e.s&&o.s&&!(o.m===e.m&&o.p===e.p)&&o.k!=='x'&&o.k!=='d');if(q)e.cut=(q.b-e.b)*.75}   // the same pitch at once on another string: the finger lifts first, or the two sound like one
  return{order,len,starts,notes}}
function mount(root){
root.insertAdjacentHTML('beforeend',`<main tabindex="-1"><div class="wide"><div class="pages"></div></div></main><nav><button id="play" disabled>载入中</button><button id="stop">回到开头</button><label class="loop"><input id="loop" type="checkbox">循环</label><button id="zoom">放大</button><label class="speed">速度 <input id="bpm" type="range" min="40" max="140" value="${pages[0].bpm}"><output id="bo">${pages[0].bpm}</output></label><span>点任意小节，从那里开始</span></nav>`);
const main=root.querySelector('main'),wide=main.firstElementChild,all=wide.firstElementChild;      // wide: as wide as the zoom says; all: stretched while two fingers move
const $=i=>document.getElementById(i),M=[],{order,starts,notes:EV}=sequence(pages);
pages.forEach((p,k)=>{
  const id=i=>`p${k}s${i}`;
  const box=`viewBox="0 -20 ${p.w} ${p.h+30}"`;       // the cursor moves in a drawing of its own, so the big one is painted only once
  all.insertAdjacentHTML('beforeend',`<div class="sheet"><svg class="page" ${box} role="img" aria-label="${p.title} 吉他谱"><defs>${p.shapes.map((d,i)=>`<path id="${id(i)}" d="${d}"/>`).join('')}</defs>${[].concat(p.ink).map(d=>`<path class="ink" d="${d}"/>`).join('')}<g class="ink">${p.places.map(([i,x,y])=>`<use href="#${id(i)}" x="${x}" y="${y}"/>`).join('')}</g><path class="lines" d="${p.lines}"/></svg><svg class="over" ${box}><rect class="cur" width="26" rx="5" visibility="hidden"/><g class="hits"></g><g class="ms"></g></svg></div>`);
  p.sheet=all.lastElementChild;p.cur=p.sheet.querySelector('.cur');p.hits=p.sheet.querySelector('.hits');p.ms=p.sheet.querySelector('.ms');
  p.bars.forEach((m,i)=>M.push({...m,pg:p,row:m.row??(i/PER_ROW|0),next:p.bars[i+1]&&(p.bars[i+1].row??((i+1)/PER_ROW|0))===(m.row??(i/PER_ROW|0))?p.bars[i+1]:null}))});
const END=starts.at(-1),nth=b=>starts.findLastIndex((s,k)=>k<order.length&&s<=b),at=b=>M[order[nth(b)]],bar=i=>seek(starts[order.indexOf(i)]);
let ac,out,bufs=new Map(),playing=false,pos=0,t0=0,next=0,timer,str={};
const eighth=()=>30/+$('bpm').value;
const now=()=>playing?pos+Math.max(0,ac.currentTime-t0)/eighth():pos;
async function load(){const c=new OfflineAudioContext(1,1,48000),got={},made={};let turn=0;
  await Promise.all(used(pages).map(async n=>got[n]=await c.decodeAudioData(Uint8Array.from(atob(NOTES[n]),q=>q.charCodeAt(0)).buffer)));
  for(const e of EV)if(e.k==='d')bufs.set(e,{buf:made['knock'+e.f]??=[knock,nails,tap,palm][e.f](c),rate:1});else if(e.frail){if(e.v)turn++;bufs.set(e,{buf:got[STROKES[turn%4+4*(e.frail-1)]],rate:1+.03*(turn%3-1),...(e.mute?{low:{buf:got[pick(e).key],rate:pick(e).rate}}:{})})}else if(e.s){const{key,h,rate,hz}=pick(e);bufs.set(e,{buf:h>1?made[key+' '+h]??=harmonic(c,got[key],h,hz):got[key],rate})}}
const LESS=h=>h>3?5:12;      // dB taken off the lowest partial of a harmonic; high up the string (frets 5 and 4) it is thin enough by itself
function harmonic(c,b,h,hz){ // h copies a fraction of a vibration apart: only every h-th partial of the string is left, as when it is touched at a node
  const x=b.getChannelData(0),T=c.sampleRate/hz,o=c.createBuffer(1,x.length,c.sampleRate),y=o.getChannelData(0);
  for(let i=0;i<x.length;i++)for(let k=0;k<h;k++){const u=i-k*T/h,a=Math.floor(u);if(a>=0)y[i]+=(x[a]+(x[Math.min(a+1,x.length-1)]-x[a])*(u-a))/h}
  // touched at a node and picked near the bridge: the lowest partial is held back, so that those above it are heard
  const r=c.sampleRate,u=2*Math.PI*h*hz/r,A=10**(-LESS(h)/40),al=Math.sin(u)/2/.8,C=-2*Math.cos(u),d=1+al/A;let x1=0,x2=0,y1=0,y2=0;
  for(let i=0;i<y.length;i++){const v=y[i],q=((1+al*A)*v+C*x1+(1-al*A)*x2-C*y1-(1-al/A)*y2)/d;x2=x1;x1=v;y2=y1;y1=y[i]=q}
  const ear=b=>{let z=0,q=0;for(let i=0;i<r/2;i++){z+=.1*(b[i]-z);q+=(b[i]-z)**2}return Math.sqrt(q)},far=h>3?(3/h)**2:1,g=.6*far*ear(x)/ear(y);      // to the ear a little softer than a plain note (what is under some 800 Hz counts less); the 4th and 5th partial, touched at fret 5 or 4, have far less of the string's force and die away sooner
  for(let i=0;i<y.length;i++)y[i]=g*y[i]*(h>3?Math.exp(-i/r/1.2):1)+.3*Math.sqrt(far)*x[i]*Math.exp(-i/r/.018);return o}      // the whole string for a moment, before the finger stops it
function knock(c){ // the palm or thumb on the body of the guitar: a low, short thump with a little skin on wood
  const o=c.createBuffer(1,c.sampleRate*.3|0,c.sampleRate),y=o.getChannelData(0);let z=0;
  for(let i=0;i<y.length;i++){const t=i/c.sampleRate;z+=.12*(Math.random()*2-1-z);y[i]=Math.min(1,t/.002)*(.75*Math.sin(2*Math.PI*(95*t+.6*(1-Math.exp(-t/.02))))*Math.exp(-t/.06)+.3*Math.sin(2*Math.PI*205*t)*Math.exp(-t/.035)+1.2*z*Math.exp(-t/.018))}
  return o}
function nails(c){ // the nails hitting the muted strings (d7.1): a short, light click, higher than the thump
  const o=c.createBuffer(1,c.sampleRate*.12|0,c.sampleRate),y=o.getChannelData(0);let a=0,z=0;
  for(let i=0;i<y.length;i++){const t=i/c.sampleRate,r=Math.random()*2-1;a+=.35*(r-a);z+=.06*(a-z);y[i]=Math.min(1,t/.001)*(1.1*(a-z)*Math.exp(-t/.012)+.18*Math.sin(2*Math.PI*330*t)*Math.exp(-t/.02))}
  return o}
function tap(c){ // the little finger on the top of the guitar (d7.2): small and woody
  const o=c.createBuffer(1,c.sampleRate*.2|0,c.sampleRate),y=o.getChannelData(0);let z=0;
  for(let i=0;i<y.length;i++){const t=i/c.sampleRate;z+=.2*(Math.random()*2-1-z);y[i]=Math.min(1,t/.0015)*(.3*Math.sin(2*Math.PI*205*t)*Math.exp(-t/.035)+.22*Math.sin(2*Math.PI*385*t)*Math.exp(-t/.022)+.1*Math.sin(2*Math.PI*640*t)*Math.exp(-t/.014)+.5*z*Math.exp(-t/.008))}
  return o}
function palm(c){ // the palm on the body while the nails hit the low string (d7.3)
  const o=knock(c),y=o.getChannelData(0),n=nails(c).getChannelData(0);let z=0;for(let i=0;i<n.length;i++){z+=.25*(n[i]-z);y[i]=y[i]*.35+z*.35}return o}
function room(c){ // a little room around the guitar
  const o=c.createGain(),comp=c.createDynamicsCompressor(),cv=c.createConvolver(),w=c.createGain(),lo=c.createBiquadFilter(),L=c.sampleRate*1.8|0,ir=c.createBuffer(2,L,c.sampleRate);
  for(let k=0;k<2;k++){const d=ir.getChannelData(k);for(let i=0;i<L;i++)d[i]=(Math.random()*2-1)*Math.pow(1-i/L,4)}
  o.gain.value=1.1;comp.threshold.value=-14;comp.ratio.value=3;cv.buffer=ir;w.gain.value=.2;lo.type='lowpass';lo.frequency.value=3500;
  o.connect(comp);o.connect(lo);lo.connect(cv);cv.connect(w);w.connect(comp);
  // the hardest strums would go over the top and crackle: above .7 the curve bends gently and never reaches 1; below nothing changes
  const half=c.createGain(),top=c.createWaveShaper();half.gain.value=.5;
  top.curve=Float32Array.from({length:8001},(_,i)=>{const x=(i-4000)/2000,a=Math.abs(x);return a<.7?x:Math.sign(x)*(.7+.28*Math.tanh((a-.7)/.28))});
  comp.connect(half);half.connect(top);top.connect(c.destination);return o}
function init(){if(ac)return;ac=new AudioContext();out=room(ac)}
function sound(c,o,e,t){const m=bufs.get(e).low;
  if(m){ // a frailed string still has a little of the pitch under the left hand, for a moment
    const n=c.createBufferSource(),f=c.createBiquadFilter(),g=c.createGain(),a=t+e.late*eighth();n.buffer=m.buf;n.playbackRate.value=m.rate;f.type='lowpass';f.frequency.value=2200;
    g.gain.setValueAtTime(e.mute,a);g.gain.setTargetAtTime(0,a+.02,.028);n.connect(f);f.connect(g);g.connect(o);n.start(a);n.stop(a+.25)}
  const n=c.createBufferSource(),g=c.createGain(),{buf,rate}=bufs.get(e),soft=e.k==='l';
  n.buffer=buf;n.playbackRate.value=rate;
  if(soft){g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(e.v,t+.012)}else g.gain.setValueAtTime(e.v,t);      // hammered or pulled: no pick attack
  if(e.k==='x'&&e.s&&!e.frail){const f=c.createBiquadFilter();f.type='lowpass';f.frequency.value=1400;n.connect(f);f.connect(g);g.gain.setTargetAtTime(0,t+.015,.022)}else if(e.pizz){const f=c.createBiquadFilter();f.type='lowpass';f.frequency.setValueAtTime(1800,t);f.frequency.setTargetAtTime(500,t,.05);n.connect(f);f.connect(g);g.gain.setTargetAtTime(0,t+.03,.13)}else n.connect(g);      // pizz.: the palm lies on the strings at the bridge, dull and short. A muted string: only the stroke is left
  if(e.bend){const p=n.playbackRate,up=rate*2**(1.25/12);p.setValueAtTime(rate,t+.18);p.exponentialRampToValueAtTime(up,t+.3);p.setValueAtTime(up,t+.36);p.exponentialRampToValueAtTime(rate,t+.5)}      // the string is pulled aside, half to three quarters of a tone, and let back
  if(e.begin){const d=Math.min(.02*Math.abs(e.begin),.1);slide(n.playbackRate,rate,e.begin,0,t,d);if(!soft){g.gain.setValueAtTime(.6*e.v,t);g.gain.setTargetAtTime(e.v,t+d,.01)}}
  if(e.to){const all=e.till*eighth(),d=Math.min((e.clear?.035:.02)*Math.abs(e.to),(e.clear?.7:.5)*all),u=t+all-d;slide(n.playbackRate,rate,0,e.to,u,d,e.clear?Math.floor(d/.03):99);e.fade?g.gain.setTargetAtTime(.25*e.v,u,d/1.5):g.gain.setTargetAtTime((e.clear?.8:.35)*e.v,u,.02)}      // the note stands first; the finger goes at the last moment, and a string under a moving finger is weak
  g.connect(o);n.start(t,soft?.02:0);if(e.cut)stop({n,g},t+e.cut*eighth());return{n,g}}
function slide(p,rate,a,b,t,d,most=99){ // from fret a to fret b in d seconds: the frets stop the string, so the pitch goes in steps, never in between; at most so many steps: under 30 ms each they blur
  const k=Math.max(1,Math.min(most,Math.abs(b-a)));p.setValueAtTime(rate*2**(a/12),t);
  for(let i=1;i<=k;i++)p.setValueAtTime(rate*2**((a+Math.round((b-a)*i/k))/12),t+d*(i-.5)/k)}
function stop(o,t){o.g.gain.setTargetAtTime(0,t,.03);o.n.stop(t+.25)}
function damp(s,t){if(str[s]){stop(str[s],t);delete str[s]}}
function fire(e,t){if(!e.s){for(const s in str)damp(s,t);return}damp(e.s,t);str[e.s]=sound(ac,out,e,t)}
async function render(){ // the whole piece as audio
  await ready;const e8=eighth(),c=new OfflineAudioContext(2,((END+2)*e8+5)*48000|0,48000),o=room(c),last={};
  for(const e of EV){const t=.1+e.b*e8;if(!e.s){for(const s in last)stop(last[s],t);continue}if(last[e.s])stop(last[e.s],t);last[e.s]=sound(c,o,e,t)}
  return c.startRendering()}
function tick(){const e8=eighth();while(next<EV.length){const t=t0+(EV[next].b-pos)*e8;if(t>ac.currentTime+.15)break;fire(EV[next],Math.max(t,ac.currentTime));next++}
  if(now()>=END){if($('loop').checked){pos=0;t0=ac.currentTime;next=0}else if(now()>=END+4){halt();pos=0;draw()}}}
function start(){init();ac.resume();t0=ac.currentTime+.08;next=EV.findIndex(e=>(e.on??e.b)>=pos-1e-6);if(next<0){pos=0;next=0}playing=true;sx=main.scrollLeft;sy=main.scrollTop;awake(true);$('play').textContent='暂停';timer=setInterval(tick,25);loop()}
function halt(){pos=Math.min(now(),END);playing=false;awake(false);clearInterval(timer);if(ac)for(const s in str)damp(s,ac.currentTime);$('play').textContent='播放'}
function seek(b){const p=playing;if(p)halt();pos=b;if(p)start();draw()}
const top=m=>m.pg.staff[m.row]-32,tall=m=>m.pg.tab[m.row][5]-m.pg.staff[m.row]+48;
function xy(b){b=Math.min(b,END-.001);const m=at(b),p=b-starts[nth(b)],x=m.x,T=m.t||[0,1,2,3,4,5,6,7,8,9,10,11];let i=x.length-1;while(T[i]>p+1e-6)i--;const a=x[i],z=i<x.length-1?x[i+1]:m.next?m.next.x[0]:a+40,e=i<x.length-1?T[i+1]:m.len||6;return[m,(a+(z-a)*(p-T[i])/(e-T[i])-12)*m.pg.sx]}
function draw(){const b=now(),[m,x]=xy(b),c=m.pg.cur;
  for(const p of pages){p.cur.setAttribute('visibility',p===m.pg&&(playing||pos>0)?'visible':'hidden');p.hits.textContent=''}
  c.setAttribute('x',x-13);c.setAttribute('y',top(m));c.setAttribute('height',tall(m));
  const last={};if(playing)for(const e of EV)if(e.s&&e.b<=b&&e.b>b-1)last[e.s]=e;
  for(const s in last)if(s<7){const e=last[s],n=M[e.m],q=document.createElementNS(NS,'circle');let hx=n.x[e.p];if(e.k==='g')hx-=n.gx;q.setAttribute('class','hit');q.setAttribute('cx',(hx-12)*n.pg.sx);q.setAttribute('cy',n.y?n.y[e.p][e.s]:n.pg.tab[n.row][e.s-1]+2);q.setAttribute('r',12);n.pg.hits.append(q)}}
const roomy=()=>innerWidth>700&&innerHeight>500,flat=()=>innerWidth>innerHeight&&innerHeight<=500,usual=()=>roomy()?1:flat()?1.35:2.5,base=()=>roomy()?Math.min(1100,main.clientWidth-32):main.clientWidth;
let scale=1,large=1.5,mine=false,hands=0,sx=0,sy=0;      // mine: the reader chose the size
function spot(x,y){const s=pages.map(p=>p.sheet),q=s.find(e=>e.getBoundingClientRect().bottom>=y)||s[s.length-1],r=q.getBoundingClientRect();return{q,u:(x-r.left)/r.width,v:(y-r.top)/r.height}}
function size(z,x,y,to){ // the spot at x,y stays there, or goes to where the fingers are now
  const m=main.getBoundingClientRect();if(x===undefined){x=m.left+m.width/2;y=m.top+m.height/2}
  const s=to||spot(x,y);all.style.transform='';scale=Math.max(1,Math.min(6,z));wide.style.width=scale*base()+'px';
  const r=s.q.getBoundingClientRect();main.scrollLeft+=r.left+s.u*r.width-x;main.scrollTop+=r.top+s.v*r.height-y;
  if(scale>1.1)large=scale;$('zoom').textContent=scale>1.1?'整页':'放大'}
function home(){ // enlarged: the first line of notes, not the empty top of the page
  const p=pages[0],r=p.sheet.getBoundingClientRect().height/(p.h+30);hands=0;main.scrollLeft=0;main.scrollTop=scale>1.1?((p.staff[0]+p.tab[0][5])/2+20)*r-main.clientHeight*.6:0}
const touched=()=>{hands=Date.now()+2500};          // the reader is looking elsewhere: do not pull the page away
for(const k of['touchstart','touchmove','wheel'])main.addEventListener(k,touched,{passive:true});
const still=matchMedia('(prefers-reduced-motion:reduce)').matches;
function follow(p){ // keep the cursor in view, sideways too
  if(Date.now()<hands){sx=main.scrollLeft;sy=main.scrollTop;return}
  const c=p.cur.getBoundingClientRect(),m=main.getBoundingClientRect(),clamp=(v,z)=>Math.max(0,Math.min(v,z)),k=still?1:.25;
  if(Math.abs(sx-main.scrollLeft)>2)sx=main.scrollLeft;if(Math.abs(sy-main.scrollTop)>2)sy=main.scrollTop;       // own copies: scroll positions may be rounded
  sx+=(clamp(main.scrollLeft+c.left-m.left-m.width*.35,main.scrollWidth-m.width)-sx)*k;sy+=(clamp(main.scrollTop+c.top+c.height/2-m.top-m.height*.45,main.scrollHeight-m.height)-sy)*k;main.scrollLeft=sx;main.scrollTop=sy}
function loop(){if(!playing)return;draw();follow(at(Math.min(now(),END-.001)).pg);requestAnimationFrame(loop)}
// two fingers: only stretch the picture while they move, draw it sharp when they leave
let two=null,from=1;const fingers=e=>{const[a,b]=[e.touches[0],e.touches[1]];return{x:(a.clientX+b.clientX)/2,y:(a.clientY+b.clientY)/2,d:Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)||1}};
main.addEventListener('touchstart',e=>{if(e.touches.length!==2)return;if(e.cancelable)e.preventDefault();const f=fingers(e),r=all.getBoundingClientRect();two={...f,s:spot(f.x,f.y),ox:f.x-r.left,oy:f.y-r.top,k:1,nx:f.x,ny:f.y}},{passive:false});
main.addEventListener('touchmove',e=>{if(!two||e.touches.length<2)return;if(e.cancelable)e.preventDefault();const f=fingers(e);
  two.k=Math.max(1/scale,Math.min(6/scale,f.d/two.d));two.nx=f.x;two.ny=f.y;all.style.transform=`translate(${f.x-two.x+two.ox*(1-two.k)}px,${f.y-two.y+two.oy*(1-two.k)}px) scale(${two.k})`},{passive:false});
for(const k of['touchend','touchcancel'])main.addEventListener(k,()=>{if(!two)return;const w=two;two=null;mine=true;size(scale*w.k,w.nx,w.ny,w.s);touched()});
main.addEventListener('wheel',e=>{if(!e.ctrlKey)return;e.preventDefault();mine=true;size(scale*Math.exp(-Math.max(-50,Math.min(50,e.deltaY))*.01),e.clientX,e.clientY)},{passive:false});      // trackpad pinch
document.addEventListener('gesturestart',e=>{e.preventDefault();from=scale});document.addEventListener('gesturechange',e=>{e.preventDefault();if(!two&&!('ontouchstart'in window)){mine=true;size(from*e.scale,e.clientX,e.clientY)}});      // the same in Safari
$('zoom').onclick=()=>{mine=true;size(scale>1.1?1:large)};
let kind=usual();addEventListener('resize',()=>{const k=usual(),z=k!==kind&&!mine?k:scale;kind=k;size(z)});
size(kind);home();
main.addEventListener('click',()=>{hands=0});
root.querySelector('nav').addEventListener('click',e=>{if(e.detail&&e.target.tagName==='BUTTON')main.focus({preventScroll:true})});main.focus({preventScroll:true});      // arrow keys go on scrolling the notes
$('loop').onchange=e=>e.target.parentNode.classList.toggle('yes',e.target.checked);
if(tool)document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing){halt();draw()}});
M.forEach((m,i)=>{const q=document.createElementNS(NS,'rect'),a=(m.x[0]-28)*m.pg.sx,z=m.next?(m.next.x[0]-28)*m.pg.sx:m.pg.w;for(const[k,v]of Object.entries({class:'m',x:a,width:z-a,y:top(m),height:tall(m)}))q.setAttribute(k,v);q.onclick=()=>bar(i);m.pg.ms.append(q)});
$('play').onclick=()=>{playing?halt():start();draw()};$('stop').onclick=()=>{seek(0);home()};
let old=pages[0].bpm;$('bpm').oninput=e=>{const v=e.target.value;if(playing){const c=ac.currentTime,b=pos+(c-t0)/(30/old);pos=b;t0=c}old=+v;$('bo').textContent=v};
addEventListener('keydown',e=>{if(e.code==='Space'&&e.target.tagName!=='BUTTON'&&e.target.tagName!=='INPUT'){e.preventDefault();$('play').click()}});
const ready=load().then(()=>{$('play').disabled=false;$('play').textContent='播放'});
return{seek,bar,render,ready,order,end:END,notes:EV,get audio(){return ac},get output(){return out}}}
// inside the Xiaohongshu app: room for its buttons, screen kept on while playing. Elsewhere nothing of this happens
const tool=typeof window!=='undefined'&&window.xhs&&window.xhs.miniTool;
const call=async(name,arg)=>{try{if(tool&&typeof tool[name]==='function')return await tool[name](arg)}catch(e){console.log(name,e&&(e.errMsg||e.message))}},awake=on=>call('setKeepScreenOn',{keepScreenOn:on});
async function room_for_buttons(){
  const w=await call('getWindowInfo');if(!w)return;
  const seen=r=>r&&r.width>0&&r.height>0,b=w.menuButtons||{},safe=w.safeArea?w.safeArea.top:0;
  const low=(seen(b.capsule)?[b.capsule]:[b.back,b.me,b.share].filter(seen)).reduce((y,r)=>Math.max(y,r.bottom),safe+36),s=document.documentElement.style;
  s.setProperty('--safe-top',safe+'px');s.setProperty('--content-top',low+8+'px')}
const opened=typeof document==='undefined'?null:new Promise((done,fail)=>{
  if(!tool)document.documentElement.classList.add('plain');
  room_for_buttons();let later;addEventListener('resize',()=>{clearTimeout(later);later=setTimeout(room_for_buttons,200)});
  try{if(navigator.audioSession)navigator.audioSession.type='playback'}catch(e){}       // sound with the ring switch off
  document.addEventListener('DOMContentLoaded',()=>requestAnimationFrame(()=>setTimeout(()=>{const wait=document.getElementById('wait');       // the words are on the screen before the long work starts
    try{const player=window.player=mount(document.getElementById('app'));wait.remove();player.ready.catch(e=>{console.log(e);document.getElementById('play').textContent='声音打不开'});done(player)}
    catch(e){console.log(e);wait.textContent='谱子没能打开，请退出后重试';fail(e)}},30)))});
return{add,sounds,used,opened,build,sequence,pages}})();
