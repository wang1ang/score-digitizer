"""Measure how the original recording is played, next to our own audio of the same piece: which beats are strong, how fast strums and arpeggios cross the strings, how up and down differ.
python scripts/listen.py <any page> <preview audio> [another preview ...]    (after export.py). Prints what to put on the first page (accent, roll, sweep); run it again after a new export until "original - ours" is small."""
import json,subprocess,sys
import numpy as np
from page import DIST,PIECE,ROOT,piece_pages
R=22050; FIRST=json.loads((ROOT/'scores'/piece_pages()[0]/'page.json').read_text()); e8=30/FIRST['bpm']; OWN=.133        # our audio starts this much after the first beat (.1 of silence and the encoder)
load=lambda p:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',str(p),'-ac','1','-ar',str(R),'-f','f32le','-'],capture_output=True,check=True).stdout,np.float32)
js=(ROOT/'player'/'player.js').read_text()+''.join((DIST/f'{n}.js').read_text() for n in piece_pages())+'console.log(JSON.stringify(Score.sequence(Score.pages)))'
q=json.loads(subprocess.run(['node','-'],input=js,stdout=subprocess.PIPE,check=True,text=True).stdout); starts=np.cumsum([0]+q['len'])
G={}
for n in q['notes']:
    if n['s'] and n['k']!='d': G.setdefault(round(round(n.get('on',n['b'])*2)/2,1),[]).append(n)
ours=load(DIST/f'{PIECE}.m4a')
# where the preview lies: newly struck pitches of both, slid over each other
H=220; NF=4096; fq=np.fft.rfftfreq(NF,1/R); mi=69+12*np.log2(np.maximum(fq,1)/440); W=np.array([np.exp(-.5*((mi-p)/.35)**2)*(fq>70) for p in range(45,92)]).T
def struck(x):
    P=np.log(np.array([np.abs(np.fft.rfft(x[i:i+NF]*np.hanning(NF)))@W for i in range(0,len(x)-NF,H)])+1e-2); return np.maximum(P[12:]-P[:-12],0)
unit=lambda D:(D-D.mean(0))/(np.linalg.norm(D-D.mean(0))+1e-9)
SO=struck(ours); clips=[]
for f in sys.argv[2:]:
    x=load(f); A=unit(struck(x)); L=len(A); m=np.array([(A*unit(SO[k:k+L])).sum() for k in range(len(SO)-L)]); k=int(m.argmax()); far=np.r_[m[:max(k-60,0)],m[k+60:]]
    s0=k*H/R-OWN; print(f'{f}: starts at {s0:.2f} s of the score, match {m[k]:.2f} (elsewhere at best {far.max() if len(far) else 0:.2f}; under .25: wrong speed or a part we do not have)')
    if m[k]>.25: clips.append((x,s0))
if not clips: raise SystemExit('no preview could be laid on our audio')
def at(way):       # strokes heard in a preview: position, notes from the first struck string on, preview, time there
    for x,s0 in clips:
        for on,v in sorted(G.items()):
            t=on*e8-s0
            if .3<t<len(x)/R-.6: yield on,sorted(v,key=lambda n:n['b']),x,t
def level(x,t): a=int((t-.012)*R); c=np.convolve(x[a:a+int(.13*R)]**2,np.ones(330)/330,'valid'); return 10*np.log10(c.max()+1e-10)
# beats, in bars that are strummed nearly all the way: elsewhere the level tells of the number of strings
bars={}
for on,v,x,t in at(0):
    k=int(np.searchsorted(starts,on+1e-6)-1); hit=len(v)>1
    if hit: bars.setdefault((k,id(x)),{})[round((on-starts[k])*2)]=(level(x,t),level(ours,on*e8+OWN))
most=max(map(len,bars.values())); full=[b for b in bars.values() if len(b)>=max(4,most-1)]; size=max(max(b) for b in full)+1; got=np.full((len(full),size,2),np.nan)
for i,b in enumerate(full):
    for k,v in b.items(): got[i,k]=v
    got[i]-=np.nanmean(got[i],0)
import warnings; warnings.simplefilter('ignore')
o,u=np.nanmedian(got,0).T; now=[]
for k in range(size): p=[(FIRST.get('accent') or [0]*20)[k//2] if k//2<len(FIRST.get('accent') or [0]*20) else 0]; p=np.ravel(p[0]); now.append(float(p[int(k%2*len(p)/2)]))
new=[round(float(n+(a-b if np.isfinite(a-b) else 0))*2)/2 for n,a,b in zip(now,o,u)]
show=lambda v:' '.join('  .  ' if not np.isfinite(z) else f'{z:5.1f}' for z in v)
print(f'\nbeats, dB, one number a sixteenth, {len(full)} strummed bars\n  original       ',show(o),'\n  ours           ',show(u),'\n  original - ours',show(o-u),'\n  "accent":',[new[i:i+2] for i in range(0,size,2)])
# strings one by one: when each pitch starts, against the same measurement of our own audio, whose times are known
def onset(x,t,p):
    n=1024; a=int((t-.16)*R); s=x[a:a+int(.42*R)+n]; k=np.arange(n)/R; E=sum(np.array([abs(np.dot(s[i:i+n],np.hanning(n)*np.exp(-2j*np.pi*440*2**((p-69)/12)*h*k))) for i in range(0,int(.4*R),22)]) for h in(1,2,3))
    d=E[20:]-E[:-20]; T=-160+(np.arange(len(d))+10)*22e3/R+n/2e-3/R; i=int(np.argmax(np.where((T>-90)&(T<170),d,-1))); return T[i] if d[i]>.25*E.max() else np.nan
rows=[]
for on,v,x,t in at(0):
    if 'on' in v[0] and len(v)>3: r=np.array([onset(x,t,n['midi'])-onset(ours,on*e8+OWN,n['midi'])+(n['b']-on)*e8*1000 for n in v]); rows.append(np.r_[r,[np.nan]*(6-len(r))])
if rows: m=np.nanmedian(rows,0); i=np.isfinite(m); print(f'\narpeggios, ms from the beat, first string to last, {len(rows)} of them\n  original',m.round(),'\n  "roll": about',round(float(np.polyfit(np.arange(6)[i],m[i],1)[0]),1),'(set:',FIRST.get('roll'),')')
B=[(150,400),(400,900),(900,2000),(2000,4000),(4000,9000)]; tone={}; rise={0:[],1:[]}
for on,v,x,t in at(0):
    if 'on' in v[0] or len(v)<3 or any(n['k']=='x' for n in v) or v[0]['b']==v[-1]['b']: continue
    for w,(y,d) in enumerate(((x,t),(ours,on*e8+OWN))):
        a=int((d-.01)*R); F=np.abs(np.fft.rfft(y[a:a+2048]*np.hanning(2048)))**2; f=np.fft.rfftfreq(2048,1/R); tone.setdefault((w,v[0]['s']>v[-1]['s']),[]).append([10*np.log10(F[(f>=l)&(f<h)].sum()/F.sum()+1e-9) for l,h in B])
        s=y[int((d-.09)*R):int((d+.17)*R)]; E=np.array([np.sqrt(np.mean(s[i:i+64]**2)) for i in range(0,len(s)-64,22)]); k=int(np.argmax(E[30:150]))+30; b=E[max(0,k-60):k].min(); i=k
        while i>0 and E[i]>b+.2*(E[k]-b): i-=1
        rise[w].append(int(np.argmax(E[i:]>=b+.9*(E[k]-b))))
if len(tone)==4:
    print('\nstrums: ms until full',*(f'{n} {np.median(rise[w]):.0f}' for w,n in enumerate(('original','ours'))),'; down minus up, dB, from low to high frequencies (small in ours: up and down cannot be told apart, raise the second number of "sweep")')
    for w,n in enumerate(('original','ours')): print(f'  {n:9}',(np.median(tone[w,False],0)-np.median(tone[w,True],0)).round(1))
print('  "sweep" set:',FIRST.get('sweep'))
