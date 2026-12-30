"""Let every stroke be as strong as in a complete recording of the piece (one the user owns; it stays out of the repository).
python scripts/follow.py <any page> <recording of the whole piece> [--dry]    (after export.py)
Lays the recording on our audio, compares the strokes one by one and writes "loud" (dB per event) into bars.json. Bars that are the same in the score share one value. Export and run again until "still to change" is small. Slides marked "clear" are left alone, and so are bars that cannot be laid on the recording."""
import collections,json,subprocess,sys
import numpy as np
from page import DIST,PIECE,ROOT,piece_pages
R=22050; H=220; NF=4096; OWN=.133; MOST=6; names=piece_pages(); FIRST=json.loads((ROOT/'scores'/names[0]/'page.json').read_text()); e8=30/FIRST['bpm']
load=lambda p:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',str(p),'-ac','1','-ar',str(R),'-f','f32le','-'],capture_output=True,check=True).stdout,np.float32)
js=(ROOT/'player'/'player.js').read_text()+''.join((DIST/f'{n}.js').read_text() for n in names)+'console.log(JSON.stringify(Score.sequence(Score.pages)))'
q=json.loads(subprocess.run(['node','-'],input=js,stdout=subprocess.PIPE,check=True,text=True).stdout)
files=[json.loads((ROOT/'scores'/n/'bars.json').read_text()) for n in names]; bars=[(n,i,b) for n,f in zip(names,files) for i,b in enumerate(f['bars'] if isinstance(f,dict) else f)]
G=collections.defaultdict(list)
for n in q['notes']:
    if n['s']: G[n['m'],n['p']].append(n)
X=[load(sys.argv[2]),load(DIST/f'{PIECE}.m4a')]; Y=[np.append(x[0],x[1:]-.9*x[:-1]) for x in X]
# where each bar lies in the recording: newly struck pitches of both, six seconds at a time
fq=np.fft.rfftfreq(NF,1/R); mi=69+12*np.log2(np.maximum(fq,1)/440); W=np.array([np.exp(-.5*((mi-p)/.35)**2)*(fq>70) for p in range(45,92)]).T
def struck(x): P=np.log(np.array([np.abs(np.fft.rfft(x[i:i+NF]*np.hanning(NF)))@W for i in range(0,len(x)-NF,H)])+1e-2); return np.maximum(P[12:]-P[:-12],0)
unit=lambda D:(D-D.mean(0))/(np.linalg.norm(D-D.mean(0))+1e-9)
A,B=struck(X[1]),struck(X[0]); T={}; L=int(6*R/H); shift={}; near=0
for (m,p),v in G.items(): T[m]=min(T.get(m,1e9),min(n['b'] for n in v)*e8+OWN)
for m in sorted(T)[::2]:
    a=int(T[m]*R/H); w=A[a:a+L]; best=(0,0)
    for d in range(near-(250 if not shift else 40),near+(251 if not shift else 41)):
        if 0<=a+d and a+d+len(w)<=len(B) and len(w)==L: best=max(best,(float((unit(w)*unit(B[a+d:a+d+L])).sum()),d))
    if best[0]>.3: near=best[1]; shift[m]=near*H/R
off=lambda m:np.interp(m,list(shift),list(shift.values())); last=max(shift)+1
print(f'{len(shift)} places laid on the recording, it runs {min(shift.values()):+.2f} to {max(shift.values()):+.2f} s beside ours; bars after {bars[last][0]} bar {bars[last][1]+1} are left alone' if last+1<len(bars) else 'the whole piece is laid on the recording')
dB=lambda e:10*np.log10(e+1e-10)
def level(x,t): a=max(0,int((t-.012)*R)); return dB(np.convolve(x[a:a+int(.13*R)]**2,np.ones(330)/330,'valid').max())
got={}; heard={}
for (m,p),v in G.items():
    own=[n for n in v if n['s']<7 and n['k'] not in('x','d')]; b=bars[m][2]; t=min(n['b'] for n in v)*e8+OWN
    if not own or m>last or b['t'][p] in b.get('clear',[]): continue
    r=[(level(x,at)+level(y,at))/2 for x,y,at in zip(X,Y,(t+off(m),t))]      # all of the sound and its bright part, half each: repeated bars agree best this way
    got[m,p]=r[0]-r[1]; heard[m,p]=r
alike=collections.defaultdict(list)
for m,(n,i,b) in enumerate(bars): alike[json.dumps([b['tab'],b['t'],b.get('strum')])].append(m)
mid=np.median(list(got.values())); step={}
for ms in alike.values():
    for p in {p for m,p in got if m in ms}:
        c=np.mean([got[m,p]-mid for m in ms if (m,p) in got])
        for m in ms:
            if (m,p) in got: step[m,p]=c
o,u=np.array(list(heard.values())).T; print(f'{len(got)} strokes: alike {np.corrcoef(o,u)[0,1]:.2f}, still to change {np.median(np.abs(list(step.values()))):.1f} dB (middle), {np.percentile(np.abs(list(step.values())),90):.1f} dB (one in ten is more)')
if '--dry' in sys.argv: raise SystemExit
for m,(n,i,b) in enumerate(bars):
    old=b.get('loud') or [0]*len(b['tab']); new=[round(float(np.clip(old[p]+.7*step.get((m,p),0),-MOST,MOST)),1) for p in range(len(b['tab']))]
    if any(new): b['loud']=new
for n,f in zip(names,files):
    P=ROOT/'scores'/n/'bars.json'; s=P.read_text(); w=next((i for i in(None,0,1,2,4) if json.dumps(json.loads(s),ensure_ascii=False,indent=i)==s.strip()),1); P.write_text(json.dumps(f,ensure_ascii=False,indent=w)+'\n'*s.endswith('\n'))
print('written; now build every page, export, and run this again')
