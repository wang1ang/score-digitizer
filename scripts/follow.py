"""Let every stroke be as strong as in a complete recording of the piece (one the user owns; it stays out of the repository).
python scripts/follow.py <any page> <recording of the whole piece> [--dry]    (after export.py)
Lays the recording on our audio, compares the strokes one by one and writes "loud" (dB per event) into bars.json. Bars that are the same in the score and are played alike share one value. Export and run again until "still to change" is small. Slides marked "clear" are left alone, and so are bars that cannot be laid on the recording."""
import collections,json,subprocess,sys
import numpy as np
from page import DIST,PIECE,ROOT,piece_pages
R=22050; H=220; NF=4096; OWN=.133; MOST=6; WHOLE=14; APART=3; names=piece_pages(); FIRST=json.loads((ROOT/'scores'/names[0]/'page.json').read_text()); e8=30/FIRST['bpm']
load=lambda p:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',str(p),'-ac','1','-ar',str(R),'-f','f32le','-'],capture_output=True,check=True).stdout,np.float32)
js=(ROOT/'player'/'player.js').read_text()+''.join((DIST/f'{n}.js').read_text() for n in names)+'console.log(JSON.stringify(Score.sequence(Score.pages)))'
q=json.loads(subprocess.run(['node','-'],input=js,stdout=subprocess.PIPE,check=True,text=True).stdout)
files=[json.loads((ROOT/'scores'/n/'bars.json').read_text()) for n in names]; bars=[(n,i,b) for n,f in zip(names,files) for i,b in enumerate(f['bars'] if isinstance(f,dict) else f)]
# every bar as often as it is played: k counts the bars in playing order
begin=[sum(q['len'][:k]) for k in range(len(q['len']))]; G=collections.defaultdict(list)
for n in q['notes']:
    if n['s']: G[max((k for k,m in enumerate(q['order']) if m==n['m'] and begin[k]<=n['b']+.5),default=q['order'].index(n['m'])),n['p']].append(n)
X=[load(sys.argv[2]),load(ROOT/'build'/names[0]/'played.wav')]; Y=[np.append(x[0],x[1:]-.9*x[:-1]) for x in X]
# where each bar lies in the recording: newly struck pitches of both, six seconds at a time
fq=np.fft.rfftfreq(NF,1/R); mi=69+12*np.log2(np.maximum(fq,1)/440); W=np.array([np.exp(-.5*((mi-p)/.35)**2)*(fq>70) for p in range(45,92)]).T
def struck(x): P=np.log(np.array([np.abs(np.fft.rfft(x[i:i+NF]*np.hanning(NF)))@W for i in range(0,len(x)-NF,H)])+1e-2); return np.maximum(P[12:]-P[:-12],0)
unit=lambda D:(D-D.mean(0))/(np.linalg.norm(D-D.mean(0))+1e-9)
A,B=struck(X[1]),struck(X[0]); L=int(6*R/H); D=np.arange(-250,601); last=len(begin)
at=[int((b*e8+OWN)*R/H) for b in begin]; at=[a for a in at if a+L<=len(A)]
size=np.sqrt(np.maximum((lambda c,m:c[L:]-c[:-L]-(m[L:]-m[:-L])**2/L)(np.vstack([np.zeros(47),np.cumsum(B**2,0)]),np.vstack([np.zeros(47),np.cumsum(B,0)])).sum(1),1e-9))
def match(A):      # how well each bar's six seconds fit the recording, moved by each of D
    r=np.full((len(at),len(D)),-1.)
    for i,a in enumerate(at):
        w=unit(A[a:a+L]); lo,hi=max(0,a+D[0]),min(len(B),a+D[-1]+L)
        if hi-lo<L: continue
        n=1<<int(np.ceil(np.log2(hi-lo+L)))
        c=np.fft.irfft((np.fft.rfft(B[lo:hi],n,0)*np.conj(np.fft.rfft(w,n,0))).sum(1),n)[:hi-lo-L+1]; r[i,lo-a-D[0]:lo-a-D[0]+len(c)]=c/size[lo:lo+len(c)]
    return r
fits={t:match(np.roll(A,t,1)) for t in range(-6,7)}; TUNE=max(fits,key=lambda t:np.median(fits[t].max(1))); fit=fits[TUNE]      # the recording may sound higher or lower as a whole
# one path through the whole piece: the player drifts, but does not jump
best=fit[0].copy(); back=[]; J=np.arange(-30,31)
for r in fit[1:]:
    c=np.array([np.roll(best,j)-.004*abs(j) for j in J]); back.append(c.argmax(0)); best=c.max(0)+r
i=int(best.argmax()); path=[i]
for h in back[::-1]: i=(i-J[h[i]])%len(D); path.append(i)
path=path[::-1]; sure=[float(fit[k,i]) for k,i in enumerate(path)]; shift=[D[i]*H/R for i in path]
good=[k for k,(i,v) in enumerate(zip(path,sure)) if v>.1 and v>fit[k].max()-.12]
rough=lambda b:np.interp(b,[begin[g] for g in good],[shift[g] for g in good]); bad=[k for k in range(last) if min(abs(k-g) for g in good)>2]
# then beat by beat: the attacks (all bands, 5 ms steps) within .2 s of that, again as one smooth path
h=110; nf=1024; ff=np.fft.rfftfreq(nf,1/R); edges=np.geomspace(150,9000,25); BAND=np.array([(ff>=a)&(ff<b) for a,b in zip(edges,edges[1:])],float).T; BAND=BAND[:,BAND.sum(0)>0]
def attacks(x): P=np.log(np.array([np.abs(np.fft.rfft(x[i:i+nf]*np.hanning(nf)))@BAND for i in range(0,len(x)-nf,h)])+1e-1); return np.maximum(P[3:]-P[:-3],0)
a,b=attacks(X[1]),attacks(X[0]); beats=np.arange(0,begin[-1]+q['len'][-1],1.); w0,w1=int(.6*R/h),int(1.0*R/h); E=np.arange(-40,41); fine=np.zeros((len(beats),len(E)))
for i,t in enumerate(beats):
    c=int((t*e8+OWN)*R/h); r=int((t*e8+OWN+rough(t))*R/h)
    if c<w0 or c+w1>len(a): continue
    w=unit(a[c-w0:c+w1])
    for j,e in enumerate(E):
        z=b[r+e-w0:r+e+w1] if r+e>=w0 else b[:0]
        if len(z)==len(w): fine[i,j]=(w*unit(z)).sum()
best=fine[0].copy(); back=[]; J=np.arange(-6,7)
for r in fine[1:]:
    c=np.array([np.concatenate([np.full(max(j,0),-9),best[max(-j,0):len(E)-max(j,0)],np.full(max(-j,0),-9)])-.006*abs(j) for j in J]); back.append(c.argmax(0)); best=c.max(0)+r
i=int(best.argmax()); path=[i]
for g in back[::-1]: i=i-J[g[i]]; path.append(i)
exact=np.array([rough(t)+E[i]*h/R for t,i in zip(beats,path[::-1])]); off=lambda k,at_=0:np.interp(begin[k]+at_,beats,exact)
print(f'recording sounds {TUNE:+d} semitones; {len(good)} of {len(at)} places fit, it runs {min(shift):+.2f} to {max(shift):+.2f} s beside ours; left alone (bars as played): {[k+1 for k in bad]}')
dB=lambda e:10*np.log10(e+1e-10)
def level(x,t): a=max(0,int((t-.012)*R)); return dB(np.convolve(x[a:a+int(.13*R)]**2,np.ones(330)/330,'valid').max())
got={}; heard={}
for (k,p),v in G.items():
    own=[n for n in v if n['s']<7 and n['k'] not in('x','d')]; b=bars[q['order'][k]][2]; t=min(n['b'] for n in v)*e8+OWN
    if not own or k in bad or b['t'][p] in b.get('clear',[]) or any(0<abs(b['t'][p]-z)<.3 for z in b['t']): continue      # a run this fast (gliss.) melts together: single notes in it cannot be measured
    r=[(level(x,at)+level(y,at))/2 for x,y,at in zip(X,Y,(t+off(k,b['t'][p]),t))]      # all of the sound and its bright part, half each: repeated bars agree best this way
    got[k,p]=r[0]-r[1]; heard[k,p]=r
alike=collections.defaultdict(list)
for m,(n,i,b) in enumerate(bars): alike[json.dumps([b['tab'],b['t'],b.get('strum')])].append(m)
mid=np.median(list(got.values())); step={}; plays=collections.defaultdict(list)
for k,m in enumerate(q['order']): plays[m].append(k)
played={m:sorted({p for k,p in got if k in plays[m]}) for m in plays}; sets=[]
for ms in alike.values():      # the same in the score and played alike: one value. A bar that swells into the next section keeps its own
    own_=[]
    for m in ms:
        if not played.get(m): continue
        old=bars[m][2].get('loud') or [0]*len(bars[m][2]['tab']); now=np.array([np.mean([got[k,p]-mid for k in plays[m] if (k,p) in got])+old[p] for p in played[m]])
        c=next((c for c in own_ if len(now)==len(c[0][1]) and np.sqrt(np.mean((now-np.mean([x for _,x,_ in c],0))**2))<APART),None)
        if c is None: own_.append([(m,now,old)])
        else: c.append((m,now,old))
    sets+=own_
for c in sets:
    for m,_,old in c:
        for i,p in enumerate(played[m]): step[m,p]=float(np.mean([x[i] for _,x,_ in c]))-old[p]
o,u=np.array(list(heard.values())).T; print(f'{len(got)} strokes: alike {np.corrcoef(o,u)[0,1]:.2f}, still to change {np.median(np.abs(list(step.values()))):.1f} dB (middle), {np.percentile(np.abs(list(step.values())),90):.1f} dB (one in ten is more)')
if '--dry' in sys.argv: raise SystemExit
for m,(n,i,b) in enumerate(bars):
    old=b.get('loud') or [0]*len(b['tab']); want={p:old[p]+.7*step[m,p] for p in range(len(b['tab'])) if (m,p) in step}; whole=float(np.clip(np.mean(list(want.values())),-WHOLE,WHOLE)) if want else 0      # how far the bar as a whole goes (a quiet section), then the strokes around it
    new=[round(float(np.clip(want[p],min(0,whole)-MOST,max(0,whole)+MOST)),1) if p in want else old[p] for p in range(len(b['tab']))]
    if any(new): b['loud']=new
for n,f in zip(names,files):
    P=ROOT/'scores'/n/'bars.json'; s=P.read_text(); w=next((i for i in(None,0,1,2,4) if json.dumps(json.loads(s),ensure_ascii=False,indent=i)==s.strip()),1); P.write_text(json.dumps(f,ensure_ascii=False,indent=w)+'\n'*s.endswith('\n'))
print('written; now build every page, export, and run this again')
