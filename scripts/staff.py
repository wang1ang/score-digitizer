"""Pages with only a staff: the notes that recognize.py has read get a string and a fret, from the signs for the left hand and the least effort (fingering.py)."""
import cv2,json,re,sys,numpy as np      # "v" as a second argument of recognize.py prints what each stem says
from page import PAGE,HARM,ROOT,work
import fingering,hands,symbols

def look(P,*names):
    """the average look of these signs on this page (of their biggest pile)"""
    r={}
    for p in P['staff']:
        n=p[0]['name']
        if n in names and len(p)>r.get(n,(0,))[0]:
            m=symbols.mean(p)>.5; m=m[np.ix_(m.any(1),m.any(0))]
            if n not in('sharp','natural') or m.shape[0]>80: r[n]=(len(p),m)
    return {n:m for n,(_,m) in r.items()}

def accidentals(ink,P,geo):
    """sharps and naturals wherever they stand, also when they touch a line, a head or each other"""
    S=geo['systems']; gap=(S[0]['lines'][4]-S[0]['lines'][0])/4; out=[]
    for f in hands.fingers(ink,look(P,'sharp','natural'),geo,[],.56):
        if f['sure']<.66 and f['n']=='natural': continue
        out.append(dict(name=f['n'],cx=f['x'],cy=f['y'],h=1,y=f['y'],sys=min(range(len(S)),key=lambda q:abs(np.mean(S[q]['lines'][:5])-f['y'])),sure=f['sure']))
    return out

def graces(ink,P,geo,H):
    """small heads that hang together with something: dict(x,y,sys)"""
    S=geo['systems']; gap=(S[0]['lines'][4]-S[0]['lines'][0])/4; full=drawing(); out=[]
    for f in hands.fingers(ink,look(P,'grace','head','half'),geo,[],.72):
        if f['n']!='grace' or any(abs(f['x']-x)<gap*.6 and abs(f['y']-y)<gap*.6 for x,y in H): continue
        v=[v for v in stem(dict(x=f['x'],y=f['y']),gap*.62,ink,full) if v[0]=='up']
        if 'v' in sys.argv: print('grace?',int(f['x']),int(f['y']),f['sure'],v)
        if v and f['sure']>.74: out.append(dict(x=f['x'],y=f['y'],sys=min(range(len(S)),key=lambda q:abs(np.mean(S[q]['lines'][:5])-f['y']))))
    return out

def stem(h,gap,ink,full):
    """the note's stem followed in the drawing, and how many beams or flags are at its end: [(up or down, x, end, length in eighths)]"""
    out=[]
    for way,side in((-1,1),(1,-1)):
        best=None
        for x in range(int(h['x']+side*gap*.3),int(h['x']+side*gap*.75),side):
            y=int(h['y']); last=y; miss=0
            if not full[y-int(gap*.35):y+int(gap*.35)+1,x].any(): continue
            while 0<y<full.shape[0]-1 and miss<gap*.3:
                y+=way
                if full[y,x-1:x+2].any(): last=y; miss=0
                else: miss+=1
            if best is None or abs(last-h['y'])>abs(best[1]-h['y'])+3: best=(x,last)
        if best is None or abs(best[1]-h['y'])<gap*1.9: continue
        x,far=best; room=abs(far-h['y'])-gap*.9; n=0
        # the line must be thin a little before its end, else it is another head or a number
        for sd in(1,-1):
            c=full[:,x+sd*int(gap*.3):x+sd*int(gap*.3)+sd*int(gap*.2):sd].all(1); y0,y1=sorted((far-way*int(-gap*.35),far-way*int(min(room,gap*2.2)))); r=np.flatnonzero(np.diff(np.concatenate([[0],c[max(0,y0):y1],[0]]).astype(int)))
            k=sum(1 if b-a<gap*.85 else 2 for a,b in zip(r[::2],r[1::2]) if gap*.33<b-a<gap*1.6); n=max(n,k)
        if not n:
            y0,y1=(far,far+gap*1.6) if way<0 else (far-gap*1.6,far); n=int(ink[int(y0):int(y1),int(x+gap*.12):int(x+gap*.75)].any(1).mean()>.6 and full[int(y0):int(y1),int(x-gap*.7):int(x-gap*.2)].mean()<.3)
        out.append(('up' if way<0 else 'down',x,far,2/2**n))
    return out

def drawing(cache={}):
    if not cache: cache['i']=cv2.imread(work('ink.png'),0)<128
    return cache['i']
def thick(L,gap):
    """thick bar lines (repeats, the end)"""
    m=drawing()[int(L[0]):int(L[4])].mean(0)>.97; e=np.flatnonzero(np.diff(np.concatenate([[0],m,[0]]).astype(int))); return [float(b) for a,b in zip(e[::2],e[1::2]) if b-a>gap*.22]

def rhythm(cols,ink,length,dots,size,gap,warn,n):
    """When each column sounds. All readings of the bar are weighed together: every note should begin where another one ends, the bar should
    come out full, and wide spaces should be long. One stem or rest read wrongly then does not upset what follows."""
    if not cols: return cols,[]
    full=drawing()
    def read_(h):
        v=stem(h,gap,ink,full)
        if v: h['stem']={w for w,*_ in v}
        return [4] if h['k'] in('half','diamond2') else [8] if h['k']=='whole' else [q for *_,q in v]
    items=[]
    for c in cols:
        ds=[[h['d']] if h['k']=='rest' else read_(h) for h in c]
        for h,d in zip(c,ds):
            own=[(abs(o['y']-h['y']),e) for o,e in zip(c,ds) if e and o['k']!='rest']; h['read']=bool(d); d=d or (min(own,key=lambda v:v[0])[1] if own else [2])
            if any(gap*.6<x-h['x']<gap*2.4 and abs(y-h['y'])<gap*.75 for x,y in dots): d=[max(d)*1.5]
            h['long']=max(d); h['all']=d
        items.append(sorted({v for h in c for v in h['all']}))
    if 'v' in sys.argv: [print('   ',n,[(h.get('n',h['k']),int(h['x']),int(h['y']),h['k'],h['all'],h['read']) for h in c]) for c in cols]
    X=[float(np.median([h['x'] for h in c])) for c in cols]; wide=np.diff(X); unit=(X[-1]-X[0]+gap*2.5)/size
    # two voices: stems up and stems down. Each runs on by itself, a rest carries on the voice that has just ended.
    part=[{w:max((h['long'] for h in c if w in h.get('stem',())),default=0) for w in('up','down') if any(w in h.get('stem',()) for h in c)} for c in cols]
    still=[max((h['long'] for h in c if h['k']=='rest'),default=0) for c in cols]
    def go(v,i,u):
        v=dict(v); a=0
        for w,e in v.items():
            if w in part[i] and abs(e-u)>1e-6: a+=1.5
        for w in('up','down'):
            if w in part[i]: v[w]=u+part[i][w]
            elif still[i] and abs(v.get(w,u)-u)<1e-6: v[w]=u+still[i]
        return tuple(sorted(v.items())),a
    beam=[(0,(0,),frozenset(items[0]),go((),0,0)[0])]          # cost, times, ends still to come, end of each voice
    for i in range(1,len(cols)):
        new={}
        for cost,T,ends,voice in beam:
            t=T[-1]
            for u in sorted({t,*(e for e in ends if e>=t),*(t+v for v in(.5,1,1.5,2,3,4))}):
                if u>=size: continue
                d=u-t; a=cost
                if d==0:
                    if wide[i-1]>gap*2.3: continue
                    a+=.6+max(0,wide[i-1]/gap-1)*1.2
                else:
                    if u not in ends: a+=3
                    a+=1.6*len([e for e in ends if t<e<u-1e-6])                     # something ended there and nothing followed
                    a+=.8*abs(np.log(wide[i-1]/unit/d**.7))
                k=(T+(u,)); z=frozenset({e for e in ends if e>u+1e-6}|{u+v for v in items[i]}|({e for e in ends if e==u} if d==0 else set()))
                vo,more=go(voice,i,u); a+=more
                if k not in new or new[k][0]>a: new[k]=(a,k,z,vo)
        beam=sorted(new.values(),key=lambda v:v[0])[:300]
    def last(b): return b[0]+2.5*(max(b[2])!=size)+1.5*sum(e>size for e in b[2])+.8*len([e for e in b[2] if e<size])+1.5*sum(abs(e-size)>1e-6 for w,e in b[3])
    b=min(beam,key=last); c_=last(b)
    if c_>6: warn('bar',n,'rhythm uncertain, cost',round(float(c_),1),'times',b[1])
    out={}
    for t,c in zip(b[1],cols):
        for h in c: h['long']=min([v for v in h['all'] if t+v<=size] or [size-t],key=lambda v:-v)
        out.setdefault(t,[]).extend(c)
    return list(out.values()),sorted(out.items())

def correct(d,fix,O,midi):
    """page.json "read": {"5": {"0": "1.7 6.0v", "1.5": null, "from": {"0": "1.4"}}}: what was read wrongly in bar 5. Time -> string.fret (v: bass voice); null: nothing begins there; "from", "to", "hold" ... go into the bar as they are"""
    t=d['t']; st=d['staff'].split(); W=[list(v) for v in zip(t,d['tab'],d['low'],st,d['x'])]
    for k,v in (fix or {}).items():
        try: at=float(k)
        except ValueError: d[k]=v; continue
        w=next((w for w in W if abs(w[0]-at)<.01),None)
        if w is None: w=[at,'','','-',round(float(np.interp(at,t,d['x'])))]; W.append(w)
        if v is None: w[1:4]=['','','-']; continue
        known={midi(q):q for q in re.findall(r'[A-G][#b]*\d',w[3])}; names='C C# D D# E F F# G G# A A# B'.split(); w[1]=v.replace('v',''); w[2]=' '.join(sorted(q[-1] for q in re.findall(r'(\d)\.\d+v',v)))
        P=sorted(O[int(a)-1]+(int(f) if g!='n' else HARM[int(f)])+12 for g,a,f in re.findall(r'([a-z]?)(\d)\.(\d+)',v)); w[3]=''.join(known.get(p) or names[p%12]+str(p//12-1) for p in P)
    W=sorted(w for w in W if w[1] or abs(w[0]-round(w[0]))<.01); d.update(t=[w[0] for w in W],tab=[w[1] for w in W],low=[w[2] for w in W],staff=' '.join(w[3] for w in W),x=[w[4] for w in W])
    if d['t']==[0,1,2,3,4,5] and d['len']==6: del d['t'],d['len']
    return d

def play(later,ink,geo,P,O,warn,midi,signs,small):
    gap=(geo['systems'][0]['lines'][4]-geo['systems'][0]['lines'][0])/4; px=geo['px']; B,R=hands.signs(ink,geo,drawing()); looks={}
    for p in P['staff']:
        n=p[0]['name'] or ''
        if n[:1]=='f' and n[1:].isdigit() and len(p)>looks.get(n[1:],(0,))[0]: m=symbols.mean(p)>.5; looks[n[1:]]=(len(p),m[np.ix_(m.any(1),m.any(0))])
    F=hands.fingers(ink,{k:m for k,(_,m) in looks.items()},geo,[(r['x'],r['y'],r['r']) for r in R]+[(b['x']+gap*1.4,b['y'],gap*1.6) for b in B])
    json.dump(dict(rings=R,fingers=F,accidentals=signs,graces=small),open(work('read.json'),'w'),default=float)      # restamp.py draws what stands here
    cols=[]; where=[]
    for n,l in enumerate(later):
        for k,c in enumerate(l['slots']):
            if not c: continue
            x=l['xs'][k]; g=[h for h in l['gr'] if x==min((v for v in l['xs'] if v and v>h['x']),default=0)]
            ns=[dict(p=midi(h['n'])-12,n=h['n'],d=.5 if h['k']=='grace' else max(.25,l['ends'].get(id(h),l['start'])-l['TM'][k]),grace=h['k']=='grace',x=h['x'],y=h['y'],k=h['k'],sys=l['sys'],stem=h.get('stem',set())) for h in sorted(g,key=lambda h:h['x'])+sorted(c,key=lambda h:h['y'])]
            cols.append(dict(t=l['start']+l['TM'][k],notes=ns,barre=next((b['n'] for b in B if b['sys']==l['sys'] and b['x']-gap*.8<x<b['end']+gap*.4),None),bar=n,k=k,x=x)); where.append((n,k))
    heads=[n for c in cols for n in c['notes']]
    # a finger number stands to the left of its head (past a sharp), or just above or below it
    pairs=sorted(((abs(f['y']-n['y'])*2.2+abs(n['x']-f['x']-gap*1.3)*.6+(0 if n['x']-f['x']>gap*.5 else gap*.6),i,j) for i,f in enumerate(F) for j,n in enumerate(heads) if -gap*.5<n['x']-f['x']<gap*3.6 and abs(f['y']-n['y'])<gap*(1.0 if n['x']-f['x']>gap*.6 else 1.9)),key=lambda v:v[0]); a,b=set(),set()
    for c,i,j in pairs:
        if i in a or j in b: continue
        a.add(i); b.add(j); heads[j]['finger']=int(F[i]['n'])
    # a string number stands beside its head; with a dashed line it is meant for the whole voice under or over that line
    for r in R:
        near=sorted((np.hypot((n['x']-r['x'])*(.7 if n['x']<r['x'] else 1),n['y']-r['y'])+gap*(n.get('string') is not None)*3,j) for j,n in enumerate(heads) if n['sys']==r['sys'])
        if not near or near[0][0]>gap*2.6: continue
        n=heads[near[0][1]]; n['string']=r['n']
        if r['end']:
            for c in cols:
                if c['notes'][0]['sys']==r['sys'] and n['x']+gap*.5<c['x']<r['end']+gap*.6: c['on']=(r['n'],n['stem'])
    v=fingering.solve(cols,O)
    # the same bar again without its signs is played as before (also from the page before)
    def sheet(n): return {(round(c['t']-later[n]['start'],2),q['p'],q['grace']):q for c in cols if c['bar']==n for q in c['notes']}
    old=[]; before=PAGE.get('after')
    if before and (f:=ROOT/'build'/before/'bars.json').exists(): old=[{(t,p,g):s for t,p,g,s in b.get('played',[])} for b in json.loads(f.read_text())['bars']]
    old=[(o,None) for o in old]; again=0
    for n in range(len(later)):
        me=sheet(n); played={}
        for c,w in zip(cols,v):
            if c['bar']==n: played.update({(round(c['t']-later[n]['start'],2),q['p'],q['grace']):s for (s,f),q in zip(w,c['notes'])})
        like=lambda o:len(set(o)&set(me))/max(1,len(set(o)|set(me)))
        best=max(old,key=lambda o:like(o[0]),default=None)
        if best and like(best[0])>.6 and not any(q.get('finger') is not None or q.get('string') for q in me.values()):
            again+=1
            for k,q in me.items():
                if k in best[0]: q['string']=best[0][k]; played[k]=best[0][k]
        old.append((played,n))
    if again: print(again,'bars fingered like an earlier one'); v=fingering.solve(cols,O)
    bars=[]
    for n,l in enumerate(later):
        mine=[(c,w) for c,w in zip(cols,v) if c['bar']==n]; N=len(l['TM']); tab=['']*N; st=['-']*N; low=['']*N; X=[l['xs'][k] if l['xs'][k] is not None else l['at'].get(l['TM'][k]) for k in range(N)]
        for c,w in mine:
            k=c['k']; g=any(q['grace'] for q in c['notes']); tab[k]=' '.join(('g' if q['grace'] else 'l' if g and s in [s_ for (s_,_),q_ in zip(w,c['notes']) if q_['grace']] else '')+f'{s}.{f}' for (s,f),q in zip(w,c['notes'])); st[k]=''.join(q['n'] for q in sorted(c['notes'],key=lambda q:q['p']))
            low[k]=' '.join(map(str,sorted({s for (s,f),q in zip(w,c['notes']) if q['stem']=={'down'}})))
        kn=[k for k in range(N) if X[k] is not None]; X=[X[k] if X[k] is not None else float(np.interp(l['TM'][k],[l['TM'][j] for j in kn],[X[j] for j in kn])) for k in range(N)] if kn else [l['a']]*N
        d=dict(tab=tab,low=low,staff=' '.join(st),x=[round(float(v_)/px)+12 for v_ in X],row=l['sys'],fingers=[[q.get('finger') for q in c['notes']] for c,_ in mine],strings=[[q.get('string') for q in c['notes']] for c,_ in mine],barre=[c['barre'] for c,_ in mine])
        d['t']=[round(t,4) for t in l['TM']]; d['len']=l['size']
        d=correct(d,PAGE.get('read',{}).get(str(n+1)),O,midi)
        d['played']=[(round(c['t']-l['start'],2),q['p'],q['grace'],s) for c,w in mine for (s,f),q in zip(w,c['notes'])]
        bars.append(d)
    return bars
