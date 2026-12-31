"""Read the notes from the named piles: TAB, pitches and rhythm. Writes bars.json and compares with the hand-checked bars.json of the page, if there is one."""
import cv2,json,numpy as np
from page import PAGE,BARS,HARM,above,work          # HARM, harmonics: fret -> how far above the open string they sound
import symbols
ink,geo,P=symbols.run(); px=geo['px']
note=[]                                   # things a person should look at
def warn(*a):
    if a[0]=='bar' and str(a[1]) in PAGE.get('read',{}): print('  bar',*a[1:],'(looked at)'); return      # an entry in page.json "read", even an empty one, says that somebody has looked
    note.append(' '.join(map(str,a))); print('  CHECK',*a)
items={k:[i for p in ps for i in p] for k,ps in P.items()}
head=symbols.mean(max((p for p in P['staff'] if p[0]['name']=='head'),key=len))
STEP='CDEFGAB'; O=PAGE['open_strings']; SEMI=dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)
def midi(n): return SEMI[n[0]]+('#' in n)-('b' in n)+12*(int(n[-1])+1)
def spell(m): return ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'][m%12]+str(m//12-1)
REST=dict(rest8=1,rest=2,rest2=4)            # rests take up time like notes do; lengths in eighths

def heads_in(i,gap,L):
    """filled heads hidden inside a clump (touching heads, head + flag, head + slur)"""
    im=np.pad(i['img'],40).astype(np.float32); r=[]
    if min(im.shape[0]-head.shape[0],im.shape[1]-head.shape[1])<0: return r
    # the middle of a head must be solid ink; the outline may be covered by a neighbour
    core=(head>.6).astype(np.float32); solid=cv2.matchTemplate(im,core,cv2.TM_CCORR)/core.sum()
    m=cv2.matchTemplate(im,head,cv2.TM_CCOEFF_NORMED); m[solid<.86]=-1
    while m.max()>.5:
        y,x=np.unravel_index(m.argmax(),m.shape); r.append((i['x']-40+x+head.shape[1]/2,i['y']-40+y+head.shape[0]/2,round(float(m.max()),2)))
        Y,X=np.ogrid[:m.shape[0],:m.shape[1]]; m[(abs(Y-y)<gap*.3)&(abs(X-x)<gap*1.1)]=-1
        m[(abs(Y-y)<gap*.9)&(abs(X-x)<gap*.5)]=-1
    # two heads a step apart melt into one blob: try one head in each of two opposite corners
    b=(head>.5).astype(np.uint8); b=b[np.ix_(b.any(1),b.any(0))]; (h,w),(ih,iw)=b.shape,i['img'].shape
    if len(r)<2 and 0<iw-w<w*.8 and h*.2<ih-h<h*.8:
        for f in(0,1):
            u=np.zeros((ih,iw),np.uint8); u[:h,(iw-w)*f:(iw-w)*f+w]|=b; u[-h:,(iw-w)*(1-f):(iw-w)*(1-f)+w]|=b; v=float((u&i['img']).sum()/(u|i['img']).sum())
            if v>.8: r=[(i['x']+(iw-w)*f+w/2,i['y']+h/2,round(v,2)),(i['x']+(iw-w)*(1-f)+w/2,i['y']+ih-h/2,round(v,2))]
    return r

METER=PAGE.get('meter',{})                   # bar number on this page -> its length in eighths, where it is not 6; "all" = every other bar
def word(i):                  # an S that is part of a word (Strings, Dsus4) is no slide: a letter before it, or two after it (SL has one); two of them side by side are gliss., counted once
    side=lambda i,d:next((j for j in S if j is not i and -gap*.2<(j['x']-i['x']-i['w'] if d>0 else i['x']-j['x']-j['w'])<gap*.45 and abs(j['y']+j['h']-i['y']-i['h'])<gap*.6 and j['h']<gap*3),None)
    n,m=side(i,1),side(i,-1)
    if m and m['name']=='S': return True
    if n and n['name']=='S': return False
    return bool(m or n and side(n,1))
carry=None; harm={}; tied={}; bars=[]; start=0; sound={}; hidden=[]; signs=[]; later=[]; ONLY=PAGE.get('staff_only')      # sound: written pitch -> when its note ends, counted from the start of the page
if ONLY: import staff; ACC=staff.accidentals(ink,P,geo); SMALL=staff.graces(ink,P,geo,[(i['cx'],i['cy']) for i in items['staff'] if i['name'] in('head','half','whole','grace')]+[(i['cx'],i['cy']) for i in ACC if i['sure']>.7])
for q,s in enumerate(geo['systems']):
    L=s['lines']; gap=(L[4]-L[0])/4; S=[i for i in items['staff'] if i['sys']==q]; T=[i for i in items['tab'] if i['sys']==q]
    if ONLY: S=[i for i in S if i['name'] not in('sharp','natural') and not(i['name']=='rest2' and not L[0]-gap*.3<i['cy']<L[4]+gap*.3)]+[i for i in ACC if i['sys']==q]
    by=lambda n:[i for i in S if i['name']==n]
    H=[]
    for i in S:
        if i['name'] in('head','half','whole','grace','diamond','diamond2'):
            at=(i['cx'],i['cy'])
            if i['name']=='head' and (i['w']>head.shape[1]*1.25 or i['h']>head.shape[0]*1.12):      # a slur hangs on it: the middle of the symbol is not the middle of the head
                f=heads_in(i,gap,L); at=f[0][:2] if len(f)==1 else at
            if i['name']=='grace' and i['h']>gap*1.3: at=(i['cx'],i['y']+i['h']-gap*.36)      # stem and flag in one piece with the head: the head is at the foot
            if i['name'][:4]=='diam' and i['h']>gap*2: at=(i['cx'],i['y']+i['h']-gap*.5)      # the same for a harmonic
            H.append(dict(x=at[0],y=at[1],k=i['name']))
        elif i['name'] is None:
            f=heads_in(i,gap,L); H+=[dict(x=x,y=y,k='head') for x,y,c in f]
            hidden+=[[q,float(x),float(y)] for x,y,c in f]
            if f: print('  clump in system',q+1,'x',int(i['cx']),'->',len(f),'heads, match',[c for *_,c in f])
    if ONLY: H+=[dict(x=i['x'],y=i['y'],k='grace') for i in SMALL if i['sys']==q and not any(abs(h['x']-i['x'])<gap*.6 and abs(h['y']-i['y'])<gap*.6 for h in H)]
    first=min(h['x'] for h in H)
    for h in H:
        p=(L[4]-h['y'])/(gap/2); h['p']=round(p); h['err']=abs(p-h['p'])
        if h['err']>.36 and h['k'][:4]!='diam': print('  system',q+1,'head between two pitches, the TAB decides: x',int(h['x']),round(p,2))
        d=30+h['p']; h['name']=STEP[d%7]; h['oct']=d//7        # bottom line = E4 (30 steps above C0), written pitch
    off=lambda i,h:abs((i['y']+i['h']-gap*.5 if i['name']=='flat' else i['cy'])-h['y'])
    of=lambda i,h:0<h['x']-i['cx']<gap*(2.9 if i['name']=='flat' else 2.2) and off(i,h)<gap*.4                    # this sharp / flat / natural belongs to this head
    nat=by('natural') if ONLY else [dict(i,cy=i['y']+float(np.mean([r for r in range(i['h']) if np.ptp(np.flatnonzero(i['img'][r]))>i['w']*.6] or [i['h']/2]))) if i['h']>gap*1.8 else i for i in by('natural') if i['img'].any(1).all()]; nat=[dict(name='natural',cx=i['cx'],cy=np.mean([j['cy'] for j in nat if abs(j['cx']-i['cx'])<gap*.3 and abs(j['cy']-i['cy'])<gap*1.2])) for i in nat]      # may be in two pieces
    key={STEP[(30+round((L[4]-i['cy'])/(gap/2)))%7] for i in by('sharp') if i['cx']<first-gap and not any(of(i,h) for h in H)}
    edges=[geo['left']]+sorted([b for b in s['bars'] if b>first]+(staff.thick(s['lines'],gap) if ONLY else [])); edges=[b for n_,b in enumerate(edges) if n_==0 or b-edges[n_-1]>gap]
    # what each head's stem says about its length
    def length(h):
        out=[]
        for st in s['stems']:
            if abs(abs(st['x']-h['x'])-gap*.5)>gap*.3 or not st['t']-gap*.6<h['y']<st['u']+gap*.6: continue
            up=st['x']>h['x']; far=st['t'] if up else st['u']
            if abs(far-h['y'])<gap*.8: continue
            h.setdefault('stem',set()).add('up' if up else 'down')
            on=[(b,abs(far-np.interp(st['x'],[b['a'],b['e']],[b['ya'],b['ye']]))) for b in s['beams'] if b['a']-6<=st['x']<=b['e']+6]
            beam=any(d<b['t'] for b,d in on); inner=[b for b,d in on if b['t']<=d<gap*1.5] if beam else []
            y0,y1=(far,far+gap*1.6) if up else (far-gap*1.6,far)
            flag=ink[int(y0):int(y1),int(st['x']+5):int(st['x']+gap*.75)].any(1).mean()>.45
            if not flag and abs(far-h['y'])>gap*4: flag=any(ink[int(y_):int(y_+gap*1.6),int(st['x']+5):int(st['x']+gap*.75)].any(1).mean()>.9 for y_ in np.arange(*((far,h['y']-gap*2.6) if up else (h['y']+gap,far-gap*1.6)),gap*.2))      # a sign written into the stem makes it look longer
            v=(1/2**len(inner)) if beam or flag else 2
            if any(b['a']<i['cx']<b['e'] for b in inner for i in by('triplet')): v*=2/3
            out.append(v)
        if h['k'] in('half','diamond2'): return [4]
        if h['k']=='whole': return [8]
        return out
    dots=[(i['cx'],i['cy']) for i in by('dot')]
    for a,b in zip(edges,edges[1:]):
        if b-a<gap*4 and not any(a<h['x']<b for h in H): continue                       # only a new time signature between two lines
        hs=sorted([h for h in H if a<h['x']<b and h['k']!='grace']+[dict(x=i['cx'],y=i['cy'],p=99,k='rest',d=REST[i['name']]) for i in S if i['name'] in REST and a<i['cx']<b],key=lambda h:h['x']); gr=[h for h in H if a<h['x']<b and h['k']=='grace']
        for h in gr: length(h)
        cols=[]
        def own_up(h): return [v['x'] for v in s['stems'] if h['k']!='rest' and abs(v['x']-h['x']-gap*.5)<gap*.3 and v['t']-gap*.6<h['y']<v['u']+gap*.6 and h['y']-v['t']>gap*.8]
        def apart(h,o): a,b=own_up(h),own_up(o); return bool(a and b) and abs(np.mean(a)-np.mean(b))>gap*.6      # each has its own upward stem: one after the other, however close
        for h in hs:
            # neighbours in pitch stand side by side
            if cols and not any(apart(h,o) for o in cols[-1]) and h['x']-cols[-1][0]['x']<gap*(1.35 if any(abs(g['p']-o['p'])==1 and abs(g['x']-h['x'])<gap*.4 for o in cols[-1] for g in hs) else .95): cols[-1].append(h)
            else: cols.append([h])
        acc={}
        for h in sorted(hs+gr,key=lambda h:h['x']):
            if h['k']=='rest': continue
            for i in by('sharp')+by('flat')+nat:
                if of(i,h) and not any(o is not h and of(i,o) and abs(o['x']-h['x'])<gap*1.6 and off(i,o)<off(i,h) for o in hs+gr if o['k']!='rest'): acc[h['p']]=dict(sharp='#',flat='b').get(i['name'],'')
            h['n']=h['name']+acc.get(h['p'],'#' if h['name'] in key else '')+str(h['oct'])
        if ONLY: cols,given=staff.rhythm(cols,ink,length,dots,METER.get(str(len(bars)+1),METER.get('all',6)),gap,warn,len(bars)+1)
        t=0; active=[]; col={}; ends={}; quiet={}; rests=[c for c in cols if all(h['k']=='rest' for h in c)]; cols=[c for c in cols if c not in rests or any(h['d']<4 for h in c)]      # a half rest away from any note is only a filled-up bar
        still=0; at_={}; n=len(bars)+1; size=METER.get(str(n),METER.get('all',6)); tick=lambda v:round(v*12)/12
        for c in cols if not ONLY else []:
            if active: t=min(e for e in active if e>t+1e-6) if any(e>t+1e-6 for e in active) else t
            if t>=size or t in col: warn('bar',n,'rhythm does not fit at',t); break
            for h in c:
                if h['k']=='rest': active.append(t+h['d'])
            if all(h['k']=='rest' for h in c):
                if still<=t+1e-6: quiet[t]=c[0]['x']                  # nobody sounds on: silence
                col[t]=[]; at_[t]=c[0]['x']; continue
            c=[h for h in c if h['k']!='rest']; ds=[length(h) for h in c]
            for h in c:                            # side by side: the stem runs between the two and belongs to both
                for o in c:
                    if h.get('stem') or abs(h['p']-o['p'])!=1 or abs(h['x']-o['x'])<gap*.6: continue
                    for v in s['stems']:
                        if min(h['x'],o['x'])<v['x']<max(h['x'],o['x']) and v['t']-gap*.6<max(h['y'],o['y']) and min(h['y'],o['y'])<v['u']+gap*.6: way='down' if v['u']-max(h['y'],o['y'])>min(h['y'],o['y'])-v['t'] else 'up'; h['stem']={way}; o.setdefault('stem',set()).add(way)
            right=max(h['x'] for h in c)
            if not any(ds): warn('bar',n,'no stem at x',int(c[0]['x']))
            for h,d in zip(c,ds):
                d=d or min(((-len(e),abs(o['y']-h['y']),e) for o,e in zip(c,ds) if e),key=lambda v:v[:2],default=(0,0,[2]))[2]          # a chord note shares its neighbour's stem
                if any(gap*.6<x-(right if right-h['x']>gap*.6 else h['x'])<gap*2 and abs(y-h['y'])<gap*.75 for x,y in dots): d=[max(d)*1.5]
                active+= [tick(t+v) for v in d]; ends[id(h)]=tick(t+max(d)); still=max(still,tick(t+max(d)))
            col[t]=c
        if ONLY:
            for t,c in given: col[t]=[h for h in c if h['k']!='rest']; at_[t]=c[0]['x']; ends.update({id(h):t+h['long'] for h in c})
            active=[size]
        TM=sorted({*range(size),*col}); NT=len(TM); slots=[col.get(v) or None for v in TM]; xs=[float(np.median([h['x'] for h in c])) if c else None for c in slots]
        if not col:                        # no head it knows, only strums or muted strings
            warn('bar',n,'no notes found'); bars.append(dict(tab=['']*size,low=['']*size,staff=' '.join('-'*size),x=[round(float(a+(b-a)*(k+.5)/size)/px)+12 for k in range(size)])); start+=size; continue
        end=size if ONLY else max((ends[id(h)] for h in cols[-1] if id(h) in ends),default=size)
        if abs(end-size)>.01 and max(active)==size: warn('bar',n,'the last note ends at',end,'eighths, not',size)
        if max(active)!=size: warn('bar',n,'adds up to',max(active),'eighths, not',size)
        if ONLY:                            # no TAB: which string and fret is worked out for the whole page at once, below
            later.append(dict(sys=q,a=a,b=b,TM=TM,slots=slots,xs=xs,at=at_,gr=gr,ends=ends,size=size,start=start,quiet=quiet,hold=[i['cx'] for i in by('fermata') if a<i['cx']<b])); bars.append({}); start+=size; continue
        # TAB numbers go to the column they stand under
        tb=[i for i in T if a<i['cx']<b and i['name'] and i['name'].isdigit()]
        tb.sort(key=lambda i:i['cx'])
        if tb and not any(col.values()): warn('bar',n,'numbers but no notes above'); tb=[]
        for i in tb[:]:                    # 1 and 2 close together on one string: fret 12
            j=next((j for j in tb if i['name']=='1' and j['line']==i['line'] and 0<j['cx']-i['cx']<gap*1.3),None)
            if j: tb[next(k for k,o in enumerate(tb) if o is i)]=dict(i,name='1'+j['name'],cx=(i['cx']+j['cx'])/2); tb=[o for o in tb if o is not j]
        tab=[[] for _ in TM]; tx=[[] for _ in TM]; marks=sorted(i['cx'] for n_ in 'HPS' for i in by(n_) if a<i['cx']<b and not any(j is not i and j['name'] is None and 0<j['x']-i['x']-i['w']<gap*.4 and abs(j['y']+j['h']-i['y']-i['h'])<8 and i['name']=='H' and i['h']>gap for j in S))
        slid=set()
        for i in tb:
            g=[h for h in gr if abs(h['x']-i['cx'])<gap*.5]
            near=min((abs(v-i['cx']) for v in xs if v is not None),default=0)
            if not g and near>gap*.6 and any(j['line']==i['line'] and 0<j['cx']-i['cx']<gap*1.6 for j in tb): g=[None]; slid.add((i['line'],i['cx']))      # small notes melted into the chord on the staff: TAB still shows them
            k=min([k for k in range(NT) if xs[k] is not None and (not g or xs[k]>i['cx'])] or [k for k in range(NT) if xs[k] is not None],key=lambda k:abs(xs[k]-i['cx']))    # a grace note belongs to the next column
            if not g and abs(xs[k]-i['cx'])>gap: warn('bar',n,'number without a note above, x',int(i['cx']))
            tab[k].append(['g' if g else '',i['line'],int(i['name']),i['cx']]); 
            if not g: tx[k].append(i['cx'])
        # H / P / SL: the next note on the same string is slurred
        seq=sorted((e for c in tab for e in c),key=lambda e:e[3])
        if carry:
            r=next((r for r in seq if r[1]==carry),None); carry=None
            if r: r[0]='l'
        for m in marks:
            left=[e for e in seq if e[3]<m]; right=[e for e in seq if e[3]>m]
            hit=next((r for r in right if r[1] in {l[1] for l in left if left[-1][3]-l[3]<gap*.5}),None)
            hit=hit or next((r for r in right if r[3]-right[0][3]<gap*.5 and r[1] in {l[1] for l in left}),None)      # another string sounds in between
            if hit: hit[0]='l'
            elif left and b-m<gap*1.5: carry=left[-1][1]                  # slides over the bar line
            elif left and left[-1][0]=='g' or right and any(r[1] in{o[1] for o in right if o is not r and 0<o[3]-r[3]<gap*1.6} for r in right[:2]) and right[0][3]-m<gap*1.6: pass      # the sign of a grace note, which is slurred anyway
            else: warn('bar',n,'slur mark with no target, x',int(m))
        for e in seq:
            if (e[1],e[3]) in slid: next(r for r in seq if r[1]==e[1] and r[3]>e[3])[0]='l'
        for k in range(NT):                # diamonds: harmonics, their pitch comes from the TAB
            D=sorted((h for h in slots[k] or [] if h['k'][:4]=='diam'),key=lambda h:-h['y'])
            if D and tab[k]:
                E_=sorted(tab[k],key=lambda e:-e[1])
                if len(E_)==len(D) and all(abs(midi(h['n'])-(O[e[1]-1]+e[2]+24))<=2 and any(i['name']=='(' and i['line']==e[1] and 0<e[3]-i['cx']<gap*1.6 for i in T) for h,e in zip(D,E_)):      # number in brackets, head an octave above it: stopped there, touched 12 frets higher
                    for h,e in zip(D,E_): e[0]='n' if HARM.get(e[2])==e[2]+12 else 'r'; h['n']=harm[h['p']]=spell(O[e[1]-1]+e[2]+24)
                    continue
                if len(E_)!=len(D) or any(e[2] not in HARM for e in E_): warn('bar',n,'harmonics do not match the TAB'); continue
                for h,e in zip(D,E_): e[0]='n'; h['n']=harm[h['p']]=spell(O[e[1]-1]+HARM[e[2]]+12)
            else:
                for h in D: h['n']=harm.get(h['p'],h['n'])
        for k in range(NT):                # held over the bar line: keeps the sharp or flat it had there
            for h in slots[k] or []:
                was=tied.get(h['p'])
                if was and was[0]>=start+TM[k]-1e-6 and midi(h['n'])!=midi(was[1]) and not any(midi(h['n'])==O[l-1]+f+12 for _,l,f,_ in tab[k]): h['n']=was[1]
                tied[h['p']]=(start+ends[id(h)],h['n'])
        for k in range(NT):                # far from the staff the ledger lines are not evenly spaced: one step off is settled by the TAB
            pl=[O[l-1]+above(g_,f)+12 for g_,l,f,_ in tab[k]]; hs=slots[k] or []; have=[midi(h['n']) for h in hs]
            lost=[v for v in pl if v not in have]; far=[h for h in hs if midi(h['n']) not in pl and not -5<=h['p']<=13]
            if len(lost)==len(far)==1 and 0<abs(lost[0]-midi(far[0]['n']))<=2: print('  bar',n,far[0]['n'],'on ledger lines, read as',spell(lost[0]),'from the TAB'); far[0]['n']=spell(lost[0])
        for k in range(NT):                # a small head on short ledger lines sits a little high or low: one step off is settled by the TAB too
            pl=[O[l-1]+f+12 for g_,l,f,_ in tab[k] if g_=='g']; hs=[h for h in gr if xs[k] and xs[k]==min((v for v in xs if v and v>h['x']),default=0)]
            if len(pl)==len(hs)==1 and 0<abs(pl[0]-midi(hs[0]['n']))<=2 and hs[0]['err']>.15: print('  bar',n,'grace note',hs[0]['n'],'read as',spell(pl[0]),'from the TAB'); hs[0]['n']=spell(pl[0])
        out=[];st_=[]
        for k in range(NT):
            now=start+TM[k]; w=sorted([h['n'] for h in slots[k] or []]+[h['n'] for h in gr if xs[k] and xs[k]==min((v for v in xs if v and v>h['x']),default=0)]+[spell(O[l-1]+f+12) for g_,l,f,x_ in tab[k] if (l,x_) in slid],key=midi)
            pl=sorted(O[l-1]+above(g_,f)+12 for g_,l,f,_ in tab[k]); keep=[]; rest=pl[:]
            for v in w:
                if midi(v) in rest: rest.remove(midi(v)); keep.append(v)
                elif TM[k]==0 and (n==1 or n in PAGE.get('tied',[])): print('  bar',n,v,'has no number: tied from the bar before')
                elif not sound.get(midi(v),-1)>=now-1e-6 and v not in keep: warn('bar',n,'at',round(TM[k],2),v,       # a tied note is still sounding
                    'is on the staff but not in TAB')
            if rest: warn('bar',n,'at',round(TM[k],2),'TAB plays',rest,'but the staff does not')
            for h in slots[k] or []: sound[midi(h['n'])]=max(sound.get(midi(h['n']),0) if sound.get(midi(h['n']),0)>now+1e-6 and midi(h['n']) not in [midi(v) for v in keep] else 0,start+ends[id(h)])
            out.append(' '.join(f'{g}{l}.{f}' for g,l,f,_ in sorted(tab[k],key=lambda e:({'g':0,'l':1}.get(e[0],2) if any(z[0]=='g' for z in tab[k]) else 2,e[1])))); st_.append(''.join(keep) or '-')
        X=[np.median(tx[k]) if tx[k] else xs[k] if xs[k] is not None else at_.get(TM[k]) for k in range(NT)]; kn=[k for k in range(NT) if X[k] is not None]; tn=[TM[k] for k in kn]
        step=(X[kn[-1]]-X[kn[0]])/max(1,tn[-1]-tn[0])
        X=[X[k] if X[k] is not None else (np.interp(TM[k],tn,[X[j] for j in kn]) if k<kn[-1] else X[kn[-1]]+step*(TM[k]-tn[-1])) for k in range(NT)]
        low=[]                                             # stems down = the bass voice: which strings
        for k in range(NT):
            hk=(slots[k] or [])+[h for h in gr if xs[k] and xs[k]==min((v for v in xs if v and v>h['x']),default=0)]; r=set()
            for g_,l,f,_ in tab[k]:
                own=[h for h in hk if midi(h['n'])==O[l-1]+above(g_,f)+12 and (h['k']=='grace')==(g_=='g')]; way=set().union(*(h.get('stem',set()) for h in own))
                if not way: print('  no stem of its own: bar',n,'at',round(TM[k],2),f'{l}.{f}'); way={'down'} if l>4 else {'up'}
                if way=={'down'}: r.add(l)
            low.append(' '.join(map(str,sorted(r))))
        d=dict(tab=out,low=low,staff=' '.join(st_),x=[round(float(v)/px)+12 for v in X])      # 12: page.json counts from the photo edge, the drawing starts 12 in
        if size!=6: d['len']=size
        if NT>size: d['t']=[round(v,4) for v in TM]                                      # not only eighths: when each position sounds
        for i in by('arpeggio'):
            if a<i['cx']<b: k=next((k for k in range(NT) if xs[k] is not None and xs[k]>i['cx']),0); d['arpeggio']=True if k==0 else k+1      # which position is rolled, counted from 1
        if quiet: d['quiet']=[round(v,4) for v in quiet]
        if len(bars)//3!=q: d['row']=q
        hold=sorted({min((k for k in range(NT) if xs[k] is not None),key=lambda k:abs(xs[k]-i['cx'])) for i in by('fermata') if a<i['cx']<b})
        if hold: d['hold']=hold
        g=[e for c in tab for e in c if e[0]=='g']
        if g: d['grace_offset']=round(float(np.mean([min((x for c in tx for x in c if x>e[3]))-e[3] for e in g]))/px)
        signs+=[[n,k,round(float(i['cx']/px))+12] for k in('S','H','P','up','down','arpeggio') for i in by(k) if a<i['cx']<b and not(k=='S' and word(i))]
        bars.append(d); start+=size
if later: bars=staff.play(later,ink,geo,P,O,warn,midi,ACC,SMALL)
json.dump(signs,open(work("signs.json"),"w"))      # printed playing signs [bar, name, x], for signs.py
json.dump(dict(bars=bars,check=note,hidden_heads=hidden),open(work('bars.json'),'w'),ensure_ascii=False,indent=1)
print(len(bars),'bars,',sum(len(s.split()) for b in bars for s in b['tab']),'notes,',len(note),'things to check')
ref=BARS
if PAGE.get('by_hand'): print('notes of this page are read by hand: not compared')      # signs this script does not know (tapped harmonics, muted strings, knocks ...)
elif ref:
    bad=0; dx=[]
    norm=lambda s:[sorted(v.split()) for v in s]
    if len(ref)!=len(bars): print('DIFFERENT number of bars'); bad+=1
    for n,(r,b) in enumerate(zip(ref,bars),1):
        for k in('tab','staff','arpeggio'):
            if (norm(r[k])!=norm(b[k]) if k=='tab' else r.get(k)!=b.get(k)): bad+=1; print('DIFF bar',n,k,'\n   checked   ',r.get(k),'\n   recognized',b.get(k))
        dx+=[abs(u-v) for u,v,t in zip(r['x'],b['x'],b['tab'])]
        if r.get('grace_offset')!=b.get('grace_offset'): print('  note: bar',n,'grace offset',r.get('grace_offset'),'->',b.get('grace_offset'))
    far=[(n,k+1,u,v,bool(t)) for n,(r,b) in enumerate(zip(ref,bars),1) for k,(u,v,t) in enumerate(zip(r['x'],b['x'],b['tab'])) if abs(u-v)>15]
    print('  cursor positions over 15 apart (bar,pos,hand,found,has number):',far)
    print('differences:',bad,'| cursor x, largest gap to hand-set value:',max(dx),'median',np.median(dx),'(page is 1050 wide)')
    if bad: raise SystemExit(1)
elif note: raise SystemExit('stopped: fix the points above, or put checked notes in bars.json next to page.json')
