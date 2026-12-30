"""Cut the symbols-only page into single symbols and sort look-alikes into piles (this page only)."""
import cv2,json,os,numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
import re
from page import PAGE,SRC,BARS,NOTE,HARM,work
SAME=.70        # overlap needed to land in the same pile

def load():
    ink=(cv2.imread(work('symbols.png'),0)<128).astype(np.uint8)
    for x0,y0,x1,y1 in PAGE['vectorize'].get('split',[]): ink[y0:y1,x0:x1]=0        # two symbols that touch, parted by hand
    return ink,json.load(open(work('geometry.json')))

def strip_ledgers(ink,sysm,bottom):
    """remove ledger lines: wide thin horizontal runs outside the five lines"""
    L=sysm['lines']; gap=(L[4]-L[0])/4; o=ink.copy()
    for y0,y1 in ((int(L[0]-4*gap),int(L[0]-gap/2)),(int(L[4]+gap/2),bottom)):
        z=ink[y0:y1]; run=cv2.morphologyEx(z,cv2.MORPH_OPEN,np.ones((1,int(gap*1.2)),np.uint8))
        for x in np.flatnonzero(run.any(0)):
            for y in np.flatnonzero(run[:,x]):
                a=e=y
                while a>0 and z[a-1,x]: a-=1
                while e<len(z)-1 and z[e+1,x]: e+=1
                if e-a<gap*.22: o[y0+a:y0+e+1,x]=0
    return o

def parts(img,x0,y0,min_area,sysno,kind,line=None):
    n,l,s,_=cv2.connectedComponentsWithStats(img,connectivity=8); r=[]
    if kind=='tab':                                       # a digit cut in two by its string: join two low pieces, one above the other
        low=[i for i in range(1,n) if s[i,4]>=min_area and 25<s[i,3]<len(img)*.7]
        for a in low:
            for b in low:
                if a<b and abs(s[a,0]+s[a,2]/2-s[b,0]-s[b,2]/2)<12 and s[a,2]<60: l[l==b]=a; x,y=np.minimum(s[a,:2],s[b,:2]); e=np.maximum(s[a,:2]+s[a,2:4],s[b,:2]+s[b,2:4]); s[a]=[x,y,*(e-[x,y]),s[a,4]+s[b,4]]; s[b,4]=0
    for i in range(1,n):
        x,y,w,h,a=s[i]
        if a>=min_area: r.append(dict(sys=sysno,kind=kind,line=line,x=x+x0,y=y+y0,w=w,h=h,cx=x+x0+w/2,cy=y+y0+h/2,img=(l[y:y+h,x:x+w]==i).astype(np.uint8)))
    return r

def overlap(a,b):
    """best intersection / union while sliding b a few pixels over a"""
    A,B=a['img'],b['img']
    if max(A.shape[0],B.shape[0])>1.35*min(A.shape[0],B.shape[0])+4 or max(A.shape[1],B.shape[1])>1.35*min(A.shape[1],B.shape[1])+4: return 0
    H=max(A.shape[0],B.shape[0])+8; W=max(A.shape[1],B.shape[1])+8
    P=np.zeros((H,W),np.float32); y,x=(H-A.shape[0])//2,(W-A.shape[1])//2; P[y:y+A.shape[0],x:x+A.shape[1]]=A
    m=cv2.matchTemplate(P,B.astype(np.float32),cv2.TM_CCORR).max()
    return m/(A.sum()+B.sum()-m)

def whole(ink,geo,s):
    """whole digits in one TAB: a digit is about as tall as the space between two strings"""
    T=s['lines'][5:]; g=(T[5]-T[0])/5; top=int(T[0]-g); n,l,st,_=cv2.connectedComponentsWithStats(ink[top:int(T[5]+g),geo['left']+20:],connectivity=8)
    one=[i for i in range(1,n) if .75*g<st[i,3]<1.25*g and st[i,2]<1.2*g]; mid=np.array([st[i,1]+st[i,3]/2+top for i in one])
    return l,st,one,mid,[y-min(T,key=lambda t:abs(t-y)) for y in mid],[st[i,3]/g for i in one]

def cut(ink,geo):
    digits=[];staff=[]; ONE=PAGE.get('staff_only'); W=[] if ONE else [whole(ink,geo,s) for s in geo['systems']]; hs=sum((w[5] for w in W),[])
    tall=len(hs)>8 and (np.median(hs)>.97 or len(hs)<25)      # digits as tall as the space between strings: no gap to cut along (nor to be found with only a few digits), so whole digits go to their string
    if tall: shift=int(round(np.median(sum((w[4] for w in W),[]))))
    for q,s in enumerate(geo['systems']):
        L=s['lines']; gap=(L[4]-L[0])/4; left=geo['left']
        if ONE:
            clean=strip_ledgers(ink,s,int(L[5])); top=max(0,int(L[0]-(PAGE['vectorize'].get('above') or 4.2*gap))); staff+=parts(clean[top:int(L[5]),left-10:],left-10,top,60,q,'staff'); continue
        T=L[5:]; g=(T[5]-T[0])/5
        # TAB: digits sit slightly below their string; find that shift from the page itself
        rows=ink[int(T[0]-g):int(T[5]+g),left+20:].sum(1); of=np.arange(-14,15)
        prof=[sum(rows[int(g+k*g+g/2+o)-3:int(g+k*g+g/2+o)+4].sum() for k in range(-1,6) if g+k*g+g/2+o-3>=0) for o in of]
        best=of[np.flatnonzero(np.array(prof)==min(prof))]; off=int(np.median(best))
        if tall: off=shift; l,st,one,mid,*_=W[q]; top=int(T[0]-g); area=ink[top:int(T[5]+g),left+20:]
        for k,y in enumerate(T):
            a=int(y-g/2+off); b=int(y+g/2+off)
            if tall:
                own=[i for i,m in zip(one,mid) if abs(m-y-off)<g/2]; rest=np.where(np.isin(l,one),0,area)[a-top:b-top]
                for i in own: x_,y_,w_,h_=st[i,:4]; digits+=parts((l[y_:y_+h_,x_:x_+w_]==i).astype(np.uint8),left+20+x_,top+y_,250,q,'tab',k+1)
                digits+=parts(rest,left+20,a,250,q,'tab',k+1)
            else: digits+=parts(ink[a:b,left+20:],left+20,a,250,q,'tab',k+1)
        bottom=int(T[0]-g*.6); clean=strip_ledgers(ink,s,bottom); top=max(0,int(L[0]-(PAGE['vectorize'].get('above') or 4.2*gap)))
        staff+=parts(clean[top:bottom,left+4:],left+4,top,60,q,'staff')
    return digits,staff

def piles(items):
    n=len(items); D=[]
    for i in range(n):
        for j in range(i+1,n): D.append(1-overlap(items[i],items[j]))
    c=fcluster(linkage(D,'average'),1-SAME,'distance') if n>1 else np.ones(n,int)
    g=[[it for it,k in zip(items,c) if k==v] for v in set(c)]
    return sorted(g,key=len,reverse=True)

def mean(pile):
    H=max(p['img'].shape[0] for p in pile)+8;W=max(p['img'].shape[1] for p in pile)+8; S=np.zeros((H,W),np.float32)
    P0=None
    for p in pile:
        A=p['img'].astype(np.float32)
        if P0 is None: y,x=(H-A.shape[0])//2,(W-A.shape[1])//2; 
        else: y,x=np.unravel_index(cv2.matchTemplate(P0,A,cv2.TM_CCORR).argmax(),(H-A.shape[0]+1,W-A.shape[1]+1))
        S[y:y+A.shape[0],x:x+A.shape[1]]+=A
        P0=S/S.max()
    return S/len(pile)

def named(all_piles):
    """names.json: [[area, name, x, y], ...]; a pile is named by any one symbol in it; with several names it is parted, each symbol going to the most similar named one"""
    f=SRC/'names.json'; N=json.loads(f.read_text()) if f.exists() else []
    for kind,ps in all_piles.items():
        for p in ps[:]:
            ex=[(n,i) for k,n,x,y in N if k==kind for i in p if abs(i['cx']-x)<12 and abs(i['cy']-y)<12]; hit={n for n,_ in ex}
            for i in p: i['name']=max(ex,key=lambda e:2 if e[1] is i else overlap(i,e[1]))[0] if ex else None
            if len(hit)>1: k=next(k for k,o in enumerate(ps) if o is p); ps[k:k+1]=sorted((g for g in ([i for i in p if i['name']==n] for n in sorted(hit)) if g),key=len,reverse=True)

def loose(ink,ps):
    """a dot stands alone: a scrap with ink going on to its left and right is a piece of a slur; one far smaller than the other dots is a crumb; one that goes on below is the tip of an arrow"""
    usual=np.median([i['img'].sum() for p in ps for i in p if i['name']=='dot'] or [0])
    for p in ps[:]:
        bad=[i for i in p if i['name']=='dot' and (i['img'].sum()<usual*.45 or all(ink[i['y']:i['y']+i['h'],c-1:c+2].any() for c in(i['x']-6,i['x']+i['w']+5)) or ink[i['y']+i['h']:i['y']+i['h']+3,i['x']:i['x']+i['w']].mean()>.6)]
        if not bad: continue
        for i in bad: i['name']=None
        good=[i for i in p if not any(i is b for b in bad)]; k=next(k for k,o in enumerate(ps) if o is p); ps[k:k+1]=[g for g in(good,bad) if g]

def by_notes(ps,geo):
    """a page read by hand (page.json by_hand): the notes say which digit stands where. Every digit gets its average look from those places, every number on the TAB the name of the look it is closest to; one that looks like another digit than noted is reported"""
    px=geo['px']; want={}; all_=[i for p in ps for i in p]
    for b in BARS:
        for x,t in zip(b['x'],b['tab']):
            for k,s,f,at in(re.fullmatch(NOTE,q).groups() for q in t.split()):
                if k not in('x','d') and len(f)==1: want.setdefault((b['row'],int(s)),[]).append((x,f))
    for i in all_:
        x,f=min(want.get((i['sys'],i.get('line')),[]),key=lambda w:abs(w[0]-i['cx']/px-12),default=(-99,None)); T=geo['systems'][i['sys']]['lines'][5:]; i['want']=f if abs(x-i['cx']/px-12)<9 and i['h']>T[1]-T[0] else None      # a digit is taller than its row
    look={}; tight=lambda p:(m:=(mean(p)>.5).astype(np.uint8))[np.ix_(m.any(1),m.any(0))]
    for f in sorted({i['want'] for i in all_ if i['want']}):
        g=[i for i in all_ if i['want']==f]; big=[i for i in max(ps,key=lambda p:sum(i['want']==f for i in p)**2/max(1,sum(i['want'] is not None for i in p))) if i['want']==f]      # the pile that is mostly this number shows it: a stroke stands in the places of many
        look[f]=[dict(img=tight(big))]
        for _ in(0,1):
            good=[i for i in g if overlap(i,look[f][0])>.7]
            if good: look[f]=[dict(img=tight(good))]
    out=[]
    for p in ps:
        for i in p:
            v=sorted(((overlap(i,m),f) for f,(m,) in look.items()),reverse=True); best=v[0]; sure=best[0]>.72 and (len(v)<2 or best[0]-v[1][0]>.06)
            if i['name'] in('(',')') and not(sure and i['want']==best[1]): continue
            i['name']=best[1] if sure else None
            if sure and i['want'] and i['want']!=best[1]: print(f"  CHECK the TAB shows {best[1]}, the notes say {i['want']}: row {i['sys']+1} string {i['line']} x {i['cx']/px+12:.0f}")
        out+=[g for n in dict.fromkeys(i['name'] for i in p) if (g:=[i for i in p if i['name']==n])]
    ps[:]=sorted(out,key=len,reverse=True)

def harmonic(geo):
    """a page read by hand: is the head at (row, x) a harmonic? True / False from the notes, None where no note begins"""
    H=[(b['row'],x,t.split()) for b in BARS for x,t in zip(b['x'],b['tab'])] if PAGE.get('by_hand') and BARS else []
    def at(q,x,y=None):
        if y is not None and any(abs(x-u)<20 and abs(y-v)<20 for u,v in PAGE['vectorize'].get('diamonds',[])): return True      # told by hand
        d,t=min(((abs(u-x/geo['px']-12),t) for r,u,t in H if r==q),default=(99,[]))
        if y is not None and t and d<33 and not all(n[0] in 'nt' for n in t):      # harmonics above plain notes in one chord, side by side: the height tells
            L=geo['systems'][q]['lines']; high=64+(L[4]-y)/(L[4]-L[0])*8*12/7; pitch={k:[PAGE['open_strings'][int(s)-1]+(HARM.get(int(f),0)+up if k else int(f)+12) for g,s,f,_ in(re.fullmatch(NOTE,n).groups() for n in t) if g not in('x','d') and (g=='n')==k for up in((0,12) if k else (0,))] for k in(True,False)}      # a harmonic is written an octave up like the rest, or as it sounds
            if pitch[True] and pitch[False]: return min(abs(high-m) for m in pitch[True])<min(abs(high-m) for m in pitch[False])
        return None if d>14 or not t else all(n[0] in 'nt' for n in t)
    return at
def pointed(ink,x,y,gap):
    """how much more a head looks like a diamond than like an oval: above 0 the diamond, below -.1 surely the oval"""
    Y,X=np.mgrid[-50:51,-50:51]/gap; a,b=np.cos(.86),np.sin(.86); D=abs(X)+abs(Y)<.64; O=np.hypot((X*a+Y*b)/.49,(Y*a-X*b)/.66)<1; w=np.pad(ink,80)[int(y)+25:int(y)+136,int(x)+18:int(x)+143].astype(np.float32); r=[]
    for T in(D,O): o=(D|O)&~T; r.append(cv2.matchTemplate(w,(T/T.sum()-.5*o/o.sum()).astype(np.float32),cv2.TM_CCORR).max())
    return float(r[0]-r[1])
def tied(ink,q,x,y,L,D):
    """a head held over from a diamond at its height, earlier in the row"""
    gap=(L[4]-L[0])/4; y=L[4]-round((L[4]-y)/gap*2)*gap/2
    return any(d==q and u<x-gap and abs(y-v)<gap*.3 for d,u,v in D) and (f:=pointed(ink,x,y,gap))>-.1 and (f>.085 or any(d==q and gap*.3<abs(x-u)+abs(y-v) and abs(x-u)<gap*1.7 and abs(y-v)<gap*2.3 for d,u,v in D))

HOOP=.3
def shapes(ink,ps,geo):
    """told apart by form, not by likeness: a diamond among the heads has nothing at its corners; an open head in two pieces is one head"""
    size=[p for p in ps if p[0]['name']=='head']; told=harmonic(geo)
    if not size: return
    hh,hw=np.median([(i['h'],i['w']) for p in size for i in p],0)
    def part(p,bad):
        if not bad: return
        for i in bad: i['name']='diamond'
        good=[i for i in p if i['name']!='diamond']; k=next(k for k,o in enumerate(ps) if o is p); ps[k:k+1]=[g for g in(good,bad) if g]
    for p in size:
        bad=[]
        for i in p:
            m=i['img']; h,w=m.shape
            if told(i['sys'],i['cx'],i['cy']): bad.append(i); continue
            if h>hh*1.25 or w>hw*1.25 or h<hh*.85: continue
            r,c=np.nonzero(m); y,x=(r.min()+r.max())/2,np.median(c); q=lambda a,b:m[max(0,int(y+a*h)-2):int(y+a*h)+3,max(0,int(x+b*w)-2):int(x+b*w)+3].mean() if 0<=int(x+b*w)<w else 0
            if q(-.3,.34)<.2 and q(.3,-.34)<.2 and q(0,0)>.9: bad.append(i)
        part(p,bad)
    if PAGE.get('by_hand'):                                          # tied over from a diamond, below plain notes that begin here: the notes cannot tell
        D=[(i['sys'],i['cx'],i['cy']) for p in ps for i in p if i['name']=='diamond']
        for p in [p for p in ps if p[0]['name']=='head']:
            part(p,[i for i in p if any(q==i['sys'] and abs(i['cx']-x)<hw*.4 and 0<y-i['cy']<hh*2.6 for q,x,y in D) and any(q==i['sys'] and hw<i['cx']-x<hw*8 and abs(y-i['cy'])<hh*.3 for q,x,y in D)])
        for i in sorted((i for p in ps for i in p if i['name']=='head'),key=lambda i:i['cx']):
            L=geo['systems'][i['sys']]['lines']
            if tied(ink,i['sys'],i['cx'],i['cy'],L,D): D.append((i['sys'],i['cx'],i['cy'])); part(next(p for p in ps if any(j is i for j in p)),[i])
    bits=[i for p in ps for i in p if i['name'] is None and i['w']<hw*1.15 and i['h']<hh*1.2 and i['w']*i['h']>200]; new=[]
    for a in bits:
        for b in bits:
            if a is b or a['sys']!=b['sys'] or id(a) in new or id(b) in new: continue
            x,y=min(a['x'],b['x']),min(a['y'],b['y']); w,h=max(a['x']+a['w'],b['x']+b['w'])-x,max(a['y']+a['h'],b['y']+b['h'])-y
            both=(min(a['x']+a['w'],b['x']+b['w'])-max(a['x'],b['x'])>0) and min(a['y']+a['h'],b['y']+b['h'])-max(a['y'],b['y'])>.3*min(a['h'],b['h'])
            if not both or not(hw*.8<w<hw*1.2 and hh*.85<h<hh*1.25): continue
            m=np.zeros((h,w),a['img'].dtype)
            for o in(a,b): m[o['y']-y:o['y']-y+o['h'],o['x']-x:o['x']-x+o['w']]|=o['img']
            if m[h//2-4:h//2+5,w//2-4:w//2+5].mean()>.3 or not .3<m.mean()<.7: continue
            if min(m[:h//5,w//4:-(w//4)].mean(),m[-(h//5):,w//4:-(w//4)].mean())<HOOP: continue      # open above or below: two strokes of a letter
            if not on_ledgers(ink,geo,a['sys'],x+w/2,y+h/2): continue      # a finger letter
            new+=[id(a),id(b)]; ps.append([dict(a,x=x,y=y,w=w,h=h,cx=x+w/2,cy=y+h/2,img=m,name='half')])
    # an H whose bar lies under a staff line: two equal legs side by side
    model=[i for p in ps for i in p if i['name']=='H']
    if model:
        H,W=np.median([(i['h'],i['w']) for i in model],0); legs=[i for p in ps for i in p if i['name'] is None and i['w']<W*.45 and abs(i['h']-H)<H*.15]
        for a in legs:
            for b in legs:
                if a['sys']!=b['sys'] or a['x']>=b['x'] or id(a) in new or id(b) in new or abs(a['y']-b['y'])>5 or abs(a['h']-b['h'])>5: continue
                x,y=a['x'],min(a['y'],b['y']); w,h=b['x']+b['w']-x,max(a['y']+a['h'],b['y']+b['h'])-y
                if not W*.8<w<W*1.2: continue
                m=np.zeros((h,w),a['img'].dtype)
                for o in(a,b): m[o['y']-y:o['y']-y+o['h'],o['x']-x:o['x']-x+o['w']]|=o['img']
                new+=[id(a),id(b)]; ps.append([dict(a,x=x,y=y,w=w,h=h,cx=x+w/2,cy=y+h/2,img=m,name='H')])
    if new: ps[:]=[g for g in([i for i in p if id(i) not in new] for p in ps) if g]

CLEAR=('H','P','S','sharp','flat','half'); STUCK=.74; LEFT=.65       # shapes with holes and corners; a solid one is found in any blot

def take(i,own,x0,y0,name):
    """the part `own` of piece i as a symbol of its own"""
    r,c=np.nonzero(own); x,y=int(c.min()),int(r.min()); m=own[y:r.max()+1,x:c.max()+1]; h,w=m.shape
    return dict(i,x=x+x0,y=y+y0,w=w,h=h,cx=x+x0+w/2,cy=y+y0+h/2,img=m,name=name,cut=True)
def drop(ps,i):
    for p in ps: p[:]=[o for o in p if o is not i]

def small_heads(ink,ps,geo):
    """the head of a grace note that runs into its slur or flag: solid, so looked for in the photo, as a dark oval with light nearly all around"""
    g=cv2.imread(work('gray.png'),0); paper=np.percentile(g,80); dark=(g<paper*.6).astype(np.float32)
    def oval(gap,k): z=np.zeros((61,61),np.uint8); cv2.ellipse(z,((30,30),(gap*.68*k,gap*.5*k),-28),1,-1); return z
    for i in [i for p in ps for i in p if i['name'] is None]:
        L=geo['systems'][i['sys']]['lines']; gap=(L[4]-L[0])/4; x0,y0=i['x']-40,i['y']-40
        if min(x0,y0)<0: continue
        m=np.pad(i['img'],40); w=dark[y0:y0+m.shape[0],x0:x0+m.shape[1]]; m=m[:w.shape[0],:w.shape[1]]; mean_=lambda k:cv2.filter2D(w,-1,k.astype(np.float32)/k.sum())
        full=mean_(oval(gap,.85)); s=np.where((full>.93)&(m>0),full-mean_(oval(gap,1.75)-oval(gap,1.3)),0); y,x=np.unravel_index(s.argmax(),s.shape)
        if s[y,x]<.88: continue                          # stuck ones .90 and more, anything else on the first 18 pages .85 at most
        X,Y=x0+x,y0+y; a,b,c,d=(int(gap*k) for k in(.15,.9,.3,1.5)); line=lambda w:(w<paper*.75).mean(0).max()
        if max(line(g[Y-d:Y-c,X+a:X+b]),line(g[Y+c:Y+d,X-b:X-a]))<.4: continue      # no upright stem beside it: the ball of a rest
        def at(k): z=np.zeros((m.shape[0]+60,m.shape[1]+60),np.uint8); z[y:y+61,x:x+61]=oval(gap,k); return z[30:-30,30:-30]
        own=m&at(1.12); gone=m&at(1.3)&(1-own); rest=m&(1-own)&(1-gone); a,b=np.nonzero(gone); ink[a+y0,b+x0]=0; drop(ps,i)
        new=dict(take(i,own,x0,y0,'grace'),cx=float(X),cy=float(Y)); home=next((p for p in ps if p and p[0]['name']=='grace' and p[0]['h']<gap*1.3),None)
        ps.append([new]) if home is None else home.append(new)
        ps+=[[dict(o,name=None)] for o in parts(rest,x0,y0,60,i['sys'],'staff')]

def on_ledgers(ink,geo,q,x,y):
    """a head off the staff has ledger lines that reach out on both sides, at least one of them printed clearly"""
    L=geo['systems'][q]['lines']; gap=(L[4]-L[0])/4; far=[l for l in [L[0]-k*gap for k in range(1,7)]+[L[4]+k*gap for k in range(1,7)] if y-gap*.3<l<L[0] or L[4]<l<y+gap*.3]
    side=lambda l,a,b: ink[int(l-5):int(l+6),int(x+a*gap):int(x+b*gap)].any(0).mean()
    return not far or any(min(side(l,-.75,-.6),side(l,.6,.75))>.4 for l in far)

def unstick(ink,ps,geo):
    """a named symbol of this page that touches a slur (or another symbol) is taken out of the clump; what is left stays unnamed"""
    model={}
    for p in sorted(ps,key=len):
        if p[0]['name'] in CLEAR: m=(mean(p)>.5).astype(np.uint8); model[p[0]['name']]=(p,m[np.ix_(m.any(1),m.any(0))])
    for p in list(ps):                                  # named as a whole together with what it touches: much bigger than the others of its name
        for i in [i for i in p if i['name'] in model and i['img'].sum()>1.5*model[i['name']][1].sum()]: drop([p],i); ps.append([i]); i['was'],i['name']=i['name'],None
    todo=[i for p in ps for i in p if i['name'] is None]
    while todo:
        i=todo.pop(); A=np.pad(i['img'],6).astype(np.float32); best=(0,)
        for n,(_,m) in model.items():
            T=np.pad(m,2).astype(np.float32)
            if i['img'].sum()<m.sum()*1.02 or T.shape[0]>A.shape[0] or T.shape[1]>A.shape[1]: continue
            hit=cv2.matchTemplate(A,T,cv2.TM_CCORR); v=hit/(T.sum()+cv2.matchTemplate(A,np.ones_like(T),cv2.TM_CCORR)-hit); y,x=np.unravel_index(v.argmax(),v.shape); best=max(best,(float(v[y,x]),n,int(y),int(x)))
        if best[1:2]==('half',) and not on_ledgers(ink,geo,i['sys'],i['x']-4+best[3]+model['half'][1].shape[1]/2,i['y']-4+best[2]+model['half'][1].shape[0]/2): best=(0,)      # a finger letter up there
        if best[0]<STUCK: i['name']=i.pop('was',None); continue      # nothing better found: it keeps the name it had
        _,n,y,x=best; m=model[n][1]; near=np.zeros(A.shape,np.uint8); near[y+2:y+2+m.shape[0],x+2:x+2+m.shape[1]]=m; near=cv2.dilate(near,np.ones((3,3),np.uint8)); a=A.astype(np.uint8)
        own=a&near; gone=a&cv2.dilate(near,np.ones((7,7),np.uint8))&(1-near); rest=a&(1-near)&(1-gone); x0,y0=i['x']-6,i['y']-6
        if rest.sum()<60: gone[:]=0; rest[:]=0; own=a      # nothing hangs on it: the whole piece is the symbol
        r,c=np.nonzero(gone); ink[r+y0,c+x0]=0
        new=take(i,own,x0,y0,n); drop(ps,i)
        model[n][0].append(new); more=[dict(o,name=None) for o in parts(rest,x0,y0,60,i['sys'],'staff')]
        for o in more:                                  # two symbols on each other: what is left may be the other one
            v,n=max((overlap(o,dict(img=m)),n) for n,(_,m) in model.items())
            if v>=LEFT: o['name']=n; model[n][0].append(o)
            else: todo.append(o); ps.append([o])
    if not PAGE.get('by_hand') or any(' g' in ' '+t for b in BARS or [{'tab':[' g']}] for t in b['tab']): small_heads(ink,ps,geo)      # the notes say when there are no grace notes
    ps[:]=[p for p in ps if p]

def library(P):
    """keep the average look of every pile, so that other pages can be named by comparison; those that need no name are kept too, with an empty one"""
    L=[(k,'' if p[0]['name']=='ignore' else p[0]['name'] or '',(mean(p)>.5).astype(np.uint8)) for k,ps in P.items() for p in ps]; L=[l for l in L if l[2].any()]
    np.savez_compressed(work(f'library{os.getpid()}.npz'),names=np.array([f'{k}:{n}' for k,n,_ in L]),**{f'm{i}':m[np.ix_(m.any(1),m.any(0))] for i,(*_,m) in enumerate(L)}); os.replace(work(f'library{os.getpid()}.npz'),work('library.npz'))      # in one step: another page may be reading it

def sheet(all_piles,path):
    """picture of every pile: number, count, average look"""
    cells=[]
    for kind,ps in all_piles.items():
        for i,p in enumerate(ps):
            c=np.full((190,190,3),255,np.uint8); m=mean(p); f=min(1.3,130/m.shape[0],180/m.shape[1])
            m=cv2.resize(m,None,fx=f,fy=f,interpolation=cv2.INTER_AREA); c[45:45+m.shape[0],5:5+m.shape[1]]=(255-m*255)[:,:,None].astype(np.uint8)
            cv2.putText(c,f'{kind[0]}{i} n={len(p)}',(5,20),0,.6,(0,0,200),2); cv2.putText(c,str(p[0]['name'] or ('-' if p[0].get('leave') else '?')),(5,40),0,.55,(150,90,0),1); cv2.rectangle(c,(0,0),(189,189),(210,)*3,1); cells.append(c)
    while len(cells)%9: cells.append(np.full((190,190,3),255,np.uint8))
    cv2.imwrite(path,np.vstack([np.hstack(cells[i:i+9]) for i in range(0,len(cells),9)]))

def run():
    ink,geo=load(); d,s=cut(ink,geo); P=dict(tab=piles(d),staff=piles(s)); named(P); PAGE.get('by_hand') and P['tab'] and by_notes(P['tab'],geo); loose(ink,P['staff'])
    if PAGE['vectorize'].get('unstick'): unstick(ink,P['staff'],geo)
    shapes(ink,P['staff'],geo); library(P); sheet(P,work('piles.png')); return ink,geo,P
if __name__=='__main__':
    ink,geo,P=run()
    for kind,ps in P.items():
        print(kind,sum(map(len,ps)),'symbols in',len(ps),'piles')
        for i,p in enumerate(ps): print(f"  {kind[0]}{i} n={len(p)} {p[0]['name'] or '?'} size {p[0]['w']}x{p[0]['h']} at",[(p_['sys']+1,int(p_['cx']),int(p_['cy'])) for p_ in p[:4]])
