"""Second look for the page: every named symbol replaced by the average of its own pile. Writes restamp.json (paths)."""
import cv2,json,re,numpy as np,potrace
from page import PAGE,work
import symbols,slurs
from scipy.optimize import minimize
from vectorize import trace_all
from vote import Votes
ONE=PAGE.get('staff_only'); S=.2; UP=4                                    # drawing units per pixel; templates are traced enlarged for smooth edges
KEEP={'ignore','diamond2','arpeggio','natural','fermata'}; shapes=[]; arc=[]
ink,geo,P=symbols.run(); hidden=json.load(open(work('bars.json')))['hidden_heads']
hidden=[(q,x,next((Y for u,v,Y in PAGE['vectorize'].get('heights',[]) if abs(x-u)<20 and abs(y-v)<30),y)) for q,x,y in hidden]      # heights: [x, y, right y], where the paper bends and a head would be drawn a step off
rest=ink.copy(); view=np.zeros_like(ink)
def outline(m,anchor=None):
    """average look -> (mask, path relative to its centre, or to the anchor pixel)"""
    b=cv2.GaussianBlur(cv2.resize(m,None,fx=UP,fy=UP,interpolation=cv2.INTER_CUBIC),(0,0),UP*1.2)>.5
    n,l,s,_=cv2.connectedComponentsWithStats(b.astype(np.uint8)); b=(l>0)&(s[l,4]>UP*UP*40) if anchor else (l>0)&(s[l,4]>=.3*s[1:,4].max())      # a 5 cut in two by its string: both halves
    ys,xs=np.nonzero(b); cx,cy=(xs.min()+xs.max()+1)/2,(ys.min()+ys.max()+1)/2; out=[]
    if anchor: cx,cy=(anchor[0]+.5)*UP,(anchor[1]+.5)*UP
    for c in potrace.Bitmap(~b).trace(turdsize=UP*UP*12,alphamax=1.1,opttolerance=.6):
        pt=lambda q:((q.x-cx)/UP,(q.y-cy)/UP); out.append(('M',[pt(c.start_point)]))
        for g in c.segments: out.append(('L',[pt(g.c),pt(g.end_point)]) if g.is_corner else ('C',[pt(g.c1),pt(g.c2),pt(g.end_point)]))
        out.append(('Z',[]))
    if anchor: return cv2.resize(b.astype(np.uint8),m.shape[::-1],interpolation=cv2.INTER_AREA),out,anchor
    mask=b[ys.min():ys.max()+1,xs.min():xs.max()+1].astype(np.uint8)
    return cv2.resize(mask,None,fx=1/UP,fy=1/UP,interpolation=cv2.INTER_AREA),out
OVAL=[]
def oval(a,b,t,x=0,y=0):
    """path of an oval: half axes, turn, centre"""
    k=.5522847; R=np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]]); q=lambda *z:[tuple(np.array(p)*[a,b]@R+[x,y]) for p in z]
    return [('M',q((1,0))),('C',q((1,k),(k,1),(0,1))),('C',q((-k,1),(-1,k),(-1,0))),('C',q((-1,-k),(-k,-1),(0,-1))),('C',q((k,-1),(1,-k),(1,0))),('Z',[])]
def ellipse(m):
    """filled heads all lost a corner to a stem: fit a clean oval, ignoring what sticks out"""
    c=max(cv2.findContours((cv2.resize(m,None,fx=UP,fy=UP,interpolation=cv2.INTER_CUBIC)>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0].astype(np.float32)
    P=c
    for _ in range(12):
        (cx,cy),(A,B),t=cv2.fitEllipse(P); t=np.radians(t); u=(c-[cx,cy])@np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]); r=np.hypot(u[:,0]/A*2,u[:,1]/B*2)
        P=c[r<np.quantile(r,.75)].astype(np.float32)
    path=oval(A/2/UP,B/2/UP,t)
    n=int(max(A,B)/UP)+6; mask=np.zeros((n,n),np.uint8); cv2.ellipse(mask,((n/2-.5,n/2-.5),(A/UP,B/UP),float(np.degrees(t))),1,-1)
    OVAL[:]=[A/UP,B/UP,t] if not OVAL else OVAL; ys,xs=np.nonzero(mask); print(f'  oval head {A/UP:.0f}x{B/UP:.0f}'); return mask[ys.min():ys.max()+1,xs.min():xs.max()+1],path
def oval_ring(m,anchor,seen,head):
    """hollow head: an oval outside and one inside, fitted together to what the prints show; starts from the filled head"""
    Y,X=np.mgrid[:m.shape[0],:m.shape[1]].astype(float); A,B,t=head; w=seen*(cv2.dilate((m>.3).astype(np.uint8),np.ones((9,9),np.uint8))>0)
    def soft(v): cx,cy,a,b,r=v; u=(X-cx)*np.cos(r)+(Y-cy)*np.sin(r); z=(Y-cy)*np.cos(r)-(X-cx)*np.sin(r); return 1/(1+np.exp(np.clip((np.hypot(u/a,z/b)-1)*min(abs(a),abs(b)),-30,30)))
    miss=lambda v:float((w*abs(soft(v[:5])*(1-soft(v[5:]))-m)).sum()/(w*m).sum()); best=None
    for k in(.45,.6):
        v0=[*anchor,A/2,B/2,t,*anchor,A/2*k,B/2*.85,t]; r=minimize(miss,v0,method='Nelder-Mead',options=dict(maxiter=4000,maxfev=4000,initial_simplex=np.array([v0]+[[q+(d if i==j else 0) for j,q in enumerate(v0)] for i,d in enumerate([4,4,4,4,.15]*2)])))
        if best is None or r.fun<best.fun: best=r
    path=[]; mask=np.zeros(m.shape,np.uint8)
    for v,fill in((best.x[:5],1),(best.x[5:],0)):
        cx,cy,a,b,r=v; path+=oval(a,b,r,cx-anchor[0],cy-anchor[1]); mask[soft(v)>.5]=fill; print(f'  hollow head oval {2*abs(a):.0f}x{2*abs(b):.0f}')
    print(f'  hollow head misses {best.fun:.0%} of the visible ink'); return mask,path,anchor
def join(m,x):
    """a stroke crossing the stem was cut by it: reconnect the two halves along the stroke, and carry the flag up to the stem"""
    m=m.copy(); r=m[:,x+8].copy()
    for i in range(x,x+8): m[:,i]=np.maximum(m[:,i],r)
    b=(m>.5).astype(np.uint8); parts=lambda q:sum(v[4]>25 for v in cv2.connectedComponentsWithStats(q,connectivity=8)[2][1:]); best=(parts(b),0,b)
    if best[0]<2: return m
    for t in range(15,76,5):
        for L in(17,23,29):
            k=np.zeros((L,L),np.uint8); c=L//2; d=np.array([np.cos(np.radians(t)),-np.sin(np.radians(t))])*c; cv2.line(k,tuple(int(round(v)) for v in c-d),tuple(int(round(v)) for v in c+d),1,1)
            z=np.pad(b,L); z=cv2.morphologyEx(z,cv2.MORPH_CLOSE,k)[L:-L,L:-L]; q=b.copy(); q[:,x-12:x+13]|=z[:,x-12:x+13]; n=(parts(q),int(q.sum()-b.sum()),q)
            if n[:2]<best[:2] : best=n
    return np.maximum(m,best[2].astype(np.float32))
def place(o,x,y,flip=False):
    m,path=o[:2]; d=''
    if flip: m=m[::-1]; path=[(c,[(a,-b) for a,b in p]) for c,p in path]
    for c,pts in path: d+=c+' '.join(f'{a*S:.2f} {b*S:.2f}' for a,b in pts)
    a,b=int(round(y-m.shape[0]/2)),int(round(x-m.shape[1]/2))
    if len(o)>2: a,b=int(round(y))-(m.shape[0]-1-o[2][1] if flip else o[2][1]),int(round(x))-o[2][0]
    view[a:a+m.shape[0],b:b+m.shape[1]]|=m
    if d not in shapes: shapes.append(d)
    return shapes.index(d),round(float(x)*S,2),round(float(y)*S,2)         # each template is stored once, then only placed
def lift(i):
    """take one printed symbol out of what is left to trace"""
    rest[i['y']:i['y']+i['h'],i['x']:i['x']+i['w']]&=1-i['img']
def give_back(i,x,y,gap):
    """a slur that touched a head was taken out with it: put back the long thin part"""
    m=i['img'].copy(); cv2.ellipse(m,(int(round(x-i['x'])),int(round(y-i['y']))),(int(gap*.72),int(gap*.6)),-25,0,360,0,-1); n,l,s,_=cv2.connectedComponentsWithStats(m)
    for k in range(1,n):
        if s[k,2]>gap*.7 and s[k,3]<s[k,2] and s[k,4]>gap*4: rest[i['y']:i['y']+i['h'],i['x']:i['x']+i['w']]|=(l==k).astype(np.uint8)
def locate(i,m):
    """where the template fits best on one printed symbol"""
    A=np.pad(i['img'],14).astype(np.float32); t=m.astype(np.float32)
    H=max(A.shape[0],t.shape[0]); W=max(A.shape[1],t.shape[1]); B=np.zeros((H,W),np.float32); B[:A.shape[0],:A.shape[1]]=A
    c=cv2.matchTemplate(B,t,cv2.TM_CCORR); y,x=np.unravel_index(c.argmax(),c.shape)
    return i['x']-14+x+t.shape[1]/2,i['y']-14+y+t.shape[0]/2
def whole_flat(i):
    """the upright of a flat may have been lifted as a stem: take the sign as it was before that"""
    L=sysm[i['sys']]['lines']; u=i['y']+i['h']+12; t=int(u-12-(L[4]-L[0])/4*2.85); a,b=i['x']-8,i['x']+i['w']+2; w=votes.before[t:u,a:b]
    own=np.zeros_like(w); y,x=i['y']-t,8; k=max(0,-y); own[y+k:y+i['h'],x:x+i['w']]=i['img'][k:]; n,l,s,_=cv2.connectedComponentsWithStats(w)
    c=max(range(1,n),key=lambda c:(own&(l==c)).sum()); x,y,W,H=s[c,:4]; i.update(x=int(a+x),y=int(t+y),w=int(W),h=int(H),img=(l==c)[y:y+H,x:x+W].astype(np.uint8))
def trim(i):
    """cut off what is left of the string on both sides of a digit"""
    m=i['img']; a,b=0,m.shape[1]; thin=lambda c:0<(k:=np.flatnonzero(m[:,c])).size<=11 and k[-1]-k[0]<13
    while b-a>34 and thin(a): a+=1
    while b-a>34 and thin(b-1): b-=1
    return i if (a,b)==(0,m.shape[1]) or b-a<30 else {**i,'x':i['x']+a,'w':b-a,'img':m[:,a:b]}
votes=Votes(ink,geo); sym=[];lines=[]; sysm=geo['systems']; looks={}; groups={}; best={}; heads=[]; looks_of={}
least={n:min(i['h'] for p in P['staff'] for i in p if i['name']==n) for n in('rest','rest8') if any(p[0]['name']==n for p in P['staff'])}
for kind,ps in P.items():
    for p in ps:
        n=p[0]['name']
        if n is None or n in KEEP: continue
        size='small' if kind=='tab' and not(p[0]['name']=='5' and p[0]['h']>53 and trim(p[0])['w']>=40) and (p[0]['h']<58 or p[0]['h']<62 and p[0]['w']<40) else ''
        if n in least and p[0]['h']>least[n]*1.2: size='large'         # the rests between the strings are larger than those on the staff
        groups.setdefault((kind,n,size),[]).extend(p); best.setdefault((kind,n,size),p)     # piles come largest first
def fermata(p):
    """the bow of a fermata: all prints, upside-down ones turned, both halves alike"""
    down=lambda i:i['img'][:i['h']//3,i['w']//3:-(i['w']//3)].sum()<i['img'][-(i['h']//3):,i['w']//3:-(i['w']//3)].sum()
    up=[i['img'][::-1] if down(i) else i['img'] for i in p]; h,w=(int(np.median(v)) for v in zip(*(m.shape for m in up)))
    m=np.pad(np.mean([cv2.resize(m.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA) for m in up],0),6); return outline((m+m[:,::-1])/2),[down(i) for i in p]
groups=dict(sorted(groups.items(),key=lambda g:g[0][1]=='grace'))      # full heads first
def foot(i,gap):
    """the head of a grace note that was printed in one piece with its stem, flag and slash: a small copy of the full head"""
    h=int(gap*.95); m=i['img'][-h:]; o=small_head; x,y=locate(dict(img=m,x=i['x'],y=i['y']+i['h']-h),o[0]); return x,y
head=None; count=0; hoff=None; graces=[]; small_head=None
for (kind,n,size),p in groups.items():
    clean=[i for i in p if not i.get('cut')]; late=[i for i in p if i.get('cut')] if len(clean)>1 else []      # those cut out of a clump have ragged edges: placed, but the look comes from the others
    if late: p=clean; best[kind,n,size]=[i for i in best[kind,n,size] if not i.get('cut')] or clean
    if n=='grace':
        gaps=[(sysm[i['sys']]['lines'][4]-sysm[i['sys']]['lines'][0])/4 for i in p]; tall=[(i,g) for i,g in zip(p,gaps) if i['h']>1.3*g]
        if tall:
            A,B,t=OVAL; k=.52; path=oval(A/2*k,B/2*k,t); z=np.zeros((90,90),np.uint8); cv2.ellipse(z,((44.5,44.5),(A*k,B*k),float(np.degrees(t))),1,-1); ys,xs=np.nonzero(z); small_head=z[ys.min():ys.max()+1,xs.min():xs.max()+1],path
        for i,g in tall:
            x,y=foot(i,g); L=sysm[i['sys']]['lines']; y=L[4]-round((L[4]-y)/g*2)*g/2+hoff*k; m=np.zeros_like(rest); cv2.ellipse(m,((x,y),(A*k+6,B*k+6),float(np.degrees(t))),1,-1); rest&=1-m
            sym.append(place(small_head,x,y)); graces.append((i['sys'],x,y)); count+=1
        if tall: print(f'  head only of {len(tall)} whole grace notes')
        p=[i for i,g in zip(p,gaps) if i['h']<=1.3*g]
        if not p: continue
    if n=='flat':
        for i in p: whole_flat(i)
    o=ellipse(symbols.mean(p)) if n in('head','grace') else outline(symbols.mean(best[kind,n,size] if n in ('H','P') else [i for i in p if len(p)>3 or i['w']>.82*max(j['w'] for j in p)]))   # a damaged letter takes the look of the good ones; of two or three prints, one squeezed by the fold does not count
    if size=='small' and (kind,n,'') in groups:                               # grace-note number: the same digit, smaller; its own prints are too few to see past the string
        big=symbols.mean(groups[kind,n,'']); small=[i['h'] for (k_,_,z),g in groups.items() if k_=='tab' and z for i in g]
        o=outline(cv2.resize(big,None,fx=(f:=np.median(small)/np.median([i['h'] for i in groups[kind,n,'']])),fy=f,interpolation=cv2.INTER_AREA))
    if n=='5' and kind=='tab':                                       # the string runs along its strokes: cut off what sticks out, and a stroke broken by it in half of the prints still counts
        q=[trim(i) for i in p]; big=[i for i in q if i['h']>57] or q
        if not size: o=outline(np.minimum(1,symbols.mean(sorted(big,key=lambda i:-i['h']))*1.6))
        pos=[locate(i,o[0]) for i in q]
    else: pos=[locate(i,o[0]) for i in p]
    if (n in('half','whole','sharp','flat','H','P','clef') or kind=='staff' and re.fullmatch(r'f\d|common',n)) and len(p)>1:             # fill the cuts of one print from the others
        hh,ww=o[0].shape; box=(-(ww//2)-8,-(hh//2)-8,ww//2+8,hh//2+8); Q=[]
        for i,(x,y) in zip(p,pos):
            oth=ink.copy(); oth[i['y']:i['y']+i['h'],i['x']:i['x']+i['w']]&=1-i['img']; L=sysm[i['sys']]['lines']; gap=(L[4]-L[0])/4
            led=[L[4]+k*gap for k in range(1,6)] if n in('half','whole') else []
            for e in led: oth[int(e-6):int(e+7)]=0
            Q.append(votes.patch(x,y,box,oth,extra=led))
        m,sh,miss,dark=votes.merge(Q); pos=[(round(x)-a,round(y)-b) for (x,y),(a,b) in zip(pos,sh)]; o=oval_ring(m,(-box[0],-box[1]),votes.seen,OVAL) if n=='half' else outline(m,(-box[0],-box[1]))
        print(f'  {n}: prints disagree {np.mean(miss):.0%} (worst {max(miss):.0%}), hidden in all of them {dark:.0%}'); looks[n]=m
    if late:
        sx,sy=(0,0) if len(o)<3 else (o[2][0]-o[0].shape[1]/2,o[2][1]-o[0].shape[0]/2); p=p+late; pos=list(pos)+[(x+sx,y+sy) for x,y in(locate(i,o[0]) for i in late)]
    if n=='head': head=o
    looks_of[n]=o
    if kind=='tab':                                                  # same height above every string
        ref=[sysm[i['sys']]['lines'][4+i['line']] for i in p]; off=np.median([y-r for (_,y),r in zip(pos,ref)]); pos=[(x,r+off) for (x,_),r in zip(pos,ref)]
    elif n=='clef':                                                  # same place on every staff
        ref=[sysm[i['sys']]['lines'][3] for i in p]; print('  clef shifts',[(round(x),round(y-r)) for (x,y),r in zip(pos,ref)]); off=np.median([y-r for (_,y),r in zip(pos,ref)]); pos=[(np.median([u for u,_ in pos if abs(u-x)<150]),r+off) for (x,_),r in zip(pos,ref)]      # a row that starts further in keeps its own
    elif n in('head','half','grace'):                                # exactly on its line or space
        q=[]
        for (x,y),i in zip(pos,p):
            L=sysm[i['sys']]['lines']; g=(L[4]-L[0])/8; q.append((x,L[4]-round((L[4]-y)/g)*g))
        off=np.median([y-b for (_,y),(_,b) in zip(pos,q)]); pos=[(x,y+off) for x,y in q]
        if n=='head': hoff=off
        if n=='grace': graces+=[(i['sys'],x,y) for (x,y),i in zip(pos,p)]
        if n!='grace': heads+=[(i['sys'],x,y-off+(hoff if hoff is not None else off)) for (x,y),i in zip(pos,p)]
    for i,(x,y) in zip(p,pos):
        lift(i); sym.append(place(o,x,y)); count+=1
        if n in('head','half'): L=sysm[i['sys']]['lines']; give_back(i,x,y,(L[4]-L[0])/4)
    print(f'  {kind} {n} {size} x{len(p)}')
letters=PAGE['vectorize'].get('letters',[])      # letters that ran into each other or into a line: [row, letter, x, y], drawn with the look of the others
if 'diamond' not in looks_of and PAGE['vectorize'].get('diamonds'):      # none stands alone on this page
    g=(sysm[0]['lines'][4]-sysm[0]['lines'][0])/4; Y,X=np.mgrid[-50:51,-50:51]; looks_of['diamond']=outline((abs(X)/(g*.7)+abs(Y)/(g*.66)<1).astype(np.float32))
# damped notes on the staff: lines, a stem and the string through the middle leave only crumbs of them. Both strokes are black and all around them is white: nothing else on a page looks like that
def crosses():
    b=np.load(work('before.npy')).astype(bool).astype(np.float32); Y,X=np.mgrid[-40:41,-40:41]; F=lambda m,k:cv2.filter2D(m,-1,k.astype(np.float32),borderType=cv2.BORDER_CONSTANT)
    for q,s in enumerate(sysm):
        L=s['lines'][:5]; gap=(L[4]-L[0])/4; u,v=np.minimum(abs(X),abs(Y)),np.maximum(abs(X),abs(Y)); side=abs(X)>7; top=max(0,int(L[0]-gap*4)); w=b[top:int(L[4]+gap*5)]
        arm=(np.minimum(abs(X-Y),abs(X+Y))<gap*.07)&(v<gap*.38)&side; off=((u<gap*.16)&(v<gap*.5)&(v>gap*.27)|(abs(abs(X)-gap*.55)<4)&(abs(Y)<gap*.5))&side
        free=np.ones_like(w)
        for l in L: free[int(l-top)-6:int(l-top)+7]=0
        fit=F(w,arm)/arm.sum()-F(w*free,off)/np.maximum(1,F(free,off)); far=F(w,far_:=(np.hypot(abs(X)-gap*.5,abs(Y)-gap*.65)<gap*.06))/far_.sum(); mine=[]
        for x in {t['x'] for t in s['stems']}:
            for k in range(-6,15):
                y=L[0]+k*gap/2-top; a,c=int(y)-6,int(x)-9; z=fit[max(0,a):a+13,c:c+19]
                if z.size and z.max()>.55: i,j=np.unravel_index(z.argmax(),z.shape); mine.append((-z.max(),float(c+j),float(L[0]+k*gap/2),far[max(0,a)+i,c+j]>.8))
        kept=[]
        for c,x,y,big in sorted(mine):
            if any(abs(x-u)<gap*.7 and abs(y-v)<gap*.7 for u,v in kept) or c>-.8 and not any(abs(x-u)<gap*.25 and gap*.9<abs(y-v)<gap*1.1 for u,v in kept): continue      # those stacked close together share their corners
            kept.append((x,y)); yield q,'X' if big else 'x',x,y
if PAGE['vectorize'].get('crosses'):
    letters=list(letters)+(more:=list(crosses())); print(f'  crosses on the staff: {len(more)}, {sum(n=="X" for q,n,x,y in more)} of them large')
for n,wide,tall,thick in(('x',.47,.47,.1),('X',.8,1.02,.16)):
    if n in looks_of or not any(m==n for q,m,x,y in letters): continue
    g=(sysm[0]['lines'][4]-sysm[0]['lines'][0])/4; Y,X=np.mgrid[-70:71,-70:71]; looks_of[n]=outline(((np.minimum(abs(X-Y*wide/tall),abs(X+Y*wide/tall))<g*thick)&(abs(X)<g*(wide+(.06 if n=='X' else 0)))&(abs(Y)<g*tall)).astype(np.float32))
for q,n,x,y in letters:
    a,b=looks_of[n][0].shape; rest[int(y-a/2-8):int(y+a/2+8),int(x-b/2-6):int(x+b/2+6)]=0; sym.append(place(looks_of[n],x,y)); count+=1
def cross_stems():
    """from the beam to the last cross of a column; and what was drawn as a slur from the arm of one cross to that of the next is none"""
    before=np.load(work('before.npy'))>0; n=0
    for q,s in enumerate(sysm):
        gap=(s['lines'][4]-s['lines'][0])/4; mine=[(x,y) for g,_,x,y in more if g==q]
        for x in sorted({x for x,y in mine}):
            if any(x-gap*.3<u<x for u,_ in mine): continue
            col=[y for u,y in mine if 0<=u-x<gap*.3]; tops=[t for b in s['beams'] if b['a']-9<x<b['e']+9 and min(col)-gap*6<(t:=np.interp(x,[b['a'],b['e']],[b['ya'],b['ye']]))<min(col)-gap*.4]
            if not tops: continue
            t,e=min(tops),max(col); v=[v for v in s['stems'] if abs(v['x']-x)<12 and v['t']<e and v['u']>t]; x=float(np.median([w['x'] for w in v] or [x]))
            if any(w['t']<t+gap*1.2 and w['u']>e-gap*.6 for w in v) or before[int(t):int(e),int(x-6):int(x+7)].any(1).mean()<.6: continue
            rest[int(t):int(e),int(x-9):int(x+10)]=0; lines.append(f'M{(x-3.5)*S:.2f} {t*S:.2f}H{(x+3.5)*S:.2f}V{e*S:.2f}H{(x-3.5)*S:.2f}Z'); view[int(t):int(e),int(x-3):int(x+4)]=1; n+=1
        for x,y in mine:
            for u,v in mine:
                if not(abs(y-v)<2 and gap<u-x<gap*3.5): continue
                w=rest[int(y-gap*.9):int(y+gap*.9),int(x):int(u)]; k,l,st,_=cv2.connectedComponentsWithStats(w)
                for i in range(1,k):
                    p,e=st[i,0],u-x-st[i,0]-st[i,2]; piece=st[i,3]<gap*.3 and gap*.3<min(p,e)<gap*.75      # or what a staff line left of it
                    if max(p,e)<gap*.75 and st[i,3]<gap*.7 or piece: w[l==i]=0; print(f'  no slur between two crosses {x:.0f}-{u:.0f}, y {y:.0f}')
    print('  stems of crosses drawn on:',n)
if PAGE['vectorize'].get('crosses'): cross_stems()
bows=[i for ps in P['staff'] for i in ps if i['name']=='fermata']; nats=[i for ps in P['staff'] for i in ps if i['name']=='natural']
if bows:
    o,turned=fermata(bows)
    for i,f in zip(bows,turned): lift(i); sym.append(place(o,i['cx'],i['cy'],f)); count+=1
told=symbols.harmonic(geo); diamonds=[(i['sys'],i['cx'],i['cy']) for ps in P['staff'] for i in ps if i['name']=='diamond']
# several heads of a chord run into one blob: one that was not told apart is as black as the others, and white around it where no neighbour is
def lost_heads():
    before=np.pad(np.load(work('before.npy'))>0,80); a0,b0=head[0].shape; pad=lambda m:np.pad(m,((80-a0//2,81-a0+a0//2),(80-b0//2,81-b0+b0//2)))>0
    o=pad(head[0]); core=cv2.erode(o.astype(np.uint8),np.ones((9,9),np.uint8))>0; near=cv2.dilate(o.astype(np.uint8),np.ones((9,9),np.uint8))>0; ring=(cv2.dilate(o.astype(np.uint8),np.ones((23,23),np.uint8))>0)&~near
    known=[(q,x,y) for q,x,y in heads]+list(hidden)+diamonds; yy,xx=np.mgrid[-80:81,-80:81]
    for q,s in enumerate(sysm):
        L=s['lines']; gap=(L[4]-L[0])/4; mine=[(x,y) for g,x,y in known if g==q]; stems=[v['x'] for v in s['stems']]; found=[]
        for u,v in list(mine):
            for k in range(-4,5):
                y=L[4]-round((L[4]-v)/(gap/2)+k)*gap/2+hoff
                for x in range(int(u-gap*1.35),int(u+gap*1.35)+1,3):
                    if any(abs(a-x)<gap*.75 and abs(b-y)<gap*.4 for a,b in mine): continue
                    if all(any(abs(a-x)<gap*.5 and gap*.3<k*(b-y)<gap*.75 for a,b in mine) for k in(1,-1)): continue      # only where two neighbours meet
                    w=before[int(y):int(y)+161,int(x):int(x)+161]
                    if w.shape!=o.shape or w[core].mean()<.955: continue
                    free=ring&(np.min([abs(yy+y-l) for l in L[:5]],0)>6)
                    for a,b in mine:
                        if abs(a-x)<gap*2.4 and abs(b-y)<gap*2.4: free&=~(np.roll(near,(int(round(b-y)),int(round(a-x))),(0,1)))
                    for a in stems: free&=abs(xx+x-a)>8
                    if free.sum()<ring.sum()*.12: continue
                    c=w[free].mean()
                    if c<.3: found.append((c+2*(1-w[core].mean()),x,y))
        for c,x,y in sorted(found):
            if any(abs(a-x)<gap*.75 and abs(b-y)<gap*.4 for a,b in mine): continue
            x=min([a for a,b in mine if abs(a-x)<14 and abs(b-y)<gap*4.5] or [x],key=lambda a:abs(a-x))      # heads on one side of a stem are in line
            mine.append((x,y)); print(f'  one more head, system {q+1}: {x:.0f},{y:.0f} ({c:.0%})'); yield q,float(x),float(y)
if PAGE['vectorize'].get('unstick') and head: hidden+=list(lost_heads())
# heads inside clumps: clear a rim around the head, but keep what a flag or slur needs to stay attached
ties=[]
# staff without TAB: digits and hollow heads lie on the lines and lose more when those are taken out. What no pile knew is held against the photo itself, away from the lines: black where the template is, white in and around it
def compare():
    g0=cv2.imread(work('gray.png'),0); dark=(g0<np.percentile(g0,80)*.62).astype(np.float32); free=np.ones_like(dark); free[-1:]=0
    for q,s in enumerate(sysm):
        L=s['lines']; g=(L[4]-L[0])/4
        for k in range(-5,11): Y=int(L[0]+k*g); free[Y-6:Y+7]=0 if 0<=k<5 else free[Y-6:Y+7]
        for v in s['stems']: free[int(v['t']):int(v['u']),int(v['x'])-7:int(v['x'])+8]=0
    def score(m,x,y):
        m=np.pad(m,9).astype(np.uint8); core=cv2.erode(m,np.ones((5,5),np.uint8)); core=core if core.sum()>m.sum()*.2 else m; white=(cv2.dilate(m,np.ones((7,7),np.uint8))==0)&(cv2.dilate(m,np.ones((19,19),np.uint8))>0)
        a,b=int(round(y-m.shape[0]/2)),int(round(x-m.shape[1]/2)); w=(slice(a,a+m.shape[0]),slice(b,b+m.shape[1])); d,f=dark[w],free[w]
        if d.shape!=m.shape or (f*core).sum()<core.sum()*.35: return 0,0
        return float((d*f*core).sum()/(f*core).sum()),1-float((d*f*white).sum()/max(1,(f*white).sum()))
    return score
def core_of(o): m=np.uint8(o[0]>.5); ys,xs=np.nonzero(m); return m[ys.min():ys.max()+1,xs.min():xs.max()+1],((xs.min()+xs.max()+1)/2-(o[2][0]+.5 if len(o)>2 else m.shape[1]/2),(ys.min()+ys.max()+1)/2-(o[2][1]+.5 if len(o)>2 else m.shape[0]/2))
def wipe(m,x,y,rim=13):
    m=np.pad(m,14).astype(np.uint8); a,b=int(round(y-m.shape[0]/2)),int(round(x-m.shape[1]/2)); z=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8)); rest[a:a+m.shape[0],b:b+m.shape[1]]&=1-cv2.dilate(z,np.ones((rim,rim),np.uint8))
def lost_hollow():
    global count
    score=compare(); known=[(q,x,y,'half') for q,x,y in heads]+[(i['sys'],i['cx'],i['cy'],'whole') for ps in P['staff'] for i in ps if i['name']=='whole']
    for n in('half','whole'):
        if n not in looks_of: continue
        m,(dx,dy)=core_of(looks_of[n]); fine=[]
        for q,u,v,w in known:
            L=sysm[q]['lines']; g=(L[4]-L[0])/4
            if w!=n: continue
            for k in range(-9,10):
                y=L[4]-round((L[4]-v)/(g/2)+k)*g/2+(hoff or 0)
                for x in range(int(u-g*1.4),int(u+g*1.4)+1,3):
                    if any(a==q and abs(b-x)<g*.7 and abs(c-y)<g*.4 for a,b,c,_ in known): continue
                    a,b=score(m,x+dx,y+dy)
                    if a>.8 and b>.62: fine.append((a+b,q,x,y))
        for c,q,x,y in sorted(fine,reverse=True):
            g=(sysm[q]['lines'][4]-sysm[q]['lines'][0])/4
            if any(a==q and abs(b-x)<g*.75 and abs(d-y)<g*.75 and (abs(b-x)<g*.7 and abs(d-y)<g*.4 or np.hypot(b-x,d-y)<g*.8) for a,b,d,_ in known): continue
            known.append((q,x,y,n)); wipe(m,x+dx,y+dy); sym.append(place(looks_of[n],x,y)); count+=1; print(f'  one more {n}, system {q+1}: {x:.0f},{y:.0f} ({c/2:.0%})')
            if n=='half': heads.append((q,float(x),float(y)))
def lost_digits():
    global count
    score=compare(); g=(sysm[0]['lines'][4]-sysm[0]['lines'][0])/4; digits={n:(core_of(o),o) for n,o in looks_of.items() if re.fullmatch(r'f[02-9]',n)}      # not the 1: an i or a scrap of a stem looks like it
    seen=[]
    for x,y,w,h,a in cv2.connectedComponentsWithStats(cv2.morphologyEx(rest,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8)))[2][1:]:
        if not(g*.2<w<g*1.1 and g*.45<h<g*1.35): continue
        best=(0,)
        for n,((m,(dx,dy)),o) in digits.items():
            for v in range(int(y+h/2-g*.3),int(y+h/2+g*.3),3):
                for u in range(int(x+w/2-g*.25),int(x+w/2+g*.25),3):
                    a,b=score(m,u,v); best=max(best,(min(a,b)+(a+b)/9,n,u,v))
        if best[0]<1.1: continue
        c,n,u,v=best; (m,(dx,dy)),o=digits[n]
        if any(abs(u-a)<g*.4 and abs(v-b)<g*.5 for a,b in seen): continue
        seen.append((u,v)); wipe(m,u,v); sym.append(place(o,u-dx,v-dy)); count+=1; print(f'  one more {n}: {u},{v} ({c:.2f})')
def rings():
    """string numbers in a circle: the circle is drawn as one, the number stays"""
    global count
    score=compare(); g=(sysm[0]['lines'][4]-sysm[0]['lines'][0])/4; got=[]
    def ring(R,t): n=int(R)+3; Y,X=np.mgrid[-n:n+1,-n:n+1]; d=np.hypot(X,Y); return np.uint8(abs(d-R)<t/2)
    for x,y,w,h,a in cv2.connectedComponentsWithStats(cv2.morphologyEx(rest,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8)))[2][1:]:
        if not(g*.9<w<g*2 and g*.5<h<g*2): continue
        best=max((min(score(ring(R,5),u,v)),R,u,v) for R in range(int(g*.52),int(g*.75),2) for v in range(int(y+h/2-g*.45),int(y+h/2+g*.45),3) for u in range(int(x+w/2-g*.25),int(x+w/2+g*.25),3))
        _,R,u,v=best; m=ring(R,5); Y,X=np.mgrid[-(m.shape[0]//2):m.shape[0]//2+1,-(m.shape[1]//2):m.shape[1]//2+1]; part=(np.degrees(np.arctan2(Y,X))%360)//45
        if best[0]<.7 or min(score(m,u,v)[0] if (z:=m*(part==k)).sum()==0 else score(z,u,v)[0] or 1 for k in range(8))<.6: continue      # closed all around: not a C
        if any(np.hypot(u-a,v-b)<g for _,a,b in heads) or not any(s['lines'][0]-g*4<v<s['lines'][4]+g*4.2 for s in sysm): continue
        got.append(best)
    if not got: return
    R=float(np.median([b[1] for b in got])); k=lambda r:[('M',[(r,0)]),*[('C',[(r*a,r*b) for a,b in z]) for z in(((1,.5523),(.5523,1),(0,1)),((-.5523,1),(-1,.5523),(-1,0)),((-1,-.5523),(-.5523,-1),(0,-1)),((.5523,-1),(1,-.5523),(1,0)))],('Z',[])]
    back=lambda r:[('M',[(r,0)]),*[('C',[(r*a,-r*b) for a,b in z]) for z in(((1,.5523),(.5523,1),(0,1)),((-.5523,1),(-1,.5523),(-1,0)),((-1,-.5523),(-.5523,-1),(0,-1)),((.5523,-1),(1,-.5523),(1,0)))],('Z',[])]
    o=(ring(R,6),k(R+3)+back(R-3))
    for c,_,u,v in got: m=np.pad(ring(R,16),12); a,b=v-m.shape[0]//2,u-m.shape[1]//2; rest[a:a+m.shape[0],b:b+m.shape[1]]&=1-m; sym.append(place(o,u,v)); count+=1
    print(f'  {len(got)} circles drawn, radius {R:.0f}')
if ONE: lost_hollow(); lost_digits(); rings()
for _ in range(3) if PAGE.get('by_hand') or PAGE.get('staff_only') else ():                    # each one found helps its neighbours
    ties+=[(q,x,y) for q,x,y in map(tuple,hidden) if (q,x,y) not in ties and (told(q,x,y) or symbols.tied(ink,q,x,y,sysm[q]['lines'],diamonds+ties))]
for q,x,y in hidden:
    dia=(q,x,y) in ties
    L=sysm[q]['lines']; g=(L[4]-L[0])/8; y=L[4]-round((L[4]-y)/g)*g+hoff; m=head[0]; r=np.zeros_like(rest)
    a,b=int(round(y-m.shape[0]/2)),int(round(x-m.shape[1]/2)); r[a:a+m.shape[0],b:b+m.shape[1]]=m
    w=(slice(a-60,a+m.shape[0]+60),slice(b-60,b+m.shape[1]+60)); rim=cv2.dilate(r[w],np.ones((25,25),np.uint8)); z=rest[w].copy(); out=z&(1-rim)
    n_,l,s,_=cv2.connectedComponentsWithStats(out); far=np.isin(l,[i for i in range(1,n_) if s[i,4]>60]).astype(np.uint8)
    rest[w]=far|(z&rim&cv2.dilate(far,np.ones((27,27),np.uint8))&(1-cv2.erode(r[w],np.ones((5,5),np.uint8)))) if far.any() else out
    dia=dia or told(q,x,y) or told(q,x,y) is None and any(d==q and abs(x-u)<g*1.6 and abs(y-v)<g*4.2 for d,u,v in diamonds)
    dia=dia or any(d==q and abs(x-u)<g*1.2 and abs(y-v)<g*4.2 for d,u,v in diamonds) and any(d==q and g*3<x-u<g*20 and abs(y-v)<g*.8 for d,u,v in diamonds)      # tied over from a diamond, below plain notes that begin here
    if dia: diamonds.append((q,x,y))
    sym.append(place(looks_of['diamond'] if dia and 'diamond' in looks_of else head,x,y)); heads.append((q,x,y)); count+=1
# three diamonds of a chord touch each other: one that was not told apart is as black in the middle as the others and has nothing at its corners
def lost_diamonds():
    Y,X=np.mgrid[-40:41,-40:41]; pad=np.pad(ink,60).astype(np.float32)
    for q,u,v in list(diamonds):
        gap=(sysm[q]['lines'][4]-sysm[q]['lines'][0])/4; D=abs(X)+abs(Y)<gap*.52; C=(abs(X)+abs(Y)>gap*.8)&(np.maximum(abs(X),abs(Y))<gap*.5); best=(.5,)
        for x,y in [(u+a,v+k*gap/2) for k in range(-7,8) for a in range(-int(gap*1.35),int(gap*1.35)+1,4)]:
            w=pad[int(y)+20:int(y)+101,int(x)+20:int(x)+101]
            if w.shape!=D.shape or w[D].mean()<.97 or any(g==q and (abs(a-x)<gap*.65 and abs(b-y)<gap*.45 or np.hypot(a-x,b-y)<gap*.72) for g,a,b in heads+diamonds): continue
            best=max(best,(float(w[D].mean()-w[C].mean())-abs(x-u)/gap*.01,x,y))
        if len(best)>1: yield q,*best[1:]
if (PAGE.get('by_hand') or PAGE.get('staff_only')) and 'diamond' in looks_of and PAGE['vectorize'].get('unstick'):
    for q,x,y in lost_diamonds():
        o=looks_of['diamond']; r=np.zeros_like(rest); h,w=o[0].shape; r[int(y-h/2):int(y-h/2)+h,int(x-w/2):int(x-w/2)+w]=o[0]; rest&=1-cv2.dilate(r,np.ones((15,15),np.uint8)); sym.append(place(o,x,y)); count+=1; diamonds.append((q,x,y)); print(f'  one more diamond, system {q+1}: {x:.0f},{y:.0f}')
    heads+=[(q,x,sysm[q]['lines'][4]-round((sysm[q]['lines'][4]-y)/(g:=(sysm[q]['lines'][4]-sysm[q]['lines'][0])/8))*g+hoff) for q,x,y in diamonds if not any(d==q and abs(x-a)<9 and abs(y-b)<18 for d,a,b in heads)]      # they need ledger lines and stems like any other
# ledger lines: straight, as many as each head needs, usual width of this page
old=[]; want=[]
for q,s in enumerate(sysm):
    L=s['lines']; T=L[5:]; bottom=int(T[0]-(T[5]-T[0])/5*.6); gap=(L[4]-L[0])/4; led=ink&(1-symbols.strip_ledgers(ink,s,bottom)); led[:int(L[0]-4*gap)]=0; led[bottom:]=0
    Y=np.arange(len(ink)); led[np.min([abs(Y-L[4]-k*gap) for k in(*range(-10,-4),*range(1,7))],0)>gap*(.36 if ONE else .16)]=0      # a flat stretch of a slur is as thin, but not where ledger lines are
    st=cv2.connectedComponentsWithStats(led)[2][1:]; old+=[w for x,y,w,h,a in st if w>gap*1.4]
    for sq,x,y in heads:
        if sq!=q: continue
        p=round((L[4]-y+hoff)/(gap/2)); ks=[k for k in range(1,6) if p<=-2*k]+[-4-k for k in range(1,6) if p>=8+2*k]
        want+=[(x,L[4]+k*gap) for k in ks]
        if ks: a,b=int(x-gap*1.3),int(x+gap*1.3); end=int(L[4]+ks[-1]*gap); r=slice(max(0,end-int(gap*.3)),int(L[2])) if ks[0]<0 else slice(int(L[2]),end+int(gap*.3)); rest[r,a:b]&=1-led[r,a:b]      # from the staff to its last one only: a harmonic above keeps its lines, a tie beyond stays whole
for q,n,x,y in letters:                                              # crosses drawn by hand below the staff
    L=sysm[q]['lines']; gap=(L[4]-L[0])/4; want+=[(x,L[4]+k*gap) for k in range(1,6) if n in('x','X') and y>L[4]+k*gap-gap*.3]
half=float(np.median(old))/2; got=[]
if half>gap*1.1: half=float(np.median([w for w in old if w<gap*2.2] or old))/2      # most of the long ones were something else, such as those of neighbouring heads run together
for x,Y in want:
    if any(abs(x-u)<gap*.4 and abs(Y-v)<2 for u,v in got): continue     # shared by a chord
    got.append((x,Y)); lines.append(f'M{(x-half)*S:.2f} {(Y-2)*S:.2f}H{(x+half)*S:.2f}V{(Y+3)*S:.2f}H{(x-half)*S:.2f}Z'); view[int(Y-2):int(Y+3),int(x-half):int(x+half)]=1
n_,l,s_,c_=cv2.connectedComponentsWithStats(rest)
for i in range(1,n_):                                                # a printed one that ran at a slant: drawn above, so its trace goes
    x,y,w,h=s_[i,:4]
    if gap*.8<w<half*2.2 and h<gap*.25 and any(abs(c_[i][0]-u)<gap*.3 and abs(c_[i][1]-v)<gap*(.45 if ONE else .2) for u,v in got): rest[l==i]=0
for q,x,y in graces:                                                 # a grace note's are shorter; only where the page shows one
    L=sysm[q]['lines']; gap=(L[4]-L[0])/4; a,b=int(x-gap*.5),int(x+gap*.5)
    for Y in [L[0]-k*gap for k in range(1,6) if y<L[0]-k*gap+gap*.3]+[L[4]+k*gap for k in range(1,6) if y>L[4]+k*gap-gap*.3]:
        if any(u-half<x<u+half and abs(Y-v)<3 for u,v in got) or ink[int(Y-5):int(Y+6),a:b].any(0).mean()<.8: continue
        rest[int(Y-4):int(Y+5),a-6:int(x)]=0; lines.append(f'M{a*S:.2f} {(Y-2)*S:.2f}H{b*S:.2f}V{(Y+3)*S:.2f}H{a*S:.2f}Z'); view[int(Y-2):int(Y+3),a:b]=1; print(f'  ledger line of a grace note {x:.0f},{Y:.0f}')
# a stem runs on through its chord as far as the last head: straight, where the page is black all the way
def to_last_head():
    before=np.load(work('before.npy'))>0; n=0
    for q,s in enumerate(sysm):
        gap=(s['lines'][4]-s['lines'][0])/4
        for v in s['stems']:
            x=v['x']; on=[(X,Y) for g,X,Y in heads if g==q and .3*gap<abs(X-x)<.95*gap]; own=[X<x for X,Y in on if v['t']-gap*.5<Y<v['u']+gap*.5]
            if not own: continue
            up=np.mean(own)>.5; end=v['u'] if up else v['t']      # stem up: heads on its left, the last one below
            for X,Y in sorted(on,key=lambda h:h[1] if up else -h[1]):
                a,b=(end,Y-6) if up else (Y+6,end)
                if gap*.25<b-a<gap*4 and before[int(a):int(b),int(x-5):int(x+6)].any(1).mean()>.93: end=Y-6 if up else Y+6
            old=v['u'] if up else v['t']
            if end==old: continue
            a,b=(old-4,end) if up else (end,old+4); v['u' if up else 't']=float(end); n+=1; w=rest[int(a):int(b)+1,int(x-22):int(x+23)]
            for r in w:                                          # its crumbs; what crosses it stays
                e=np.flatnonzero(np.diff(np.r_[0,r,0])); [r.__setitem__(slice(i,j),0) for i,j in zip(e[::2],e[1::2]) if i>8 and j<len(r)-8]
            lines.append(f'M{(x-3.5)*S:.2f} {a*S:.2f}H{(x+3.5)*S:.2f}V{b*S:.2f}H{(x-3.5)*S:.2f}Z'); view[int(a):int(b),int(x-3):int(x+4)]=1
    if n: print(' ',n,'stems drawn on to the last head of their chord')
if PAGE['vectorize'].get('unstick'): to_last_head()
for x0,y0,x1,y1 in PAGE['vectorize'].get('wipe',[]): rest[y0:y1,x0:x1]=0      # traced scraps where the paper bends: heads, lines and stems there are drawn anyway
for x,y0,y1,*t in PAGE['vectorize'].get('stems',[]):             # too pale to be found; a fourth number: thicker, such as the last bar line
    t=(t or [7])[0]/2; rest[y0:y1,int(x-t-5):int(x+t+7)]=0; lines.append(f'M{(x-t)*S:.2f} {y0*S:.2f}H{(x+t)*S:.2f}V{y1*S:.2f}H{(x-t)*S:.2f}Z'); view[y0:y1,int(x-t+.5):int(x+t+.5)]=1
for x0,y0,x1,y1,t in PAGE['vectorize'].get('beams',[]):          # broken in the photo: upper edge from end to end, thickness. A slide too
    m=np.zeros_like(rest); cv2.fillPoly(m,[np.int32([[x0,y0],[x1,y1],[x1,y1+t],[x0,y0+t]])],1); rest&=1-cv2.dilate(m,np.ones((15,9),np.uint8)); view|=m; lines.append(f'M{x0*S:.2f} {y0*S:.2f}L{x1*S:.2f} {y1*S:.2f}V{(y1+t)*S:.2f}L{x0*S:.2f} {(y0+t)*S:.2f}Z')
# slurs and ties: smooth arcs
def dots_on(v,x,y,m):
    """dots that touch the slur v: round lumps beside the arc. A staff line leaves lumps too, but a dot stands between two lines and the photo is black all over it"""
    r=float(np.median([max(d['w'],d['h']) for d in dots]))/2; up,lo=slurs.edges(v,np.arange(x,x+m.shape[1],dtype=float)); Y=np.arange(y,y+m.shape[0])[:,None]; found=[]
    lumps=cv2.morphologyEx((m&((Y<up-1)|(Y>lo+1))).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(r*.8),)*2))
    for a,b,w,h,_ in cv2.connectedComponentsWithStats(lumps)[2][1:]:
        if not(1.3*r<w<2.6*r and .8*r<h<2.4*r and np.isfinite(up[a+w//2])): continue
        cx,cy=x+a+w/2,(y+b+r if y+b+h/2<up[a+w//2] else y+b+h-r)
        g=photo[int(cy-r*.8):int(cy+r*.8)+1,int(cx-r*.8):int(cx+r*.8)+1]; disc=np.hypot(*np.meshgrid(*(np.linspace(-1,1,q) for q in g.shape[::-1])))<=1
        if min(abs(l-cy) for s in sysm for l in s['lines'][:5])>=r*1.2 and (g[disc]<paper*.6).mean()>=.95: found.append((cx,cy))
    return found
def stuck_on(v,x,y,m):
    """a flag or a number that touches the slur v is no part of it: what reaches far from the arc stays"""
    a=np.zeros_like(m); u,b=(slurs.B.T@np.array(c) for c in slurs.control(v)); cv2.fillPoly(a,[np.round(np.vstack([u,b[::-1]])-[x,y]).astype(np.int32)],1)
    r=int(gap*.15); d=cv2.distanceTransform(1-a,cv2.DIST_L2,5); far=m&(d>r); n,l,s,_=cv2.connectedComponentsWithStats(far); keep=np.zeros_like(m)
    for k in range(1,n):
        if s[k,4]>gap*gap*.2 and d[l==k].max()>gap*.55: keep|=(l==k).astype(np.uint8)
    if keep.any(): print(f'  something hangs on the slur {v[0]:.0f}-{v[2]:.0f}, y {v[1]:.0f}: kept')
    return m&cv2.dilate(keep,np.ones((2*r+1,)*2,np.uint8))
dots=[i for ps in P['staff'] for i in ps if i['name']=='dot']
photo=cv2.imread(work('gray.png'),0); paper=np.percentile(photo,80)
arcs=slurs.fit(rest,ink,geo,heads,graces,[(x-half,x+half,Y) for x,Y in got],[(i['sys'],i['cx'],i['cy']) for ps in P['staff'] for i in ps if i['name'] in('S','H','P')]+[(q,x,y) for q,n,x,y in letters if n in('S','H','P')])
for v,x,y,m,thin in arcs:
    u,b=slurs.control(v); f=lambda p:f'{p[0]*S:.2f} {p[1]*S:.2f}'
    arc.append(f'M{f(u[0])}C{f(u[1])} {f(u[2])} {f(u[3])}L{f(b[3])}C{f(b[2])} {f(b[1])} {f(b[0])}Z')
    w=rest[y:y+m.shape[0],x:x+m.shape[1]]; kept=stuck_on(v,x,y,w&m&thin) if m is not thin else 0; w[:]&=1-(m&thin); w|=kept      # m is thin: a box to wipe, not a traced slur
    if dots and PAGE['vectorize'].get('unstick'):
        for cx,cy in dots_on(v,x,y,m&thin): sym.append(place(looks_of['dot'],cx,cy)); count+=1; print(f'  dot on a slur {cx:.0f},{cy:.0f}')
    P=np.vstack([slurs.B.T@np.array(u),(slurs.B.T@np.array(b))[::-1]]); cv2.fillPoly(view,[np.round(P).astype(np.int32)],1)
print(' ',len(arcs),'slurs redrawn')
# flags: hang from the end of a stem; all prints of a kind (up ones mirrored) help each other
found={}
for q,s in enumerate(sysm):
    L=s['lines']; gap=(L[4]-L[0])/4
    for v in s['stems']:
        if any(b['a']-8<=v['x']<=b['e']+8 and min(abs(e-np.interp(v['x'],[b['a'],b['e']],[b['ya'],b['ye']])) for e in(v['t'],v['u']))<b['t'] for b in s['beams']): continue
        if any(i['sys']==q and abs(i['cx']-v['x'])<gap*.6 and v['t']-gap<i['cy']<v['u']+gap for i in nats): continue      # side of a natural sign
        for end,up in((v['t'],True),(v['u'],False)):
            a,b=(end,end+gap*1.3) if up else (end-gap*1.3,end); x=v['x']
            if rest[int(a):int(b),int(x+6):int(x+gap*.75)].any(1).mean()<.6: continue
            if any(g==q and abs(x-h[0])<gap and abs(end-h[1])<gap*.75 for g,*h in graces): continue     # the end with the head
            if not any(h[0]==q and abs(x-h[1])<gap*1.1 and v['t']-gap*.8<h[2]<v['u']+gap*.8 for h in heads+graces): continue      # no head on it: the side of a box, a letter
            small=any(q==g and abs(x-u)<gap*.6 and abs((v['u'] if up else v['t'])-w)<gap*.7 for g,u,w in graces)
            found.setdefault('grace flag' if small else 'flag',[]).append((q,x,end,up,gap))
for n,F in found.items():
    odd=set()
    if len(F)>3:                                                     # something else beside a stem: two heads run together with their ties
        g=F[0][4]; box=(-int(g*.45),-int(g*.2),int(g*1.15),int(g*(1.75 if n=='grace flag' else 3.1))); E=[votes.patch(x,e,box,view*0,not up) for _,x,e,up,_ in F]
        e=votes.merge(E,9)[2]; mid=np.median(e); odd={i for i,v in enumerate(e) if v>.6 and v>1.6*mid}
        if n=='flag' and mid>.3:                                     # they should agree within a fifth: one stranger can spoil the look of all, find the one without which the others agree
            m,i=min((np.median(votes.merge(E[:i]+E[i+1:],9)[2]),i) for i in range(len(E)))
            if m<mid/2: odd={i}
        for i in odd: print(f'  not a {n}, left as traced: x {F[i][1]:.0f} y {F[i][2]:.0f}')
    F=[f for i,f in enumerate(F) if i not in odd]
    if not F: continue
    gap=F[0][4]; oth=cv2.dilate(view,np.ones((3,3),np.uint8))
    for wide in(1.15,1.5):      # a wider look when the flag runs out of the frame
        box=(-int(gap*.45),-int(gap*.2),int(gap*wide),int(gap*(1.75 if n=='grace flag' else 3.1))); m,sh,miss,dark=votes.merge([votes.patch(x,e,box,oth,not up) for _,x,e,up,_ in F],9)
        if not (m[:,-12:]>.5).any(): break
    print(f'  {n} x{len(F)}: prints disagree',' '.join(f'{v:.0%}' for v in miss),f', hidden in all {dark:.0%}'); looks[n]=m
    if 1<len(F)<4 and max(miss)>.3 or np.median(miss)>.5: print(f'  {n}: too different from each other, left as traced'); looks.pop(n); continue
    m=join(m,-box[0])
    o=outline(m,(-box[0],-box[1]))
    for (_,x,e,up,g),(a,b) in zip(F,sh):
        y=round(e)-b if up else round(e)+b; x_=int(x); y0,y1=(int(e-g*.4),int(e+box[3])) if up else (int(e-box[3]),int(e+g*.4)); w=rest[y0:y1,x_+box[0]-4:x_+box[2]+4]; w[:]=0
        sym.append(place(o,round(x)-a,y,not up)); count+=1
np.savez(work('looks.npz'),**looks)
# whatever is left (clef, slurs, flags, title) stays as traced; drop crumbs
n_,l,st,_=cv2.connectedComponentsWithStats(rest); n0,l0,s0,_=cv2.connectedComponentsWithStats(ink); lut=np.ones(n_,np.uint8); lut[0]=0
stems=[(v['x'],v['t'],v['u']) for s in sysm for v in s['stems']]
right=max(b for s in sysm for b in s['bars'])      # a short last row ends earlier, words may stand beside it
for i in range(1,n_):
    x,y,w,h,a=st[i]
    if w<18 and h>w and any(abs(x+w/2-u)<12 and t-9<y and y+h<b+9 for u,t,b in stems): lut[i]=0; continue      # leftover of a stem
    if ONE and max(w,h)<gap*.45 and any(abs(x+w/2-u)<16 and t-9<y and y+h<b+9 for u,t,b in stems): lut[i]=0; continue      # the same where a staff line crossed it
    if ONE and w<gap*1.1 and h<gap*.3 and any(abs(x+w/2-X)<gap*.4 and abs(y+h/2-Y)<gap*.9 for _,X,Y in heads): lut[i]=0; continue      # rim of a head above ledger lines that are not spaced like the staff
    # the piece of stem between two heads of a chord (its head lies on it or beyond it; the leg of a P or H starts after the head): join it to its stem as one straight line
    near=[(u,t,b) for u,t,b in stems if w<28 and h>w and abs(x+w/2-u)<12 and (0<=y-b<gap*1.2 and any(abs(X-u)<gap*.9 and Y-b>gap*.6 and y-gap*.2<Y<y+h+gap*1.3 for _,X,Y in heads) or 0<=t-y-h<gap*1.2 and any(abs(X-u)<gap*.9 and t-Y>gap*.6 and y-gap*1.3<Y<y+h+gap*.2 for _,X,Y in heads))]
    if near:
        u,t,b=near[0]; lut[i]=0; y0,y1=(b-4,y+h+gap*.3) if y>=b else (y-gap*.3,t+4); lines.append(f'M{(u-3.5)*S:.2f} {y0*S:.2f}H{(u+3.5)*S:.2f}V{y1*S:.2f}H{(u-3.5)*S:.2f}Z'); print('  stem joined through a chord at x',int(u),'y',int(y0),int(y1)); continue
    # a stem cut off from its head by a pale spot: straight on to the head (down on its left side, up on its right)
    own=[(Y,1) for _,X,Y in heads if .4<(X-x-w/2)/gap<.8 and .3*gap<y-Y<1.4*gap]+[(Y,0) for _,X,Y in heads if .4<(x+w/2-X)/gap<.8 and .3*gap<Y-y-h<1.4*gap]
    if own and w<18 and gap<h<5*gap:
        Y,down=own[0]; u=x+w/2; lut[i]=0; y0,y1=(Y+6,y+h) if down else (y,Y-6); lines.append(f'M{(u-3.5)*S:.2f} {y0*S:.2f}H{(u+3.5)*S:.2f}V{y1*S:.2f}H{(u-3.5)*S:.2f}Z'); print('  stem joined to its head at x',int(u),'y',int(y0),int(y1)); continue
    if any(max(abs(x-X),abs(x+w-X))<gap*.75 and max(abs(y-Y),abs(y+h-Y))<gap*.75 for _,X,Y in heads): lut[i]=0; continue      # rim of a head that was put a little higher or lower
    if x>right+15 and any(s['lines'][0]-gap<y+h/2<s['lines'][10]+gap for s in sysm): lut[i]=0; continue      # edge of the next page
    if x>right+15 and h>2*w and not any(j!=i and 0<x-st[j,0]-st[j,2]<gap*1.5 and st[j,1]<y+h and st[j,1]+st[j,3]>y for j in range(1,n_)): lut[i]=0; continue      # the same above and below the staves: an upright stroke with no word before it
    if y>sysm[-1]['lines'][10]+gap and w>300 and w>12*h: lut[i]=0; continue      # edge of the paper
    if a<150 and h<18 and x<650 and any(abs(y+h/2-e)<12 for s in sysm for e in s['lines'][5:]): lut[i]=0; continue      # the same on a string, before the first number
    if a<450 and h<18 and any(abs(y+h/2-e)<9 for s in sysm for e in s['lines'][:5]): lut[i]=0; continue      # a scrap of staff line
    if st[i,4]<150:
        y,x=np.argwhere(l[st[i,1]:st[i,1]+st[i,3],st[i,0]:st[i,0]+st[i,2]]==i)[0]; lut[i]=s0[l0[y+st[i,1],x+st[i,0]],4]==st[i,4]   # keep only if it was a separate mark before
rest=lut[l]; d=trace_all(rest)
json.dump(dict(d=d+''.join(arc),shapes=shapes,places=sym,lines=''.join(lines)),open(work('restamp.json'),'w'))
view|=rest; cv2.imwrite(work('restamp.png'),255-view*255); print(count,'symbols placed,',len(lines),'ledger lines straightened')
