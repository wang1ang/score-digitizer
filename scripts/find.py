"""Step 0 for a new page: find the staves and their left / right ends in the photo, and fill in what dewarp needs; draws it on build/<name>/find.jpg.
find.py <page>          fills in what page.json does not have yet
find.py <page> --test   compares with what page.json already has
find.py <page> --fresh  leaves out what page.json has for dewarp and starts anew"""
import json,sys
import cv2,numpy as np
from scipy.ndimage import map_coordinates
from page import PAGE,SRC,photo,work
CAP=.35; ONE=PAGE.get('staff_only')      # five lines a row, no TAB
def load(zoom):
    im=photo('find-photo.jpg',zoom); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    bg=cv2.medianBlur(cv2.resize(cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((41,41))),None,fx=.25,fy=.25),31); bg=cv2.resize(bg,(g.shape[1],g.shape[0])).astype(float)
    b=cv2.GaussianBlur(g,(0,0),1.); thin=lambda w,h:(1-b/np.maximum(cv2.morphologyEx(b,cv2.MORPH_CLOSE,np.ones((h,w),np.uint8)),20).astype(np.float32))      # darker than just above and below / left and right: no shadow gets in here
    return im,np.minimum(cv2.GaussianBlur((1-np.clip(g/np.maximum(bg,20),0,1.1)).astype(np.float32),(0,0),1.),CAP),np.minimum(thin(1,13),CAP),np.minimum(thin(35,1),CAP)
def strip(D,x,sl,r=10):
    """darkness by height around column x, along lines of slope sl"""
    xs=np.arange(-r,r+1,2); y=np.arange(D.shape[0]); return map_coordinates(D,[y[:,None]+sl*xs[None],np.broadcast_to(x+xs,(len(y),len(xs)))],order=1).mean(1)
def systems(D,x,far):
    """five lines and, below, six wider ones: best fits at column x"""
    H=D.shape[0]; best=np.zeros(H); arg=np.zeros((H,4)); y=np.arange(H); FAR=np.arange(11.6,far,.1)      # from the staff to its TAB, in line gaps
    for sl in np.arange(-.12,.121,.03):
        P=strip(D,x,sl); at=lambda o:np.interp(y+o,y,P,right=0)
        for s in np.arange(17,28.1,.5):
            five=[at(k*s) for k in range(5)]; gap5=sum(at((k+.5)*s) for k in range(4))/4
            if np.max(sum(five)/5-gap5)<.03: continue
            if ONE:
                v=np.minimum(np.sort(five,0)[:2].mean(0)+np.mean(five,0)-gap5,.6)-np.maximum(at(-s),at(5*s)); m=v>best; best[m]=v[m]; arg[m]=[s,s,0,sl]; continue
            for r in (1.16,1.2,1.24,1.28,1.32):
                z=s*r; C6=np.array([at(k*z) for k in range(6)]); low6=np.sort(C6,0)[:3].mean(0)+C6.mean(0)-sum(at((k+.5)*z) for k in range(5))/5
                low5=np.sort(five,0)[:2].mean(0)+np.mean(five,0)-gap5
                for o in FAR:
                    q=int(round(o*s)); v=np.zeros(H); v[:H-q]=np.minimum(low5[:H-q],low6[q:])-.002*max(0,o-14); m=v>best; best[m]=v[m]; arg[m]=[s,z,q,sl]
    out=[]; b=best.copy()
    while b.max()>.45*best.max() and b.max()>.06:
        t=int(b.argmax()); out.append((t,*arg[t],float(b[t]))); b[max(0,t-int(17*arg[t][0])):t+int(arg[t][2]+4*arg[t][0])]=0
    return sorted(out)
def settle(D,x,t,s,n,sl):
    """not a line or two too high or too low: all n lines must be there, and nothing beyond them"""
    def dark(j):
        r=[]
        for d in range(-240,241,16):
            xs=np.arange(-5,6)+x+d; v=max(map_coordinates(D,[t+j*s+sl*(xs-x)+a,xs],order=1).mean() for a in np.arange(-3,3.1,1)); r.append(v)
        return float(np.median(r))
    L=[dark(j) for j in range(-2,n+2)]; v=[min(L[m:m+n]) for m in range(5)]        # shift by -2 to +2
    m=int(np.argmax(v)); return t+(m-2)*s if v[m]>1.3*v[2] else t
def follow(D,x0,t0,s0,n,sl0,d):
    """walk along n lines until they end; returns [(x, top, spacing)]"""
    k=np.arange(n)[:,None]; w=np.arange(-9,10,3)[None]; A=np.arange(-3.5,3.6,.5); S=(-.3,-.15,0,.15,.3); on=lambda x,t,s,a=1:map_coordinates(D,[np.repeat(t+np.arange(n)*s,2*a+1),np.tile(np.arange(x-a,x+a+1),n)],order=1).reshape(n,-1).mean(1)
    pts=[(x0,t0,s0)]; x,t,s=x0,t0,s0; dark=[]; miss=0
    while 12<x+d<D.shape[1]-12:
        x+=d; h=pts[-12:]; sl=np.polyfit([q[0] for q in h],[q[1] for q in h],1)[0] if len(h)>4 else sl0; tp=t+sl*d; c=(-9,)
        for a in A:
            for b in S:
                v=np.sort(map_coordinates(D,[tp+a+k*(s+b)+sl*w,np.broadcast_to(x+w,(n,7))],order=1).mean(1)); v=v[:n-1].mean()-.0025*abs(a)-.02*abs(b)
                if v>c[0]: c=(v,tp+a,s+b)
        here=np.sort(on(x,tp,s))[:n-1].mean(); ref=np.median(dark[-60:]) if len(dark)>15 else here
        if here<.38*ref:
            miss+=1; t=tp
            if miss>=5: break
        else: miss=0; t=.4*tp+.6*c[1]; s=.7*s+.3*c[2]; dark.append(here)
        pts.append((x,t,s))
    return pts[:len(pts)-miss] if miss else pts,float(np.median(dark))
def ruled(F,D,q):
    """staff only: long lines with white between them, and no table top, picture or small example in the text"""
    x,t,s,_,_,sl,_=q; P=np.array(sorted(sum((follow(D,x,t,s,5,sl,d)[0] for d in(-4,4)),[]))); at=lambda o:np.array([map_coordinates(F,[P[:,1]+(j+o)*P[:,2],P[:,0]],order=1) for j in range(5)])
    return np.ptp(P[:,0])>.2*D.shape[1] and (at(0)-.5*(at(.4)+at(-.4))>.04).mean()>.6
def shifted(D,pts,n):
    """the same as settle, all along the row: beams next to where it starts may look like one more line. Only for staves: a TAB is full of digits and has no such beams"""
    P=np.array(sorted(pts))[::4]; a=np.arange(-3,3.1,1)[:,None]; dark=lambda j:float(np.median(map_coordinates(D,[P[:,1]+j*P[:,2]+a,np.broadcast_to(P[:,0],(7,len(P)))],order=1).max(0)))
    L=[dark(j) for j in range(-2,n+2)]; v=[min(L[m:m+n]) for m in range(5)]; m=int(np.argmax(v)); return m-2 if v[m]>1.3*v[2] else 0
def walk(F,pts,n,d):
    """from well inside outwards along n lines, 2 px at a time, straight on where they are gone; how clear the upper and the lower ones are at every step"""
    W=F.shape[1]; P=sorted(pts,key=lambda p:d*p[0]); I=[p for p in P if d*(p[0]-W*(.8 if d>0 else .2))<=0]
    if len(I)==len(P): I=I[:-20]                                # ends early: a short row
    I=I[-25:]
    if len(I)<8: return None
    s=float(np.median([p[2] for p in I])); H=[p[:2] for p in I]; x,t=H[-1]; k=np.arange(n)[:,None]; w=np.array([-2,0,2]); X=[];V=[];T=[];ref=[]
    def clear(tp,s,sl): return map_coordinates(F,[tp+k*s+sl*w,np.broadcast_to(x+w,(n,3))],order=1).mean(1)-.5*sum(map_coordinates(F,[tp+k*s+o*s+sl*w,np.broadcast_to(x+w,(n,3))],order=1).mean(1) for o in(-.4,.4))
    while 8<x+2*d<W-8:
        h=H[-14:]; sl=np.polyfit([q[0] for q in h],[q[1] for q in h],1)[0]; x+=2*d; tp=t+sl*2*d
        v,a,q,c=max(((np.sort(c)[1:].mean()-.004*abs(a)-.05*abs(q),a,q,c) for a in np.arange(-3,3.1,.5) for q in(-.2,0,.2) for c in [clear(tp+a,s+q,sl)]),key=lambda z:z[0])
        r=max(np.median(ref[-80:]) if len(ref)>20 else v,.02)
        if v>.35*r: t=tp+.6*a; s+=.4*q; ref.append(v); H.append((x,t))
        else: t=tp; c=clear(tp,s,sl)
        X.append(x); T.append((t,s)); V.append([np.median(c[:(n+1)//2])/r,np.median(c[n//2:])/r])
    return np.array(X),np.array(T),np.array(V)
def last_bar(G,x,X,T,n,j,d):
    """the bar line where the lines stop, if there is one; of a thick one the outer side"""
    xs=np.arange(int(x)-14,int(x)+29)*1 if d>0 else np.arange(int(x)-28,int(x)+15); xs=xs[(xs>2)&(xs<G.shape[1]-3)]; o=np.argsort(X); t,s=(np.interp(xs,X[o],T[o,i]) for i in(0,1)); lo,hi=((0,(n-1)/2),((n-1)/2,n-1))[j]
    q=np.array([v for v in np.arange(lo,hi+.01,.1) if .25<v%1<.75]); U=np.sort(map_coordinates(G,[t+q[:,None]*s,np.broadcast_to(xs,(len(q),len(xs)))],order=1),0)[:int(len(q)*.75)].mean(0)
    def peak(i):
        a=b=i
        while a>0 and U[a-1]>.5*U[i]: a-=1
        while b<len(U)-1 and U[b+1]>.5*U[i]: b+=1
        return a,b
    i=int(np.argmax(U-.002*np.abs(xs-x-6*d))); a,b=peak(i)
    o=np.array([-1.3,-1,-.7]) if j==0 else n-1+np.array([.7,1,1.3]); out=np.median(map_coordinates(G,[t+o[:,None]*s,np.broadcast_to(xs,(3,len(xs)))],order=1)[:,a:b+1])
    if U[i]>.25 and 7<b-a<19 and a>0 and b<len(U)-1 and out<.4*U[i]: return float(xs[b]-2 if d>0 else xs[a]+2)      # solid black: the thick one at the end of a piece; the shadow of the fold goes on above and below the staff
    m=np.abs(xs-x+d)<5; i=int(np.argmax(np.where(m,U,-1))); a,b=peak(i)      # a thin one is right where the lines stop
    if U[i]<.08 or b-a>8: return None
    return float((xs[a:b+1]*U[a:b+1]).sum()/U[a:b+1].sum())
def stops(F,G,pts,n,d,q):
    """where the lines of a staff stop, for its upper and lower half: every place where they are gone for 14 px or more; between two pages there is always such a gap"""
    w=walk(F,pts,n,d); r=[]
    if w is None: return r,w
    X,T,V=w; on=V>.4
    for j in(0,1):
        for i in range(12,len(X)-7):
            if on[i-1,j] and not on[i:i+7,j].any() and on[i-12:i,j].mean()>.6:
                x=float(X[i-1]); y=T[i-1,0]+T[i-1,1]*(n-1)*(.25+.5*j); r.append((x+2*d,float(y),last_bar(G,x,X,T,n,j,d),q,not on[i:i+60,j].any()))
    return r,w
def turn(B,p,d):
    """how much the lines turn just before the edge: they do where the page goes down into the fold"""
    r=[]
    for X,T,_ in B:
        u=d*(np.interp(T[:,0],p[:,1],p[:,0])-X); b=(u>4)&(u<50); a=slice(0,40)
        if b.sum()>5 and u[40]>50: r.append(abs(np.polyfit(X[b],T[b,0],1)[0]-np.polyfit(X[a],T[a,0],1)[0]))
    return float(np.median(r)) if r else 0.
def edge(E,d):
    """the smooth curve that most staves stop at: [(x,y)], are there bar lines, share of the staves on it"""
    n=len({(e[3],e[1]) for e in E}); bars=[(b,y) for x,y,b,*_ in E if b is not None]
    def curve(p,near):
        p=np.array(sorted(p,key=lambda q:q[1])); best=(0,None); span=np.ptp(p[:,1])
        for i in range(len(p)):
            for j in range(i):
                for k in range(j) if len(p)>4 else [None]:
                    t=[i,j] if k is None else [i,j,k]; y=p[t,1]
                    if abs(y[0]-y[-1])<.35*span or k is not None and min(abs(y[0]-y[1]),abs(y[1]-y[2]))<60: continue
                    f=np.polyfit(y,p[t,0],len(t)-1)
                    if np.abs(np.polyval(np.polyder(f),[p[0,1],p[-1,1]])).max()>.25: continue      # a page edge is about upright
                    r=np.abs(np.polyval(f,p[:,1])-p[:,0]); v=np.maximum(0,1-(r/near)**2).sum()
                    if v>best[0]: best=(v,r<near)
        return p[best[1]] if best[1] is not None else p[:0]
    if not E: return None,False,0
    al=curve([e[:2] for e in E],12); lines=curve(bars,9) if len(bars)>3 else al[:0]
    if len(lines)>=.5*len(al) and len(lines)>3 or len(al)<=4 and len(lines)==4:
        keep=[i for i in range(len(lines)) if len(lines)<5 or abs(np.polyval(np.polyfit(*(np.delete(lines,i,0)[max(0,i-3):i+3].T[::-1]),1),lines[i,1])-lines[i,0])<3]
        return lines[keep],True,max(len(al),len(lines))/n
    if len(al)<4: return None,False,0
    f=np.polyfit(al[:,1],al[:,0],3 if len(al)>9 else 1)          # no bar lines: the fold. Lines can only be lost before it, so the outermost stops count
    for _ in range(12): w=np.where(d*(al[:,0]-np.polyval(f,al[:,1]))>0,1,.25); f=np.polyfit(al[:,1],al[:,0],len(f)-1,w=w)
    return np.c_[np.polyval(f,al[:,1]),al[:,1]],False,len(al)/n
def find(zoom):
    look=lambda D,far:[(x,systems(D,x,far)) for x in (int(D.shape[1]*f) for f in(.4,.48,.56,.24))]; sure=lambda t:sum(q[-1] for _,t_ in t for q in t_); found=[]
    for z in [zoom] if zoom else [1,1.6]: im,*q=load(z); found.append((look(q[0],14.1 if z==1 else 24),z,im,q))      # small print leaves more room between staff and TAB
    tries,zoom,im,(D,F,G)=max(found,key=lambda f:sure(f[0])); W=D.shape[1]; load(zoom)
    n=max(len(t) for _,t in tries[:3]); x0,S=max((t for t in tries[:3] if len(t[1])==n),key=lambda t:sum(q[-1] for q in t[1])); S=[(x0,*q) for q in S]; seeds=[]; E=[[],[]]; B=[[],[]]
    for x,t in tries:                                             # short rows are not there in the middle of the page
        S+=[(x,*q) for q in t if all(abs(q[0]-o[1])>11*q[1] for o in S) and q[-1]>.5*np.median([o[-1] for o in S])]
    kept=[]
    for o in sorted(S,key=lambda q:-q[-1]):                      # a TAB and the staff of the next row are no row: rows do not overlap
        if all(o[1]>r[1]+r[4]+5*r[3] or r[1]>o[1]+o[4]+5*o[3] for r in kept): kept.append(o)
    S=kept
    if ONE: S=[q for o in kept for t in [settle(D,o[0],o[1],o[2],5,o[5])] for q in [(o[0],t+o[2]*shifted(D,sum((follow(D,o[0],t,o[2],5,o[5],d)[0] for d in(-4,4)),[]),5),*o[2:])] if ruled(F,D,q)]
    for i,(x,t,s,z,q,sl,_) in enumerate(sorted(S,key=lambda q:q[1])):
        for tt,ss,k in((t,s,5),(t+q,z,6))[:1 if ONE else 2]:
            tt=settle(D,x,tt,ss,k,sl); tt+=ss*shifted(D,sum((follow(D,x,tt,ss,k,sl,d)[0] for d in(-4,4)),[]),k) if k==5 else 0; seeds.append([x,round(tt),round(ss,1),k])
            for e,d in enumerate((-4,4)): p,_=follow(D,x,tt,ss,k,sl,d); q_,w=stops(F,G,p,k,d//4,i); E[e]+=q_; B[e]+=[w] if w and len(w[0])>41 else []; [cv2.circle(im,(int(x_),int(y+j*g)),2,(0,0,255),-1) for x_,y,g in p[::3] for j in range(k)]
    out=[]; ends=[None]*(len(seeds)//(1 if ONE else 2)); short=set()
    for e,d in zip(E,(-1,1)):
        while True:
            p,bars,share=edge([q for q in e if q[3] not in short],d)
            if d<0 or p is None: break
            off={i:[x-np.interp(y,p[:,1],p[:,0]) for x,y,b,q,last in e if q==i and last] for i in range(len(ends)) if i not in short}
            full={i for i,o in off.items() if o and np.median(o)>200}; here={i for i,o in off.items() if i not in full}
            near=[q for x,y,b,q,_ in e if abs(x-np.interp(y,p[:,1],p[:,0]))<30]
            if not full or not here or any(i in near for i in full): break
            short|=here                                         # other rows go on well past this line: these are short rows
        out.append((p,bars,share,0. if p is None else turn(B[(d+1)//2],p,d)))
        for x_,y in ([] if p is None else p): cv2.circle(im,(int(x_),int(y)),9,(0,160,0) if bars else (255,0,0),3)
    R=out[1][0]
    if R is not None:
        for i in range(len(ends)):                                # stops for good far from the edge: a short row
            far=[b or x for x,y,b,q,last in E[1] if q==i and last and x<np.interp(y,R[:,1],R[:,0])-200]
            if len(far)>2 and np.ptp(far)<25: ends[i]=round(float(np.median(far)),1)
    begins=[None]*len(ends); L=out[0][0]
    if ONE and L is not None:
        for i in range(len(ends)):                                # the first row of a part stands in, its name is before it
            off=[(x-np.interp(y,L[:,1],L[:,0]),x) for x,y,b,q,_ in E[0] if q==i]; m=min(off,default=(0,0))[0]; far=[x for o,x in off if o<m+25]
            if m>100 and len(far)>1: begins[i]=round(float(np.median(far)),1)
    cv2.imwrite(work('find.jpg'),im); return seeds,out,ends,begins,zoom
def wide(P):
    """length of the staves in line gaps"""
    return round(float(np.median([(np.interp(y,*np.array(P['right_edge'])[:,::-1].T)-np.interp(y,*np.array(P['left_edge'])[:,::-1].T))/s for x,y,s,n in P['seeds'] if n==5]))) if {'left_edge','right_edge'}<=set(P) else 103
def photo_height(): return cv2.imread(work('find-photo.jpg'),0).shape[0]
if __name__=='__main__':
    P={} if '--fresh' in sys.argv else PAGE.get('dewarp',{}); seeds,out,ends,begins,zoom=find(P.get('zoom',1) if 'seeds' in P else None); names=('left_edge','right_edge')
    if '--test' in sys.argv:
        print(PAGE['title'],len(seeds),'staves, by hand',len(P['seeds']),'; short rows',ends,'by hand',P.get('row_ends'))
        for name,(p,bars,share,bent) in zip(names,out):
            h=np.array(sorted(P.get(name) or P['spine'],key=lambda q:q[1]),float); r=[] if p is None else [round(float(x-np.interp(y,h[:,1],h[:,0])),1) for x,y in p if h[0,1]-40<y<h[-1,1]+40]
            print(' ',name,'bar lines' if bars else 'fold',f'{share:.0%}','not found' if p is None else f'off by {np.median(np.abs(r)):.1f}, most {max(r,key=abs)}',f'turn {bent:.2f}')
        sys.exit()
    if 'seeds' not in P and '--fresh' not in sys.argv: [PAGE.setdefault('vectorize',{}).setdefault(k,True) for k in('unstick','ties','crosses')]; P['even']=True if zoom==1 else .8      # a new page; finished ones stay as they are
    P['seeds']=P.get('seeds') or seeds
    if zoom!=1: P['zoom']=zoom; print('small print: photo enlarged',zoom,'times')
    for name,(p,bars,share,bent) in zip(names,out):
        if name in P or name=='right_edge' and 'spine' in P: continue
        if p is None or share<.6: print(name,'is not clear: set it by hand in page.json, see find.jpg'); continue
        P[name]=[[round(float(x),1),round(float(y),1)] for x,y in p]; P['exact_edges']=True; print(name,'found,','bar lines' if bars else 'the fold',f'({share:.0%} of the staves)')
    if any(ends) and 'row_ends' not in P: P['row_ends']=ends; print('short rows:',ends)
    if any(begins) and 'row_starts' not in P: P['row_starts']=begins; print('rows that start further in:',begins)
    L,R=(np.array(sorted(P[k],key=lambda q:q[1]),float) if k in P else None for k in names); (_,lbar,_,lt),(_,rbar,_,rt)=out
    fold='right' if rt>max(.03,1.5*lt) or not rbar and R is not None else 'left' if lt>max(.03,1.5*rt) or not lbar and not ONE else None; print('fold on the',fold or '? (flat page)')      # staff only: there is no line at the start of the rows
    if fold=='right' and not {'bend','spine'}&set(P): P['bend']='auto' if zoom==1 else [[0,1],[3000,1]]      # in the book in small print the rows end well before the fold
    if fold=='left' and not lbar and not ONE and 'head' not in P:             # the row starts are out of sight: another page of the piece has them, the same one for all; not the first page, which also has the time signature
        o=[(q['part'],d.name) for d in SRC.parent.iterdir() if (d/'page.json').exists() for q in [json.loads((d/'page.json').read_text())] if q.get('piece')==PAGE.get('piece') and q.get('part',1)>1 and d.name!=SRC.name and 'left_edge' in q.get('dewarp',{}) and 'head' not in q['dewarp']]
        if o: P['head']=min(o)[1]; print('row starts are hidden in the fold: taken from',P['head'])
        else: print('row starts are hidden in the fold: do another page of the piece first, or give its name as "head"')
    on=lambda p,y:float(np.polyval(np.polyfit(p[:,1],p[:,0],1),y))          # the page edge goes straight on above and below the staves
    for k,e,o in(('gutter',L,-42 if lbar else 1),('gutter_right',R,25 if rbar else 2)):      # beyond this is the next page
        if k not in P and e is not None and 'spine' not in P: P[k]=[[round(x+o,1),y] for x,y in [[on(e[:4],0),0],*e.tolist(),[on(e[-4:],9999),9999]]]
    P.setdefault('width',wide(P) if zoom!=1 else 103); P.setdefault('margins',[1.5 if P['seeds'][0][1]>.23*photo_height() else .75,.5])
    PAGE['dewarp']=P; (SRC/'page.json').write_text(json.dumps(PAGE,ensure_ascii=False,indent=1)+'\n'); print(len(seeds)//(1 if ONE else 2),'rows; look at',work('find.jpg'))
