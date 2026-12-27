"""Step 0 for a new page: find the staves and their left / right ends in the photo; prints what dewarp needs and draws it on build/<name>/find.jpg.
find.py <page>          fills in seeds, left_edge and right_edge if page.json does not have them
find.py <page> --test   compares with what page.json already has"""
import json,subprocess,sys
import cv2,numpy as np
from scipy.ndimage import map_coordinates
from page import PAGE,SRC,work
CAP=.35
def load():
    f=work('find-photo.jpg'); subprocess.run(['sips','-s','format','jpeg','-s','formatOptions','95',str(SRC/PAGE['photo']),'--out',f],check=True,stdout=subprocess.DEVNULL)
    im=cv2.imread(f); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    bg=cv2.medianBlur(cv2.resize(cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((41,41))),None,fx=.25,fy=.25),31); bg=cv2.resize(bg,(g.shape[1],g.shape[0])).astype(float)
    return im,np.minimum(cv2.GaussianBlur((1-np.clip(g/np.maximum(bg,20),0,1.1)).astype(np.float32),(0,0),1.),CAP)
def strip(D,x,sl,r=10):
    """darkness by height around column x, along lines of slope sl"""
    xs=np.arange(-r,r+1,2); y=np.arange(D.shape[0]); return map_coordinates(D,[y[:,None]+sl*xs[None],np.broadcast_to(x+xs,(len(y),len(xs)))],order=1).mean(1)
def systems(D,x):
    """five lines and, below, six wider ones: best fits at column x"""
    H=D.shape[0]; best=np.zeros(H); arg=np.zeros((H,4)); y=np.arange(H)
    for sl in np.arange(-.12,.121,.03):
        P=strip(D,x,sl); at=lambda o:np.interp(y+o,y,P,right=0)
        for s in np.arange(17,28.1,.5):
            five=[at(k*s) for k in range(5)]; gap5=sum(at((k+.5)*s) for k in range(4))/4
            if np.max(sum(five)/5-gap5)<.03: continue
            for r in (1.16,1.2,1.24,1.28,1.32):
                z=s*r; C6=np.array([at(k*z) for k in range(6)]); low6=np.sort(C6,0)[:3].mean(0)+C6.mean(0)-sum(at((k+.5)*z) for k in range(5))/5
                low5=np.sort(five,0)[:2].mean(0)+np.mean(five,0)-gap5
                for o in np.arange(11.6,14.1,.1):
                    q=int(round(o*s)); v=np.zeros(H); v[:H-q]=np.minimum(low5[:H-q],low6[q:]); m=v>best; best[m]=v[m]; arg[m]=[s,z,q,sl]
    out=[]; b=best.copy()
    while b.max()>.45*best.max() and b.max()>.06:
        t=int(b.argmax()); out.append((t,*arg[t],float(b[t]))); b[max(0,t-int(17*arg[t][0])):t+int(17*arg[t][0])]=0
    return sorted(out)
def settle(D,x,t,s,n,sl):
    """not one line too high or too low: all n lines must be there, and nothing beyond them"""
    def dark(j):
        r=[]
        for d in range(-240,241,16):
            xs=np.arange(-5,6)+x+d; v=max(map_coordinates(D,[t+j*s+sl*(xs-x)+a,xs],order=1).mean() for a in np.arange(-3,3.1,1)); r.append(v)
        return float(np.median(r))
    L=[dark(j) for j in range(-1,n+1)]; v=[min(L[1+m:1+m+n]) for m in(-1,0,1) if 0<=1+m]        # shift by -1, 0, +1
    m=int(np.argmax(v))-1; return t+m*s if v[m+1]>1.3*v[1] else t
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
def end(D,pts,ref,n,d):
    """where the staff ends: walking outwards, the first upright line with staff lines inside and none outside; else where the lines stop; for the upper and lower half"""
    P=np.array(sorted(pts)); a,b=P[0,0],P[-1,0]; X=np.arange(max(1,a-30),min(D.shape[1]-2,b+31)); T=np.interp(X,P[:,0],P[:,1]); S=np.interp(X,P[:,0],P[:,2]); r=[]
    for e,m in((0,X<a),(-1,X>b)):           # a little further out, straight on
        k=P[:8] if e==0 else P[-8:]; T[m]+=np.polyfit(k[:,0],k[:,1],1)[0]*(X[m]-P[e,0]) if len(k)>1 else 0
    L=np.sort(map_coordinates(D,[T+np.arange(n)[:,None]*S,np.broadcast_to(X,(n,len(X)))],order=1),0)[1:-1].mean(0)
    for lo,hi in((0,(n-1)/2),((n-1)/2,n-1)):
        o=np.array([o for o in np.arange(lo,hi+.01,.1) if .2<o%1<.8]); V=map_coordinates(D,[T+o[:,None]*S,np.broadcast_to(X,(len(o),len(X)))],order=1); U=np.sort(V,0)[:int(len(o)*.75)].mean(0); x=None
        for i in (range(len(X)) if d>0 else range(len(X)-1,-1,-1)):
            if not 13<=i<len(X)-13 or abs(X[i]-pts[0][0])<D.shape[1]*.2 or U[i]<.4*ref or U[i]<U[i-3:i+4].max(): continue
            if L[i+d*7:i+d*13:d].mean()<.4*ref and L[i-d*12:i-d*5:d].mean()>.6*ref: w=slice(i-2,i+3); x=float((X[w]*U[w]).sum()/U[w].sum()); break
        up=x is not None
        if not up: x=float(b if d>0 else a)
        r.append((round(x,1),round(float(np.interp(x,X,T)+(lo+hi)/2*np.interp(x,X,S))),up))
    return r
def find():
    im,D=load(); W=D.shape[1]; tries=[(x,systems(D,x)) for x in (int(W*f) for f in(.4,.48,.56))]
    n=max(len(t) for _,t in tries); x0,S=max((t for t in tries if len(t[1])==n),key=lambda t:sum(q[-1] for q in t[1])); seeds=[]; E=[[],[]]
    for t,s,z,q,sl,_ in S:
        for tt,ss,k in((t,s,5),(t+q,z,6)):
            tt=settle(D,x0,tt,ss,k,sl)
            seeds.append([x0,round(tt),round(ss,1),k])
            for e,d in enumerate((-4,4)): p,ref=follow(D,x0,tt,ss,k,sl,d); E[e]+=end(D,p,ref,k,1 if d>0 else -1); [cv2.circle(im,(int(x),int(y+j*g)),2,(0,0,255),-1) for x,y,g in p[::3] for j in range(k)]
    for e in E: [cv2.circle(im,(int(x),int(y)),9,(0,160,0) if up else (255,0,0),3) for x,y,up in e]
    cv2.imwrite(work('find.jpg'),im); return seeds,E
def smooth(e):
    """the ends that lie on one smooth curve, if most of them do"""
    q=np.array([(x,y) for x,y,up in e if up],float); best=None
    for i in range(len(q)):
        for j in range(i):
            for k in range(j):
                f=np.poly1d(np.polyfit(q[[i,j,k],1],q[[i,j,k],0],2)); ok=np.abs(f(q[:,1])-q[:,0])<2.5
                if best is None or ok.sum()>best.sum(): best=ok
    return q[best].tolist() if best is not None and best.sum()>=max(5,.6*len(e)) else None
if __name__=='__main__':
    seeds,E=find(); P=PAGE.get('dewarp',{})
    if '--test' in sys.argv:
        print(PAGE['title'],len(seeds),'staves, by hand',len(P['seeds']))
        for name,e in(('left_edge',E[0]),('right_edge',E[1])):
            h=np.array(sorted(P.get(name) or P['spine'],key=lambda q:q[1]),float); f=np.poly1d(np.polyfit(h[:,1],h[:,0],2)); print(' ',name if name in P else 'spine',[(x,y,round(float(x-(np.interp(y,h[:,1],h[:,0]) if P.get('exact_edges') else f(y))),1),'line' if u else 'end') for x,y,u in e])
        for name,e in(('left_edge',E[0]),('right_edge',E[1])): print('  would fill in',name) if smooth(e) else None
    else:
        P['seeds']=P.get('seeds') or seeds
        for name,e in(('left_edge',E[0]),('right_edge',E[1])):
            if name in P or name=='right_edge' and 'spine' in P: continue
            q=smooth(e)
            if q: P[name]=q; print(name,'found')
            else: print(name,'is not clear (spine side?): set it by hand in page.json; seen:',e)
        PAGE['dewarp']=P; (SRC/'page.json').write_text(json.dumps(PAGE,ensure_ascii=False,indent=1)+'\n'); print(len(seeds)//2,'rows; look at',work('find.jpg'))
