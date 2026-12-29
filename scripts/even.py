"""Is the flat page stretched the same everywhere? Note heads are all one width, so they tell: where they come out wide, the page was pulled too much."""
import cv2,numpy as np
def heads(flat,R,SP,u0):
    """solid note heads of the flat page: place along the staff and width, both in line gaps"""
    g=SP*R; ink=(cv2.GaussianBlur(flat,(0,0),2.2)<150).astype(np.uint8)
    n,_,s,c=cv2.connectedComponentsWithStats(cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(g*.5),int(g*.62)))))      # stems, lines and beams are too thin to stay
    return np.array([(c[i][0]/g+u0/SP,s[i,2]/g) for i in range(1,n) if .7*g<s[i,3]<1.15*g and .6*g<s[i,2]<2.1*g and s[i,4]>.68*s[i,2]*s[i,3]]).reshape(-1,2)
def even(p,W,a=0.):
    """from heads to the place each point of the even page (0..1, 1001 of them) has on this one; what lies before a stays"""
    b=max(a,9.); p=p[(p[:,0]>b)&(p[:,0]<W)]; at=np.linspace(0,1,1001)      # clef, signatures and TAB come first: lumps of those are no heads
    if len(p)<15: return at,None
    d=np.array([0,2,4,7,11,17,25,36,50]); K=np.unique(np.r_[b+d[d<(W-b)/2],W-d[d<(W-b)/2],(W+b)/2]); n=len(K)       # finer next to both edges: there the page bends
    A=np.array([np.interp(p[:,0],K,e) for e in np.eye(n)]).T; y=np.log(p[:,1]); mid=(K[1:]+K[:-1])/2
    S1=np.diff(np.eye(n),axis=0)*.5; S2=np.diff(np.diff(np.eye(n),axis=0)/np.diff(K)[:,None],axis=0)*np.diff(mid)[:,None]*3; w=np.ones(len(p)); y0=np.median(y)
    for _ in range(20):
        q=np.linalg.lstsq(np.vstack([A*w[:,None],S1,S2]),np.r_[(y-y0)*w,np.zeros(len(S1)+len(S2))],rcond=None)[0]; r=np.abs(y-y0-A@q); w=1/np.sqrt(np.maximum(r/.06,1))*(r<.35)      # two heads grown together, clipped ones: no say
    q=np.exp(np.clip(q,-.6,.6)); u=np.linspace(a,W,4001); f=1/np.interp(u,K,q); s=np.r_[0,np.cumsum((f[1:]+f[:-1])/2)]; s=a+(W-a)*s/s[-1]
    return np.where(at*W<a,at,np.interp(at*W,s,u)/W),(K,q)
