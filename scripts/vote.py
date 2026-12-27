"""Merge several prints of one symbol, each pixel decided only by the prints where no line or neighbour hides it."""
import cv2,numpy as np
from page import work

class Votes:
    def __init__(s,ink,geo):
        s.before=(np.load(work('before.npy'))>0).astype(np.uint8); s.ink=ink; s.geo=geo; h=np.zeros_like(ink); band=h.copy(); H,W=h.shape
        for S in geo['systems']:
            L=S['lines']
            for l in L: band[int(l-5):int(l+6)]=1
            for v in S['stems']: h[max(0,int(v['t']-8)):int(v['u']+9),int(v['x']-5):int(v['x']+6)]=1
        s.lines=(h&s.before)|band;        # bare staff line is already gone from `before`, so white there proves nothing
        O=lambda n:cv2.morphologyEx(s.before,cv2.MORPH_OPEN,np.ones((n,1),np.uint8))
        s.thick=O(8)&(1-O(13))                          # thicker than a staff line, yet no more than a thin stroke lying along it
    def patch(s,x,y,box,other,flip=False,extra=()):
        """window around (x,y): ink, and where it can be trusted; other = mask of neighbouring symbols"""
        l,t,r,b=box
        if flip: t,b=-b,-t
        x,y=int(round(x)),int(round(y)); w=(slice(y+t,y+b+1),slice(x+l,x+r+1)); ink=s.before[w].astype(np.float32); line=s.lines[w].copy(); oth=other[w]
        for e in extra: a=int(round(e-y-t)); u=slice(max(0,a-5),max(0,a+6)); line[u]|=s.before[w][u]     # ledger lines
        ink=ink*(1-oth); see=((line==0)&(oth==0)).astype(np.float32); near=oth>0; thick=(s.thick[w]*line).astype(np.float32)
        return [q[::-1].copy() if flip else q.copy() for q in (ink,see,near,thick)]
    def merge(s,P,reach=6):
        """line the prints up on what they all show, then vote; returns look, per-print shift and disagreement"""
        P=[list(p) for p in P]; ref=max(range(len(P)),key=lambda i:P[i][1].sum()); shift=[(0,0)]*len(P); miss=[0.]*len(P)
        for _ in range(3):
            n=sum(p[1] for p in P); m=sum(p[0]*p[1] for p in P)/np.maximum(n,1)
            for i,p in enumerate(P):
                if i==ref and _==0: continue
                R,S=(P[ref][0],P[ref][1]) if _==0 else (m,(n>0).astype(np.float32)); best=None
                for dy in range(-reach,reach+1):
                    for dx in range(-3,4):
                        a,v=[np.roll(q,(dy,dx),(0,1)) for q in p[:2]]; c=v*S; e=(abs(a-R)*c).sum()/max(1,((a+R>.5)*c).sum())+.002*(abs(dy)+abs(dx))
                        if best is None or e<best[0]: best=(e,dy,dx)
                e,dy,dx=best; P[i]=[np.roll(q,(dy,dx),(0,1)) for q in p]; shift[i]=(shift[i][0]+dx,shift[i][1]+dy); miss[i]=e
        n=sum(p[1] for p in P); m=sum(p[0]*p[1] for p in P)/np.maximum(n,1); ok=(n>0).astype(np.float32)
        g=lambda q:cv2.GaussianBlur(q,(0,0),3); fill=g(m*ok)/np.maximum(g(ok),1e-3)       # hidden in every print: continue what is around it
        k,l,st,_=cv2.connectedComponentsWithStats((ok==0).astype(np.uint8)); d=lambda r:(lambda q:cv2.distanceTransform(q,cv2.DIST_L2,5)[1]-cv2.distanceTransform(1-q,cv2.DIST_L2,5)[1])(np.pad(np.repeat((r>.5).astype(np.uint8)[None],1,0),((1,1),(1,1)),mode='edge'))[1:-1]
        for c in range(1,k):                                                            # a staff line crossing every print: blend from the row above to the row below
            t,h=st[c,1],st[c,3]; u=t+h
            if h>16 or t<1 or u>=len(m): continue
            A,B=d(m[t-1]),d(m[u])
            for y in range(t,u): f=(y-t+1)/(h+1); fill[y]=np.where(l[y]==c,(A*(1-f)+B*f>0)*1.,fill[y])
        T=(ok==0).astype(np.uint8); k,l,st,_=cv2.connectedComponentsWithStats(T)
        for c in range(1,k):                                                            # a stem crossing every print: carry both sides on to its middle
            t,h=st[c,0],st[c,2]; u=t+h
            if h>16 or st[c,3]<=16 or t<1 or u>=m.shape[1]: continue
            A,B=d(m[:,t-1]),d(m[:,u])
            for x in range(t,u): f=(x-t+1)/(h+1); fill[:,x]=np.where(l[:,x]==c,((A*(1-f)+B*f>0)|((A if f<.5 else B)>0))*1.,fill[:,x])
        fill=np.where(np.mean([p[3] for p in P],0)>=.5,1.,fill)
        near=np.all([p[2] for p in P],0); m=np.where(ok>0,m,np.where(near,0,(fill>.5)*1.)); s.seen=n/max(1,n.max()); return m.astype(np.float32),shift,miss,float(1-ok[~near].mean())
