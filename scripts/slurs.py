"""Slurs and ties as two smooth arcs that share their end points: pointed ends, thickest in the middle."""
import cv2,numpy as np
from scipy.optimize import least_squares
from page import PAGE,work
import symbols
U=np.linspace(0,1,121); B=np.stack([(1-U)**3,3*U*(1-U)**2,3*U*U*(1-U),U**3])

TIP=1.5        # half width of the printed point, pixels
def control(v):
    """ends, how far in the arc bends, bend left / right, thickness -> control points of upper and lower arc"""
    x0,y0,x1,y1,a,h0,h1,t=v; d=np.array([x1-x0,y1-y0]); n=np.array([-d[1],d[0]])/np.hypot(*d); p,q=np.array([x0,y0]),np.array([x1,y1])
    return [(p+s*TIP*n,p+a*d+(h0+s*t)*n,q-a*d+(h1+s*t)*n,q+s*TIP*n) for s in(-1,1)]
def edges(v,X):
    r=[]
    for c in control(v): xy=B.T@np.array(c); r.append(np.interp(X,xy[:,0],xy[:,1],left=np.nan,right=np.nan))
    return r
def cover(v,X,Y):
    a,b=edges(v,X); z=np.minimum(Y[:,None]-a,b-Y[:,None]); return np.nan_to_num(1/(1+np.exp(-np.clip(z/1.2,-30,30))),nan=0.)

def find(rest,geo):
    """thin bent marks between the notes; returns (system, x, y, mask of the slur, mask of the whole piece)"""
    out=[]
    for q,s in enumerate(geo['systems']):
        L=s['lines']; gap=(L[4]-L[0])/4; top=int(L[0]-3.5*gap); bottom=int(L[5]-(L[10]-L[5])/5*.6)
        for i in symbols.parts(rest[top:bottom,geo['left']+4:],geo['left']+4,top,300,q,'staff'):
            m=i['img']; low=m.shape[0]-1-m[::-1].argmax(0)
            if i['w']<gap or i['h']>i['w']*.9: continue
            thin=m.copy()
            if i['h']>i['w']*.6:                                 # a flag hangs onto the slur: follow the lower edge only
                for x,y in enumerate(low): thin[:max(0,y-int(gap*.27)),x]=0
            if np.median(thin.sum(0))>gap*.42: continue
            c=[np.flatnonzero(col).mean() if col.any() else np.nan for col in thin.T]; c=np.array(c); k=np.arange(len(c)); ok=np.isfinite(c); f=np.polyfit(k[ok],c[ok],2)
            bow=f[0]*len(c)**2/4                                 # + bends up, - bends down
            if abs(bow)<gap*.08: continue
            out.append((q,i['x'],i['y'],thin,m,bow,np.polyval(f,[0,len(c)-1])))
    return out

def fit(rest,ink,geo):
    before=(np.load(work('before.npy'))>0).astype(np.uint8); res=[]
    given=PAGE['vectorize'].get('slurs',[])
    for q,x,y,thin,m,bow,ends in find(rest,geo):
        if any(a-20<x and x+m.shape[1]<c+20 and min(b,d)-50<y<max(b,d)+50 for a,b,c,d,_ in given): continue      # drawn by hand below
        L=geo['systems'][q]['lines']; gap=(L[4]-L[0])/4; h,w=m.shape; px,py=int(gap*.7),int(gap*.6)
        win=(slice(y-py,y+h+py),slice(x-px,x+w+px)); X=np.arange(x-px,x+w+px,dtype=float); Y=np.arange(y-py,y+h+py,dtype=float)
        own=np.zeros((len(Y),len(X)),np.uint8); own[py:py+h,px:px+w]=thin
        other=ink[win]&(1-own); lifted=before[win]&(1-ink[win])
        stem=cv2.morphologyEx(before[win],cv2.MORPH_OPEN,np.ones((int(gap*.6),1),np.uint8))
        hide=cv2.dilate(stem|other,np.ones((7,7),np.uint8))
        full=own.copy()                                          # what stuck out of a staff line was lifted with it: count it again
        for l in L:
            band=abs(Y-l)<=5; hide[band]=1; near=(abs(Y-l)<gap*.35)&~band; full[near]|=lifted[near]
        see=hide==0; full[~see]=0; tgt=cv2.GaussianBlur((own|full).astype(np.float32),(0,0),1.2); own=own|full
        s=-1 if bow>0 else 1; b=abs(bow)*4/3; v0=np.array([x,y+ends[0],x+w-1,y+ends[1],.28,s*b,s*b,gap*.13])
        hold=2
        for e in PAGE['vectorize'].get('slur_ends',[]):          # ends given by hand where a line hides them
            if abs(e[2]-v0[2])<gap*.5 and abs(e[3]-v0[3])<gap*.5: v0[:4]=e; v0[5]=v0[6]=s*max(b,gap*.3); hold=200
        # first guess of the bend is fine; ends hidden by a line are held only loosely
        def err(v):
            soft=np.array([*(v[:4]-v0[:4])/gap*hold,(v[4]-.28)*12,(v[5]-v[6])/gap*6])
            return np.concatenate([(cover(v,X,Y)-tgt)[see],soft])
        lo=[x-gap,-np.inf,x+w-gap*.5,-np.inf,.12,-np.inf,-np.inf,gap*.05]; hi=[x+gap*.5,np.inf,x+w+gap,np.inf,.42,np.inf,np.inf,gap*.3]
        tries=[]                                                 # the end may lie further out, under a line
        for dl,dr in((0,0),(.6,0),(0,.6)) if hold<9 else ((0,0),):
            g=v0.copy(); g[0]-=dl*gap; g[2]+=dr*gap; tries.append(least_squares(err,g,bounds=(lo,hi),x_scale=[5,5,5,5,.1,5,5,2],diff_step=1e-4,max_nfev=60))
        r=min(tries,key=lambda t:t.cost); v=r.x
        c=cover(v,X,Y)>.5; o=own>0; miss=((c!=o)&see).sum()/max(1,(o&see).sum())
        print(f"  slur system {q+1} x {v[0]:.0f}-{v[2]:.0f} thick {v[7]*1.5:.0f} px, visible {(o&see).sum()/o.sum():.0%}, differs {miss:.0%}")
        if miss>.35: print('    does not fit one arc: left as traced'); continue
        res.append((v,x,y,m,thin))
    for x0,y0,x1,y1,rise in given:  # melted into a staff line: drawn as given (rise: middle above the ends), what was there is wiped
        gap=min((abs(s['lines'][2]-y0),(s['lines'][4]-s['lines'][0])/4) for s in geo['systems'])[1]; h=-rise*4/3; a,b=int(min(y0,y1)-max(rise,0)-10),int(max(y0,y1)+max(-rise,0)+16); m=np.ones((b-a,x1-x0+8),np.uint8)
        res.append((np.array([x0,y0,x1,y1,.28,h,h,gap*.13]),x0-4,a,m,m))
    return res
