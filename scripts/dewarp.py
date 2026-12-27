"""Step 1: photo -> flat page (flat.png) and line positions (geo.json)."""
import subprocess
from page import PAGE,SRC,work
import cv2,numpy as np,json
from scipy.interpolate import PchipInterpolator,CubicSpline
from scipy.ndimage import map_coordinates
subprocess.run(['sips','-s','format','jpeg','-s','formatOptions','95',str(SRC/PAGE['photo']),'--out',work('score.jpg')],check=True,stdout=subprocess.DEVNULL)
P=PAGE['dewarp']
im=cv2.imread(work('score.jpg')); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
bg=cv2.medianBlur(cv2.resize(cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((41,41))),None,fx=.25,fy=.25),31)
bg=cv2.resize(bg,(g.shape[1],g.shape[0])).astype(float)
norm=np.clip(g/np.maximum(bg,20),0,1.1)
D=cv2.GaussianBlur((1-norm).astype(np.float32),(0,0),1.0)
xlp=np.array(P['left_edge'],float)
def through(p):                                      # passes through every point, straight on beyond the ends
    p=np.array(sorted(p.tolist(),key=lambda q:q[1])); f=PchipInterpolator(p[:,1],p[:,0]); a,b=p[0,1],p[-1,1]
    return lambda y:f(np.clip(y,a,b))+np.minimum(np.subtract(y,a),0)*f(a,1)+np.maximum(np.subtract(y,b),0)*f(b,1)
EXACT=P.get('exact_edges')
XL=through(xlp) if EXACT else np.poly1d(np.polyfit(xlp[:,1],xlp[:,0],2))
for side in ('gutter','gutter_right'):                # the facing page shows beyond this line: blank it
    if side not in P: continue
    gx=np.array(P[side],float); lim=np.interp(np.arange(g.shape[0]),gx[:,1],gx[:,0])[:,None]; X_=np.arange(g.shape[1])[None,:]; norm[X_<lim if side=='gutter' else X_>lim]=1
    D=cv2.GaussianBlur((1-norm).astype(np.float32),(0,0),1.0)
# right limit: the spine (the page bends into it), or the last bar lines when the spine is on the left
BENT='spine' in P; sp=np.array(P['spine' if BENT else 'right_edge'],float)
XR=through(sp) if EXACT and not BENT else np.poly1d(np.polyfit(sp[:,1],sp[:,0],1 if BENT else 2))
seeds=P['seeds']  # x, y of top line, line spacing, number of lines
def score(x,t,s,n,sl):
    xs=np.arange(-10,11,2)+x; r=0
    for k in range(n):
        v=map_coordinates(D,[t+k*s+sl*(xs-x),xs],order=1); r+=np.minimum(v,.35).mean()
    return r
ENDS=P.get('row_ends') or [None]*(len(seeds)//2)      # a system that stops before the right edge: photo x of its last bar line
rows=[]
dbg=im.copy()
for i_,(x0,t0,s0,n) in enumerate(seeds):
    stop=ENDS[i_//2]
    best=max(((score(x0,t0+a,s0+b,n,0),t0+a,s0+b) for a in np.arange(-14,14.1,.5) for b in np.arange(-1.5,1.6,.25)))
    pts={x0:best[1:]}
    for d in (6,-6):
        t,s=best[1:]; hist=[(x0,t,s)]; x=x0+d
        while True:
            quick=d>0 and 'bend' in P and x>XR(t)-150            # the lines turn quickly just before the spine
            lim=XR(t)-(14 if BENT else 3 if quick else 8) if d>0 else XL(t)+8
            if d>0 and stop: lim=stop-8
            if (x>lim if d>0 else x<lim): break
            h=hist[-5 if quick else -14:]
            sl=(np.polyfit([q[0] for q in h],[q[1] for q in h],1)[0] if len(h)>3 else 0)
            tp=t+sl*d
            c=max((score(x,tp+a,s+b,n,sl)-.004*abs(a)-.02*abs(b),tp+a,s+b) for a in np.arange(-4 if quick else -3,4.1 if quick else 3.1,.5) for b in (-.3,-.15,0,.15,.3))
            t=c[1] if quick else .4*tp+.6*c[1]; s=.7*s+.3*c[2]; hist.append((x,t,s)); pts[x]=(t,s); x+=d
    xs=np.array(sorted(pts)); T=np.array([pts[x][0] for x in xs]); S=np.array([pts[x][1] for x in xs])
    from scipy.interpolate import UnivariateSpline
    ft=UnivariateSpline(xs,T,k=3,s=len(xs)*(.15 if 'bend' in P else .4)); fs=UnivariateSpline(xs,S,k=3,s=len(xs)*.05)
    print(n,xs[0],xs[-1],round(float(ft(xs[0]))),round(float(ft(xs[-1]))),S.min().round(1),S.max().round(1))
    for k in range(n):
        rows.append((ft,fs,k,xs[0],xs[-1],n))
        for x in range(int(xs[0]),int(xs[-1]),3): cv2.circle(dbg,(x,int(ft(x)+k*fs(x))),1,(0,0,255),-1)
cv2.imwrite(work('dbg.jpg'),cv2.resize(dbg,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
# horizontal unroll near the spine: local scale vs distance to spine
sc=PchipInterpolator(*zip(*P.get('bend',[[0,.33],[20,.38],[63,.54],[148,.77],[258,.93],[420,1],[3000,1]] if BENT else [[0,1],[3000,1]])))
dist=np.linspace(0,2600,2601); arc=np.concatenate([[0],np.cumsum(1/sc(dist[:-1]+.5))])
def curve(U,row,Wd):
    ft,fs,k,a,b,n=row; y=ft(1500)
    for _ in range(4):
        xl,xr=XL(y),XR(y); w=(xr-xl)
        f=w/2500; L=np.interp(w/f,dist,arc)
        x=xr-f*np.interp((1-U)*L,arc,dist); 
        x=np.where(U<0,xl+U*w,np.where(U>1,xr+(U-1)*w,x))
        xc=np.clip(x,a,b)
        y=ft(xc)+k*fs(xc)+(x-xc)*(ft(np.clip(xc+1,a,b))-ft(np.clip(xc-1,a,b)))/2
    return x,y
SP=28.; us=np.linspace(-.035,.997 if BENT else 1.035,260)
C=[curve(us,r,1) for r in rows]; mid=130
def beyond(j):                                       # past the end of a short system the page goes on like the nearest full one
    full=[i for i in range(len(rows)) if not ENDS[i//11]]; i=min(full,key=lambda i:(abs(i//11-j//11),abs(i%11-j%11))); x,y=C[j]; b=rows[j][4]
    d=np.interp(b,x,y)-np.interp(b,*C[i]); return x,np.where(x>b,np.interp(x,*C[i])+d,y)
C=[beyond(j) if ENDS[j//11] else C[j] for j in range(len(rows))]
ym=[c[1][mid] for c in C]; V=[]; 
i=0; v=0; groups=[]
scal=lambda j:(SP/(ym[j+4]-ym[j])*4)
NS=len(seeds)//2; start=[11*q for q in range(NS)]; sf=[scal(j) for j in start]
for j in range(11*NS):
    if j==0: V.append(0.); continue
    q=j//11; f=sf[q] if (j%11) else (sf[q]+sf[q-1])/2
    V.append(V[-1]+(ym[j]-ym[j-1])*f)
# straighten spacing exactly
for q in range(NS):
    b=q*11; V[b:b+5]=list(np.linspace(V[b],V[b+4],5)); V[b+5:b+11]=list(np.linspace(V[b+5],V[b+10],6))
V=np.array(V); print(V.round())
X=np.array([c[0] for c in C]); Y=np.array([c[1] for c in C])
# extrapolate above/below
dT=V[11]-V[0]; m,mb=P.get('margins',[1.55,.9])    # above / below, in systems
top=(V[0]-m*dT, X[0]+m*(X[0]-X[11]), Y[0]+m*(Y[0]-Y[11])*.98)
dB=V[-1]-V[-11]
bot=(V[-1]+mb*dB, X[-1]+mb*(X[-1]-X[-11]), Y[-1]+mb*(Y[-1]-Y[-11]))
V2=np.concatenate([[top[0]],V,[bot[0]]]);X=np.vstack([top[1],X,bot[1]]);Y=np.vstack([top[2],Y,bot[2]])
W=P['width']*SP if 'width' in P else 2394*SP/25.5*np.interp(2500,dist,arc)/2500      # width: staff length in line gaps
R=2 # supersample
uu=np.arange(us[0]*W,us[-1]*W,1/R)/W; vv=np.arange(V2[0]+20,V2[-1],1/R)
mx=np.array([np.interp(uu,us,r) for r in X]); my=np.array([CubicSpline(us,r)(uu) for r in Y])
mapx=PchipInterpolator(V2,mx,axis=0)(vv).astype(np.float32); mapy=PchipInterpolator(V2,my,axis=0)(vv).astype(np.float32)
flat=cv2.remap(norm.astype(np.float32),mapx,mapy,cv2.INTER_CUBIC,borderValue=1)
flat=np.clip(flat*235,0,255).astype(np.uint8)
cv2.imwrite(work('flat.png'),flat); print(flat.shape,W)
ends=[None if e is None else float(np.mean([(e-XL(y))/(XR(y)-XL(y)) for y in (np.interp(e,*C[11*q]),np.interp(e,*C[11*q+10]))])*W) for q,e in enumerate(ENDS)]
json.dump(dict(**({'ends':ends} if any(ENDS) else {}),W=W,u0=us[0]*W,v0=float(V2[0]+20),V=list(V),R=R),open(work('geo.json'),'w'))
cv2.imwrite(work('flat_s.jpg'),cv2.resize(flat,None,fx=1600/flat.shape[0],fy=1600/flat.shape[0],interpolation=cv2.INTER_AREA))
