"""Step 1: photo -> flat page (flat.png) and line positions (geo.json)."""
from page import PAGE,photo,work
from even import even,heads
import cv2,numpy as np,json
from scipy.interpolate import PchipInterpolator,CubicSpline
from scipy.ndimage import map_coordinates
P=PAGE['dewarp']; ONE=PAGE.get('staff_only'); PER,N=(1,5) if ONE else (2,11)      # staves and lines a row; staff only: no TAB
im=photo('score.jpg',P.get('zoom',1)); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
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
AUTO='right' if P.get('bend')=='auto' else 'left' if 'head' in P else None      # the side that bends into the spine, worked out from the staff lines
HEAD=P.get('head')                                   # spine on the left hides the start of the rows: take it from this page of the piece
NEAR=250 if AUTO else 150
seeds=P['seeds']  # x, y of top line, line spacing, number of lines
def score(x,t,s,n,sl):
    xs=np.arange(-10,11,2)+x; r=0
    for k in range(n):
        v=map_coordinates(D,[t+k*s+sl*(xs-x),xs],order=1); r+=np.minimum(v,.35).mean()
    return r
ENDS=P.get('row_ends') or [None]*(len(seeds)//PER)      # a system that stops before the right edge: photo x of its last bar line
STARTS=P.get('row_starts') or [None]*len(ENDS)      # and one that starts further in: photo x of its first ink
rows=[]
dbg=im.copy()
for i_,(x0,t0,s0,n) in enumerate(seeds):
    stop=ENDS[i_//PER]
    best=max(((score(x0,t0+a,s0+b,n,0),t0+a,s0+b) for a in np.arange(-14,14.1,.5) for b in np.arange(-1.5,1.6,.25)))
    pts={x0:best[1:]}
    for d in (6,-6):
        t,s=best[1:]; hist=[(x0,t,s)]; x=x0+d
        while True:
            quick=x>XR(t)-NEAR if d>0 and 'bend' in P else AUTO=='left' and d<0 and x<XL(t)+NEAR            # the lines turn quickly just before the spine
            lim=XR(t)-(14 if BENT else 3 if quick else 8) if d>0 else XL(t)+(3 if quick else 8)
            if d>0 and stop: lim=stop-8
            if d<0 and STARTS[i_//PER]: lim=STARTS[i_//PER]+8
            if (x>lim if d>0 else x<lim): break
            h=hist[-5 if quick else -14:]
            sl=(np.polyfit([q[0] for q in h],[q[1] for q in h],1)[0] if len(h)>3 else 0)
            tp=t+sl*d
            c=max((score(x,tp+a,s+b,n,sl)-.004*abs(a)-.02*abs(b),tp+a,s+b) for a in np.arange(-4 if quick else -3,4.1 if quick else 3.1,.5) for b in (-.3,-.15,0,.15,.3))
            t=c[1] if quick else .4*tp+.6*c[1]; s=.7*s+.3*c[2]; hist.append((x,t,s)); pts[x]=(t,s); x+=d
    xs=np.array(sorted(pts)); T=np.array([pts[x][0] for x in xs]); S=np.array([pts[x][1] for x in xs])
    from scipy.interpolate import UnivariateSpline
    ft=UnivariateSpline(xs,T,k=3,s=len(xs)*(.15 if 'bend' in P or AUTO else .4)); fs=UnivariateSpline(xs,S,k=3,s=len(xs)*.05)
    print(n,xs[0],xs[-1],round(float(ft(xs[0]))),round(float(ft(xs[-1]))),S.min().round(1),S.max().round(1))
    for k in range(n):
        rows.append((ft,fs,k,xs[0],xs[-1],n))
        for x in range(int(xs[0]),int(xs[-1]),3): cv2.circle(dbg,(x,int(ft(x)+k*fs(x))),1,(0,0,255),-1)
cv2.imwrite(work('dbg.jpg'),cv2.resize(dbg,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
# horizontal unroll near the spine: local scale vs distance to spine
FOCAL=P.get('focal',26)/24*min(g.shape)               # photo pixels; 26 mm = the main camera of an iPhone
def lie():                                            # how squeezed the page is at each distance from the spine
    """Paper that lies lower is further from the camera, so the rows at the top and bottom of the page come closer together."""
    t=np.arange(0,2300,2.); left=AUTO=='left'; Y=[]
    for ft,fs,k,a,b,n in rows:
        e=XL(ft(a)) if left else XR(ft(b)); w=(XR(ft(b))-XL(ft(a)))/2500; x=np.clip(e+t*w if left else e-t*w,a,b); Y.append(ft(x)+k*fs(x))
    e=min(N,len(Y)//2); s=np.mean(Y[-e:],0)-np.mean(Y[:e],0); m=(t>900)&(t<2100); far=np.polyval(np.polyfit(t[m],s[m],1),t)
    ok=t>=4; knots=[12,25,45,80,130,220,400,800,1500]
    from scipy.interpolate import LSQUnivariateSpline
    z=LSQUnivariateSpline(t[ok],(s/far-1)[ok],knots,k=3); at=np.array([4,8,14,22,32,45,65,90,130,190,280,400,600,900])
    y=np.mean([ft(1500) for ft,*_ in rows]); side=np.abs((XL(y)+at if left else XR(y)-at)-g.shape[1]/2)/FOCAL      # seen from the side: the slope away from the camera looks shorter still
    p=np.maximum(z(at,1)*FOCAL,0); lean=np.arctan2(p*(1+z(at)),1+p*side); v=(1+z(at))*np.cos(lean)-side*np.sin(lean)
    v=np.minimum(np.minimum.accumulate(v[::-1])[::-1],1); print('squeeze',list(zip(at.tolist(),v.round(2).tolist())))
    return [(0,v[0]*.97)]+list(zip(at.tolist(),v.tolist()))+[(1200,1),(3000,1)]
sc=PchipInterpolator(*zip(*(lie() if AUTO else P.get('bend',[[0,.33],[20,.38],[63,.54],[148,.77],[258,.93],[420,1],[3000,1]] if BENT else [[0,1],[3000,1]]))))
dist=np.linspace(0,2600,2601); arc=np.concatenate([[0],np.cumsum(1/sc(dist[:-1]+.5))])
SP=28.; R=2                                          # units per line gap, supersampling
if HEAD:
    import os; there=os.path.join(os.path.dirname(os.path.dirname(work('x'))),HEAD); hg=json.load(open(there+'/geo.json')); hf=cv2.imread(there+'/flat.png',0)
hidden=[0.]*len(seeds)                               # per staff or TAB: line gaps of its start that are out of sight
def hide():
    """The key signature must land where the page with the full row start has it."""
    u=np.arange(4.9,7.9,1/14); H=[]
    for q in range(0,len(seeds),PER):
        ft,fs,k,a,b,n=rows[N*(q//PER)]; hv=hg['V'][11*min(q//PER,1)]; v=np.arange(-2.5,5,1/14)
        ref=cv2.remap(hf.astype(np.float32),((u*SP-hg['u0'])*R)[None].repeat(len(v),0).astype(np.float32),((hv+v*SP-hg['v0'])*R)[:,None].repeat(len(u),1).astype(np.float32),1); ref=cv2.GaussianBlur(ref,(0,0),1.5)
        r=[]
        for h in np.arange(0,5,.05):
            y=ft(a); xl,xr=XL(y),XR(y); f=(xr-xl)/2500; x=xl+f*np.interp((u-h)/(P['width']-h)*np.interp(2500,dist,arc),arc,dist)
            my=ft(np.maximum(x,a))[None]+v[:,None]*fs(np.maximum(x,a))[None]; c=cv2.remap(norm.astype(np.float32),x[None].repeat(len(v),0).astype(np.float32),my.astype(np.float32),1)
            c=cv2.GaussianBlur(c,(0,0),1.5); r.append(np.corrcoef(c.ravel(),ref.ravel())[0,1] if u[0]>h else -1)
        H.append((np.arange(0,5,.05)[int(np.argmax(r))],max(r)))
    h=np.array([x[0] for x in H]); w=np.array([x[1] for x in H]); q=np.arange(len(h)); print('hidden',h.round(2),'match',w.round(2))
    good=w>.6; p=np.polyfit(q[good],h[good],min(2,good.sum()-1)) if good.any() else [0]
    good&=np.abs(np.polyval(p,q)-h)<.5; h=np.where(good,h,np.polyval(p,q)); return [float(x) for x in np.repeat(h,PER)]
if HEAD: hidden=hide()
def sunk(j):                                         # how much is out of sight grows steadily down the page, also from line to line
    if len(hidden)<4 or not HEAD: return hidden[j//N*PER]
    y=lambda i:float(rows[i][0](1500)); at=[y(N*q+2) for q in range(len(hidden)//PER)]; h=hidden[::PER]; v=y(j)
    if v<=at[0]: return h[0]+(v-at[0])*(h[1]-h[0])/(at[1]-at[0])
    if v>=at[-1]: return h[-1]+(v-at[-1])*(h[-1]-h[-2])/(at[-1]-at[-2])
    return float(PchipInterpolator(at,h)(v))
def curve(U,row,Wd):
    ft,fs,k,a,b,n=row; y=ft(1500); h=sunk([i for i,r in enumerate(rows) if r is row][0])
    for _ in range(4):
        xl,xr=XL(y),XR(y); w=(xr-xl)
        f=w/2500; L=np.interp(w/f,dist,arc)
        x=xr-f*np.interp((1-U)*L,arc,dist); 
        if AUTO=='left': W_=P['width']; x=xl+f*np.interp((U*W_-h)/(W_-h)*L,arc,dist)
        x=np.where(U*(P['width'] if h else 1)<h,xl+(U-(h/P['width'] if h else 0))*w,np.where(U>1,xr+(U-1)*w,x))
        xc=np.clip(x,a,b)
        y=ft(xc)+k*fs(xc)+(x-xc)*(ft(np.clip(xc+1,a,b))-ft(np.clip(xc-1,a,b)))/2
    return x,y
us=np.linspace(-.035,.997 if BENT else 1.035,1000 if HEAD else 260)
C=[curve(us,r,1) for r in rows]; mid=130
def beyond(j):                                       # past the end of a short system the page goes on like the nearest full one
    full=[i for i in range(len(rows)) if not ENDS[i//N] and not STARTS[i//N]]; i=min(full,key=lambda i:(abs(i//N-j//N),abs(i%N-j%N))); x,y=C[j]; a,b=rows[j][3:5]
    if ENDS[j//N]: d=np.interp(b,x,y)-np.interp(b,*C[i]); y=np.where(x>b,np.interp(x,*C[i])+d,y)
    if STARTS[j//N]: d=np.interp(a,x,y)-np.interp(a,*C[i]); y=np.where(x<a,np.interp(x,*C[i])+d,y)
    return x,y
C=[beyond(j) if ENDS[j//N] or STARTS[j//N] else C[j] for j in range(len(rows))]
ym=[c[1][mid] for c in C]; V=[]; 
i=0; v=0; groups=[]
scal=lambda j:(SP/(ym[j+4]-ym[j])*4)
NS=len(seeds)//PER; start=[N*q for q in range(NS)]; sf=[scal(j) for j in start]
for j in range(N*NS):
    if j==0: V.append(0.); continue
    q=j//N; f=sf[q] if (j%N) else (sf[q]+sf[q-1])/2
    V.append(V[-1]+(ym[j]-ym[j-1])*f)
# straighten spacing exactly
for q in range(NS):
    b=q*N; V[b:b+5]=list(np.linspace(V[b],V[b+4],5))
    if not ONE: V[b+5:b+11]=list(np.linspace(V[b+5],V[b+10],6))
V=np.array(V); print(V.round())
X=np.array([c[0] for c in C]); Y=np.array([c[1] for c in C])
# extrapolate above/below
one=NS==1; dT=V[N-1]*(3.5 if ONE else 1.7) if one else V[N]-V[0]; m,mb=P.get('margins',[1.55,.9])    # above / below, in systems
n11=N-1 if one else N; m_=m*(3.5 if ONE else 1.7) if one else m
top=(V[0]-m*dT, X[0]+m_*(X[0]-X[n11]), Y[0]+m_*(Y[0]-Y[n11])*.98)
dB=V[-1]-V[-N]; mb*=dT/dB if ONE else 1      # staff only: both in distances between rows
bot=(V[-1]+mb*dB, X[-1]+mb*(X[-1]-X[-N]), Y[-1]+mb*(Y[-1]-Y[-N]))
V2=np.concatenate([[top[0]],V,[bot[0]]]);X=np.vstack([top[1],X,bot[1]]);Y=np.vstack([top[2],Y,bot[2]])
W=P['width']*SP if 'width' in P else 2394*SP/25.5*np.interp(2500,dist,arc)/2500      # width: staff length in line gaps
uu=np.arange(us[0]*W,us[-1]*W,1/R)/W; vv=np.arange(V2[0]+20,V2[-1],1/R)
def lay(at):
    mx=np.array([np.interp(at,us,r) for r in X]); my=np.array([CubicSpline(us,r)(at) for r in Y])
    mapx=PchipInterpolator(V2,mx,axis=0)(vv).astype(np.float32); mapy=PchipInterpolator(V2,my,axis=0)(vv).astype(np.float32)
    return cv2.remap(norm.astype(np.float32),mapx,mapy,cv2.INTER_CUBIC,borderValue=1)
AT=np.linspace(0,1,1001); EVEN=AT; on=lambda u:np.where((u>0)&(u<1),np.interp(u,AT,EVEN),u)      # place on the even page -> place on the first try
flat=lay(uu)
if P.get('even'):
    for _ in range(2):
        p=heads(np.clip(flat*235,0,255).astype(np.uint8),R,SP,us[0]*W); p=p[p[:,1]>P['even']] if P['even'] is not True else p      # a number: what is narrower is no head but the diamond of a harmonic
        z,k=even(p,W/SP,7.5 if HEAD else 0.)
        if k is None: print('too few note heads to tell the stretch'); break
        print('heads too wide by',[(round(float(a)),round(float(b),2)) for a,b in zip(*k)]); EVEN=on(z); flat=lay(on(uu))
if AUTO=='right':                                     # the shadow of the spine runs down the page: level every column there by its own paper
    from scipy.ndimage import percentile_filter
    x0=int(((P['width']-14)*SP-us[0]*W)*R); part=flat[:,x0:]; small=cv2.resize(part,(part.shape[1]//4,part.shape[0]//16),interpolation=cv2.INTER_AREA)
    paper=cv2.GaussianBlur(percentile_filter(small,70,size=(int(20*SP*R/16)|1,1)),(1,0+31),0); paper=cv2.resize(paper,(part.shape[1],part.shape[0]))
    fade=np.clip(np.arange(part.shape[1])/(4*SP*R),0,1)[None]; flat[:,x0:]=np.minimum(part/np.maximum(paper/np.median(paper[:,:40])*fade+1-fade,.25),1.05)
flat=np.clip(flat*235,0,255).astype(np.uint8)
# staff only: six lines that are not there, close together where the row ends, so that the later steps know rows of eleven
ALL=np.concatenate([np.r_[v,v[4]+SP*(8+.2*np.arange(6))] for v in V.reshape(-1,5)]) if ONE else V
if HEAD:                                              # row starts from the other page: bracket, clef, key signature
    e=int((7.5*SP-us[0]*W)*R); he=int((7.5*SP-hg['u0'])*R); n=min(e,he)
    for q in range(NS):
        v=ALL[11*q:]; a=[v[0]-3*SP,v[0]+7*SP,v[5]-1.2*SP,v[10]+1.5*SP]; p=hg['V'][11*min(q,1):]; b=[p[0]-3*SP,p[0]+7*SP,p[5]-1.2*SP,p[10]+1.5*SP]
        a=[int(round((v-V2[0]-20)*R)) for v in a]; b=[int(round((v-hg['v0'])*R)) for v in b]
        for i in range(3): flat[a[i]:a[i+1],e-n:e]=cv2.resize(hf[b[i]:b[i+1],he-n:he],(n,a[i+1]-a[i]),interpolation=cv2.INTER_LINEAR)
cv2.imwrite(work('flat.png'),flat); print(flat.shape,W)
on_page=lambda E:[None if e is None else float(np.interp(np.mean([(e-XL(y))/(XR(y)-XL(y)) for y in (np.interp(e,*C[N*q]),np.interp(e,*C[N*q+N-1]))]),EVEN,AT)*W) for q,e in enumerate(E)]
geo=dict(W=W,u0=us[0]*W,v0=float(V2[0]+20),V=list(ALL),R=R)
if any(ENDS): geo['ends']=on_page(ENDS)
if any(STARTS): geo['starts']=on_page(STARTS)
if P.get('even'):                                     # how narrow the photo is at each place next to how tall it is there: thin upright strokes come out paler where it is squeezed
    z=on(np.linspace(0,1,101)); a=np.array([np.interp(z,us,r) for r in X[1:-1]]); b=np.array([CubicSpline(us,r)(z) for r in Y[1:-1]])
    wide=np.hypot(np.gradient(a,axis=1),np.gradient(b,axis=1))*100/W; tall=np.hypot(a[-1]-a[0],b[-1]-b[0])/(V[-1]-V[0])
    geo['squeeze']=np.median(wide/tall,0).round(3).tolist(); print('squeezed to',geo['squeeze'][::10])
json.dump(geo,open(work('geo.json'),'w'))
cv2.imwrite(work('flat_s.jpg'),cv2.resize(flat,None,fx=1600/flat.shape[0],fy=1600/flat.shape[0],interpolation=cv2.INTER_AREA))
