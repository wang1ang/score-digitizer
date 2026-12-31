"""Step 2: flat page -> vector paths (path.json). Symbols are traced; staff lines, bar lines, stems and beams are redrawn straight."""
import cv2,numpy as np,json,time
from multiprocessing import get_context
from dirt import dirt
from page import PAGE,work
from scipy.ndimage import gaussian_filter1d,median_filter,binary_dilation
S=.2
def trace(a):
    y0,c=a
    import potrace
    p=lambda q:f'{q.x*S:.2f} {(q.y+y0)*S:.2f}'
    d=[]
    for cu in potrace.Bitmap(~c.astype(bool)).trace(turdsize=40,alphamax=1.0,opttolerance=.4):
        d.append('M'+p(cu.start_point))
        for g in cu.segments:
            d.append(f'L{p(g.c)}L{p(g.end_point)}' if g.is_corner else f'C{p(g.c1)} {p(g.c2)} {p(g.end_point)}')
        d.append('Z')
    return ''.join(d)
def trace_all(c):
    """trace a whole page in bands, cut only on blank rows"""
    blank=np.flatnonzero(c.sum(1)==0); cuts=[0]
    for want in np.linspace(0,len(c),9)[1:-1]:
        q=int(blank[abs(blank-want).argmin()])
        if q>cuts[-1]: cuts.append(q)
    with get_context('fork').Pool(4) as p: return ''.join(p.map(trace,[(a,c[a:e]) for a,e in zip(cuts,cuts[1:]+[len(c)])],chunksize=1))
if __name__=='__main__':
    t=time.time(); PV=PAGE['vectorize']
    f=cv2.imread(work('flat.png'),0); geo=json.load(open(work('geo.json'))); V=geo['V'];R=geo['R']; k=8977/1600
    FAT=4 if PAGE['dewarp'].get('zoom',1)>1 else 0      # small print enlarged: all thin lines are thicker by this
    BENT='spine' in PAGE['dewarp']                      # the right edge is lost in the spine: dark and stretched, its last bar line is drawn, not found
    if BENT: f=cv2.copyMakeBorder(f,0,0,0,int(42*k),cv2.BORDER_CONSTANT,value=235)
    yy=lambda v:(v-geo['v0'])*R; NS=len(V)//11; ONE=PAGE.get('staff_only'); M=5 if ONE else 11      # staff only: lines 6 to 11 of a row are not printed, they only tell where the row ends
    if 'heading' in PV:                                  # x, y of the left end of the long line under the title, x of its right end: what is up there is far from the staves and came out wavy; make that line straight
        a_,y_,b_=[int(v*k) for v in PV['heading']]; top=[]; z=cv2.GaussianBlur(f,(9,3),0).astype(int)
        for x in range(a_+10,b_): c=z[int(y_)-12:int(y_)+13,x]; y_+=.3*(int(c.argmin())-12) if c.min()<c.max()-40 else 0; top.append(y_)
        up=np.interp(np.arange(f.shape[1]),np.arange(a_+10,b_),gaussian_filter1d(top,40)); up-=np.median(up); Y=np.arange(len(f)); fade=np.interp(Y,[top[0]+400,(V[0]-geo['v0'])*R-600],[1,0])[:,None]
        f=cv2.remap(f,np.tile(np.arange(f.shape[1],dtype=np.float32),(len(f),1)),(Y[:,None]+up*fade).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    H,Wf=f.shape; xL=int(round((0-geo['u0'])*R)); xR=int(1042*k) if BENT else int(round((geo['W']-geo['u0'])*R))+3
    XE=[xR if e is None else int(round((e-geo['u0'])*R))+3 for e in geo.get('ends') or [None]*NS]      # right end of each system
    XS=[xL if e is None else int(round((e-geo['u0'])*R)) for e in geo.get('starts') or [None]*NS]      # and its left end
    E=lambda v,q=None:int(v*k) if BENT else (xR if q is None else XE[q])-10              # right limit of what can be read
    # second pass: measure leftover bend of each staff / tab and shift columns
    g=255-cv2.blur(f,(41,3)).astype(np.float32)
    if FAT:                                              # a TAB taken one line too high (or low): one outer line is blank and there is one more beyond the other end
        for q in range(NS):
            tv=V[q*11+5:q*11+11]; d=(tv[5]-tv[0])/5; xs=np.arange(int(60*k),E(1000,q),20); seen=lambda v:np.median(g[int(yy(v))-16:int(yy(v))+17][:,xs].max(0)-np.median(g[int(yy(v))-30:int(yy(v))+31][:,xs],0))
            z=[seen(v) for v in (tv[0]-d,*tv,tv[5]+d)]; m=np.median(z)/2
            for sg,on,off in ((1,z[7],z[1]),(-1,z[0],z[6])):
                if on>m>off: print('  TAB moved by a line, system',q+1,sg); V[q*11+5:q*11+11]=[v+sg*d for v in tv]
    dy=[];an=[]
    for q in range(NS):
        cols=np.arange(int(40*k),E(1012,q),20)
        for lo,n in ((0,5),(5,6))[:1 if ONE else 2]:
            ys=[yy(v) for v in V[q*11+lo:q*11+lo+n]]; o=np.arange(-24,25)
            sc=np.array([sum(g[(np.array(y+o)).astype(int)][:,cols] for y in ys)])[0]  # offsets x cols
            sc=gaussian_filter1d(sc,2,axis=1); r=o[sc.argmax(0)].astype(float)
            if XS[q]>xL: r[cols<XS[q]]=np.median(r[cols>=XS[q]][:9])
            r=cv2.medianBlur(r.astype(np.float32).reshape(1,-1),5).ravel(); r=gaussian_filter1d(r,3)
            gp=[int(v*k) for v in PV.get('gaps',{}).get(str(q+1),[])]; row_=np.interp(np.arange(Wf),cols,r)
            for a_,b_ in zip(gp[1::2],gp[2::2]+[E(1012,q)]):      # what stands after a gap was followed across the gap, maybe onto the next line: measure it by itself, up to one line off
                m=(cols>a_+20)&(cols<b_); d=ys[1]-ys[0]; o=np.arange(-int(d*1.35),int(d*1.35)+1); sc=np.array([sum(g[(np.array(y+o)).astype(int)][:,cols[m]] for y in ys)])[0]; sc=gaussian_filter1d(sc,2,axis=1); w_=o[sc.mean(1).argmax()]
                near=abs(o-w_)<26; r2=o[near][sc[near].argmax(0)].astype(np.float32); r2=gaussian_filter1d(cv2.medianBlur(r2.reshape(1,-1),5).ravel(),1); row_[(a_+gp[0])//2:]=np.interp(np.arange((a_+gp[0])//2,Wf),cols[m],r2); print('  after the gap',q+1,lo,r2.min().round(1),r2.max().round(1))
            dy.append(row_); an.append((ys[0]+ys[-1])/2)
            print(q,lo,'bend px',r.min().round(1),r.max().round(1))
    dy=np.array(dy); an=np.array(an); Y=np.arange(H)
    # piecewise: constant inside each staff, linear between
    A=[];B=[]
    for i in range(len(an)):
        n=5 if ONE or i%2==0 else 6; h=(28*4 if n==5 else 35*5)*R/2
        A+= [an[i]-h-40,an[i]+h+40]; B+=[dy[i],dy[i]]
    A=[an[0]-1100]+A; B=[dy[0]*0]+B
    A=np.array(A);B=np.array(B); idx=np.clip(np.searchsorted(A,Y)-1,0,len(A)-2); w=np.clip((Y-A[idx])/(A[idx+1]-A[idx]),0,1)[:,None]
    sh=B[idx]*(1-w)+B[idx+1]*w
    f=cv2.remap(f,np.tile(np.arange(Wf,dtype=np.float32),(H,1)),(Y[:,None]+sh).astype(np.float32),cv2.INTER_CUBIC)
    def together(v):
        """the middle line of the staff at each place, over the places where any was found"""
        n=(~np.isnan(v)).sum(0); m=np.nanmedian(np.where(n>0,v,0),0); m[n<3]=np.nan; i=np.arange(len(m)); g=~np.isnan(m)
        return median_filter(np.interp(i,i[g],m[g]),7,mode='nearest') if g.any() else np.zeros(len(m))
    def runs(ink,y,x,rad,mt=10):
        """thin run (a line, not a symbol) nearest y in column x"""
        c=ink[y-rad-12:y+rad+13,x]; e=np.flatnonzero(np.diff(np.concatenate([[0],c,[0]]).astype(np.int8)))
        best=None
        for a,b_ in zip(e[::2],e[1::2]):
            m=(a+b_-1)/2-rad-12
            if b_-a<=mt and abs(m)<=rad and (best is None or abs(m)<abs(best[0])): best=(m,y-rad-12+a,y-rad-12+b_)
        return best
    cols=np.arange(Wf); PALE=10**9; ramp=150              # what is darker than ramp is ink; next to the spine the photo is squeezed and thin strokes come out pale
    if BENT: ramp=np.interp(cols,[985*k,1000*k],[150,163])[None]
    elif 'edge_level' in PV: PALE=xR-450; ramp=np.interp(cols,[xR-450,xR-250],[150,PV['edge_level']])[None].astype(np.float32)
    elif 'squeeze' in geo:                                # as much paler as it is squeezed
        u=(cols/R+geo['u0'])/geo['W']; ramp=np.where(u>.6,np.clip(235-85/.72*np.interp(u,np.linspace(0,1,len(geo['squeeze'])),geo['squeeze']),150,180),150)[None].astype(np.float32)
        if ramp.max()>165: PALE=int(np.argmax(ramp[0]>160))
    EDGE=xR-170 if not BENT and 'bend' in PAGE['dewarp'] else 10**9      # beyond PALE and EDGE only lines are left; stretched next to the spine, they are thicker
    LY=[[int(round(yy(v))) for v in V[q*11:q*11+11]] for q in range(NS)]
    if FAT:                                              # out of focus even the staff lines are pale there, and the stems are gone: as much paler as the lines are, row by row and place by place
        b=cv2.GaussianBlur(f,(0,0),2.2); at=np.arange(xL+20,xR-300,150); dim=np.array([np.interp(cols,at+150,gaussian_filter1d([np.median([np.median(b[y-16:y+17,x:x+300].min(0)) for y in L]) for x in at],1)) for L in LY])
        more=np.clip((dim-125)*1.2,0,35)
        if more.max()>3:
            print('  pale rows:',*(f'{q+1}: +{m.max():.0f}' for q,m in enumerate(more) if m.max()>3)); Y_=np.arange(H); mid=[(L[0]+L[10])/2 for L in LY]
            i=np.clip(np.searchsorted(mid,Y_)-1,0,NS-2); w=np.clip((Y_-np.take(mid,i))/(np.take(mid,i+1)-np.take(mid,i)),0,1)[:,None].astype(np.float32); more=more.astype(np.float32)
            ramp=np.maximum(ramp,150+more[i]*(1-w)+more[i+1]*w)
    thr=lambda f:(cv2.GaussianBlur(f,(0,0),2.2)<ramp).astype(np.uint8)
    Wf=f.shape[1]
    for it in range(4 if FAT else 2):
        i0=thr(f); ay=[];ad=[]; worst=0
        for q in range(NS):
            cs=np.arange(XS[q]+10,E(1010,q),6)
            found=np.array([[b_[0] if b_ else np.nan for x in cs for b_ in [runs(i0,y,x,16,17 if x>EDGE else 14 if x>PALE or ONE else 10+FAT)]] for y in LY[q][:M]])
            for lo,hi in ((0,5),(5,11))[:1 if ONE else 2] if FAT or ONE else ():  # the lines of a staff bend together: where one leaves the others for a short way it is the arm of an x or a slur that was followed (small print: a thick line and a thin arm look alike)
                all_=together(found[lo:hi]); own=found[lo:hi]-all_; usual=np.array([median_filter(np.interp(cs,cs[~np.isnan(o)],o[~np.isnan(o)]) if (~np.isnan(o)).any() else o,151,mode='nearest') for o in own])
                found[lo:hi][binary_dilation(np.abs(own-usual)>(3 if it==0 else 2),np.ones((1,13)))]=np.nan      # with what leads up to it
            for y,z in zip(LY[q],found):
                on=~np.isnan(z); mx=cs[on]; md=z[on].astype(np.float32)
                z=cv2.medianBlur(np.interp(cs,mx,md).astype(np.float32).reshape(1,-1),5).ravel(); cut=[0]+[int(np.searchsorted(cs,v*k)) for v in PV.get('gaps',{}).get(str(q+1),[])]+[len(cs)]
                for a_,b_ in zip(cut,cut[1:]): z[a_:b_]=gaussian_filter1d(z[a_:b_],5 if it<2 else 2)      # what stands after a gap bends on its own
                worst=max(worst,np.abs(z).max()); ay.append(y); ad.append(np.interp(np.arange(Wf),cs,z))
        print('pass',it,'largest line deviation px',round(float(worst),1),'(line gap 56)')
        ad=np.array(ad); i=np.clip(np.searchsorted(ay,Y)-1,0,len(ay)-2); ay=np.array(ay)
        w=np.clip((Y-ay[i])/(ay[i+1]-ay[i]),0,1)[:,None]; sh=ad[i]*(1-w)+ad[i+1]*w
        sh[:int(ay[0]-600)]=0
        f=cv2.remap(f,np.tile(np.arange(Wf,dtype=np.float32),(H,1)),(Y[:,None]+sh).astype(np.float32),cv2.INTER_CUBIC)
    if PV.get('upright'):                                # stems and bar lines lean on a bowed page: measure the lean along each system and shear it away
        i0=thr(f); ym=[(L[0]+L[10])/2 for L in LY]; sl=[]
        for q,L in enumerate(LY):
            r0=max(0,L[0]-400); z=i0[r0:L[10]+30]; wide=cv2.morphologyEx(z,cv2.MORPH_OPEN,np.ones((1,18),np.uint8)); thin=cv2.morphologyEx(z&~wide&1,cv2.MORPH_CLOSE,np.ones((25,1),np.uint8))
            n_,l_,s_,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(cv2.dilate(thin,np.ones((1,5),np.uint8)),cv2.MORPH_OPEN,np.ones((48,1),np.uint8))); P=[]
            for i in range(1,n_):
                x,y,w,h,_a=s_[i]
                if h<110 or not xL-20<x<xR+20: continue
                m=l_[y:y+h,x:x+w]==i; ys=np.flatnonzero(m.any(1)); xs=np.array([np.flatnonzero(m[j]).mean() for j in ys]); g_=np.polyfit(ys,xs,1)
                if np.percentile(abs(xs-np.polyval(g_,ys)),80)<2 and abs(g_[0])<.07: P.append((x+w/2,g_[0],h))
            P=np.array(P); near=lambda x,r:P[np.argsort(abs(P[:,0]-x))[:r]]
            P=np.array([p for p in P if abs(p[1]-np.median(near(p[0],7)[:,1]))<.012]); X_=np.arange(Wf); W_=np.exp(-((X_[:,None]-P[:,0])/(45*k))**2/2)*P[:,2]+1e-12
            sl.append((W_*P[:,1]).sum(1)/W_.sum(1)); print('system',q+1,'lean',sl[-1][xL:xR].min().round(3),sl[-1][xL:xR].max().round(3))
        A=[];B=[]                                        # inside a system a straight shear, between systems from one to the next
        for q,L in enumerate(LY):
            for y in (L[0]-300,L[10]+60): A.append(y); B.append(sl[q]*(y-ym[q]))
        A=np.array(A,float);B=np.array(B); i=np.clip(np.searchsorted(A,Y)-1,0,len(A)-2); w=np.clip((Y-A[i])/(A[i+1]-A[i]),0,1)[:,None]
        f=cv2.remap(f,(np.arange(Wf)[None,:]+B[i]*(1-w)+B[i+1]*w).astype(np.float32),np.tile(Y[:,None].astype(np.float32),(1,Wf)),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    if FAT:                                              # the line at the left of each system leans or stands off where the page bows: bring it upright to where it is drawn, and what is beside it along
        i0=thr(f); A=[];B=[]
        for q,L in enumerate(LY):
            P=[]
            for y in range(L[4]+40,L[5]-40,3):
                e=np.flatnonzero(np.diff(np.concatenate([[0],i0[y,max(0,xL-110):xL+60],[0]]).astype(np.int8))); z=[(a_+b_)/2+max(0,xL-110) for a_,b_ in zip(e[::2],e[1::2]) if b_-a_<=17]      # thin; the bracket left of it is thick
                if z: P.append((y,min(z,key=lambda v:abs(v-xL))))
            P=np.array(P or [(0,xL)],float); g_=np.polyfit(P[:,0],P[:,1],1) if len(P)>40 else [0,xL]
            if len(P)>40: P=P[abs(P[:,1]-np.polyval(g_,P[:,0]))<6]; g_=np.polyfit(P[:,0],P[:,1],1) if len(P)>40 else [0,xL]
            for y in (L[0]-60,L[10]+60): A.append(y); B.append(np.polyval(g_,y)-xL)
            if max(map(abs,B[-2:]))>6: print('  left edge moved, system',q+1,np.round(B[-2:],1))
        X_=np.arange(Wf); f=cv2.remap(f,(X_[None,:]+np.interp(Y,A,B)[:,None]*np.interp(X_,[xL+10,xL+500],[1,0])).astype(np.float32),np.tile(Y[:,None].astype(np.float32),(1,Wf)),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    b=cv2.GaussianBlur(f,(0,0),2.2)
    x0,y0,x1,y1=[int(v*k) for v in PV['crop']]
    ink=(b<ramp).astype(np.uint8)
    ink[:,:x0]=0;ink[:y0]=0;ink[y1:]=0;ink[:,x1:]=0
    for a_,b_,c_,d_ in PV.get('erase',[]): ink[int(b_*k):int(yy(V[0]-70)) if d_ is None else int(d_*k),int(a_*k):int(c_*k)]=0      # null: down to the first system
    for a_,b_,c_,d_,e_ in PV.get('copy',[]): a_,b_,c_,d_,e_=[int(v*k) for v in (a_,b_,c_,d_,e_)]; ink[e_:e_+d_-b_,a_:c_]=ink[b_:d_,a_:c_]      # a sign spoilt by shadow: the same one from another row, put at height e
    RULED=[[int(v*k) for v in q] for q in PV.get('lines',[])]      # thin lines outside the staves (repeat brackets), level or upright: redrawn straight
    for a_,b_,c_,d_ in RULED: ink[min(b_,d_)-16:max(b_,d_)+17,min(a_,c_)-16:max(a_,c_)+17]=0
    xe=int(1011*k) if BENT else xR+1
    if BENT: ink[:,xe:]=0
    def mend(ink,y,a,e):
        """where a slur or a circle lies on a line it was wiped out with it: join its two ends again, along the curve they are on"""
        def stroke(x,sg):                                # height, slope and thickness of a thin stroke that ends at column x
            P=[]; c=None
            for X_ in range(x,x+sg*26,sg):
                v=np.flatnonzero(ink[y-45:y+46,X_])
                if not len(v): break
                if c is None: c=v[np.abs(v-45).argmin()]
                p=v[np.abs(v-c).argmin()]
                if abs(p-c)>9: break
                t_=u_=p
                while t_>0 and ink[y-45+t_-1,X_]: t_-=1
                while u_<90 and ink[y-45+u_+1,X_]: u_+=1
                if u_-t_>22:
                    if len(P)<8: return None
                    break
                c=(t_+u_)/2; P.append((X_,c-45,u_-t_+1))
            if len(P)<8: return None
            P=np.array(P,float); P=P[2:]; f_=np.polyfit(P[:,0],P[:,1],1); return np.polyval(f_,x),f_[0],min(12,np.median(P[:,2])/np.hypot(1,f_[0])),len(P)
        near=ink[y-13:y+14].any(0); z=np.flatnonzero(near[a:e])+a
        for l_,r_ in zip(z[:-1],z[1:]):
            if not 4<r_-l_<230: continue
            A=stroke(l_,-1); B=stroke(r_,1)
            if not A or not B: continue
            w=r_-l_; c=(B[0]-A[0])/w; lo,hi=sorted((A[1],B[1]))
            if not lo-.07<c<hi+.07 or max(abs(A[1]),abs(B[1]))>1.3 or max(abs(A[0]),abs(B[0]))>16: continue
            u=np.linspace(0,1,w+1); h=(2*u**3-3*u**2+1)*A[0]+(u**3-2*u**2+u)*w*A[1]+(3*u**2-2*u**3)*B[0]+(u**3-u**2)*w*B[1]
            if np.abs(h).max()>20: continue
            off=np.abs(h)>8                                  # beside the line the photo must show it: two crosses next to each other have arms that point at one another (short ones: a circle or a slur goes on)
            if off.sum()>5 and min(A[3],B[3])<20 and pre[np.round(y+h[off]).astype(int),np.arange(l_,r_+1)[off]].mean()<.6: continue
            for X_,c_,t_ in zip(range(l_,r_+1),h,A[2]+(B[2]-A[2])*u): ink[int(round(y+c_-t_/2)):int(round(y+c_+t_/2)),X_]=1
    BARS=[]; pre=ink.copy(); THIN=10
    for q in range(NS):
        xb=XE[q]; ends=LY[q]; own=[]
        for y in ends[:M]:
            if FAT:                                      # how thick this very line is, from place to place: what is thicker or lies beside it is a slur or a circle on it
                z=np.array([(x,u[2]-u[1]) for x in range(xL+4,xb+1,3) for u in [runs(ink,y,x,3,16)] if u]).reshape(-1,2); G_=np.arange(0,Wf,100)
                g=[(c_,np.percentile(z[m,1],40)) for c_ in G_ for m in [abs(z[:,0]-c_)<500] if m.sum()>40] or [(0,8)]; fat=np.interp(cols,*zip(*g)); print('  line',q+1,y,'thick',fat.min().round(1),fat.max().round(1),len(z))
                z=np.array([(x,(u[1]+u[2]-1)/2,u[2]-u[1]) for x in range(xL+4,xb+1) for u in [runs(ink,y,x,4,16)] if u and u[2]-u[1]<=fat[x]+2] or [(0,y,8)],np.float32)
                from scipy.ndimage import median_filter
                mid=np.interp(cols,z[:,0],median_filter(z[:,1],61)); half=np.interp(cols,z[:,0],median_filter(z[:,2],61))/2
            if ONE:                                      # lines differ in thickness from row to row and place to place: a little thicker than usual here is still the line
                z=np.array([(x,u[2]-u[1]) for x in range(XS[q]+4,xb+1,3) for u in [runs(ink,y,x,4,16)] if u]).reshape(-1,2); g=[(c_,np.median(z[m,1])) for c_ in np.arange(0,Wf,100) for m in [abs(z[:,0]-c_)<400] if m.sum()>40] or [(0,9)]; fat=np.interp(cols,*zip(*g))
                z=np.array([(x,(u[1]+u[2])/2) for x in range(XS[q]+4,xb+1) for u in [runs(ink,y,x,4,int(fat[x]+2))] if u] or [(0,y)],np.float32); from scipy.ndimage import median_filter; mid=np.interp(cols,z[:,0],median_filter(z[:,1],61))
            if ONE:                                      # from sign to sign: the line goes, with the corners that fill up where it meets a sign. A stretch thicker than the line all along, between two sides that belong together, is the sign's own: the round of a 0, the top of a whole note
                low,over=np.zeros((2,Wf)); cut={}
                for x in range(XS[q]-6,min(xe,xb+1)):
                    u=runs(ink,y,x,4,int(fat[x]+7))
                    if u: cut[x]=u; low[x]=max(mid[x]-fat[x]/2-u[1],u[2]-mid[x]-fat[x]/2)<4; over[x]=u[2]-u[1]-fat[x]
                e_=np.flatnonzero(np.diff(np.r_[0,low,0]))
                for a_,b_ in zip(e_[::2],e_[1::2]):
                    w_=b_-a_
                    if w_<110 and all(ink[y-4:y+5,v].any() for v in(a_-1,min(b_,Wf-1))) and np.median(over[a_+w_//4:b_-w_//4] if w_>7 else over[a_:b_])>(1.3 if w_>22 else .8): own.append((y,a_,b_,{x:cut[x] for x in range(a_,b_)})); continue
                    for x in range(a_,b_): ink[cut[x][1]:cut[x][2],x]=0
            for x in range(XS[q]+4,min(xe,xb+1)) if not ONE else ():
                if FAT:
                    u=runs(ink,y,x,4,int(round(half[x]*2))+3)
                    if u: ink[u[1]:u[2],x]=0; continue
                    col=pre[y-80:y+81,x]; c_=int(round(mid[x]))-y+80; t_=int(np.floor(mid[x]-half[x]+.5))-y+80; e_=int(np.ceil(mid[x]+half[x]-.5))-y+80      # the line's own top and bottom here
                    if not col[c_]: continue
                    a_=c_-np.argmin(col[c_::-1]) if not col[:c_+1].all() else -1; b_=c_+np.argmin(col[c_:]) if not col[c_:].all() else 161      # ink from a_+1 to b_-1
                    up,dn=t_-a_-1,b_-1-e_                 # how far a sign stands out above and below the line
                    if up<4 and dn<4: ink[y-80+a_+1:y-80+b_,x]=0
                    elif dn<4: ink[y-80+max(t_+(2 if up>25 else 0),a_+1+THIN):y-80+b_,x]=0      # it only touches the line from one side: the line's share goes
                    elif up<4: ink[y-80+a_+1:y-80+min(e_+1-(2 if dn>25 else 0),b_-THIN),x]=0
                    continue
                u=runs(ink,y,x,9,20) if x>EDGE else runs(ink,y,x,5,14) if x>PALE else runs(ink,y,x,3) if x<985*k or not BENT else runs(ink,y,x,9,15)
                if u: ink[u[1]:u[2],x]=0
            if FAT:                                      # a slanted stroke crosses the line at a slant: what lies between its two halves is its own
                xs=np.arange(xL+20,xb-20); t_=np.floor(mid[xs]-half[xs]+.5).astype(int)-2; e_=np.ceil(mid[xs]+half[xs]-.5).astype(int)+2; add=np.zeros((61,Wf),np.uint8); up=np.zeros(Wf,bool); dn=up.copy(); up[xs]=ink[t_,xs]>0; dn[xs]=ink[e_,xs]>0; n_=e_-t_
                for sl in np.arange(-1.1,1.15,.1):
                    d_=np.round(sl*n_).astype(int); m_=up[xs]&dn[xs+d_]
                    for x,w_,dx in zip(xs[m_],n_[m_],d_[m_]): i=np.arange(w_+1); add[t_[x-xs[0]]-y+30+i,x+np.round(dx*i/w_).astype(int)]=1
                ink[y-30:y+31]|=add&pre[y-30:y+31]
                mend(ink,y,int(92*k),xb-14)
            gap=[int(v*k) for v in PV.get('gaps',{}).get(str(q+1),[])]      # nothing is printed here, the row goes on after it (the coda)
            for a_,b_ in zip([XS[q]-2]+gap[1::2],gap[::2]+[xb]): BARS.append(((a_,b_),(y-2,y+3)))
        while own:                                       # its two sides belong together without it, or it joins two signs that only stand close
            drop=[]
            for k_,(y,a_,b_,c_) in enumerate(own):
                w_=ink[y-160:y+161,a_-150:b_+150].copy(); w_[130:191,150:150+b_-a_]=0; l_=cv2.connectedComponents(w_)[1]; at=[set(l_[156:165,v])-{0} for v in(149,150+b_-a_)]
                if not at[0]&at[1]: drop.append(k_)
            if not drop: break
            for k_ in drop[::-1]:
                for x,u in own.pop(k_)[3].items(): ink[u[1]:u[2],x]=0
        if ONE: z=pre[ends[0]-60:ends[4]+61]; ink[ends[0]-60:ends[4]+61]|=cv2.morphologyEx(z,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))      # a head keeps the edge that lay along a line
        joined=not ONE and (f[ends[4]+20:ends[5]-20,xb-14:xb+9].min(1)<np.broadcast_to(ramp,f.shape)[ends[4]+20,min(xb,Wf)-1]).mean()>.8      # bar lines run through from the staff to the TAB
        for t0_,t1_ in ((ends[0],ends[10]),) if joined else ((ends[0],ends[4]),(ends[5],ends[10]))[:1 if ONE else 2]: BARS.append(((xb-6,xb),(t0_-2,t1_+3)))
        lo=int(yy(V[q*11+10]+18)); hi=int(yy(V[(q+1)*11]-75)) if q<NS-1 else H
        if BENT: ink[lo:hi,int(1005*k):]=0
        if joined: ink[ends[0]-3:ends[10]+4,xb-14:xb+9]=np.where(pre[ends[0]-3:ends[10]+4,xb-22:xb-15].any(1)[:,None],ink[ends[0]-3:ends[10]+4,xb-14:xb+9],0)
        if EDGE<xR:
            if not ONE: ink[ends[5]-12:ends[10]+13,xR-40:]=0
            z=ink[ends[0]-12:ends[4]+13,xR-14:]; z[cv2.morphologyEx(z,cv2.MORPH_OPEN,np.ones((25,1),np.uint8))>0]=0      # the last bar line is redrawn
    ink[dirt(ink,LY,xL,XE,(x0,y0,x1,y1))]=0
    n,l,s,_=cv2.connectedComponentsWithStats(ink,connectivity=8)
    lut=np.ones(n,np.uint8); lut[0]=0; lut[s[:,4]<60]=0
    for i in range(1,n):
        cy=s[i,1]+s[i,3]/2
        if BENT and s[i,4]<420 and s[i,3]<16 and s[i,0]>975*k and min(abs(cy-y) for q in LY for y in q)<13: lut[i]=0
    ink=lut[l]
    # rejoin tie ends cut by line removal
    ad_=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,31),np.uint8))&pre&~ink&1
    n_,l_,s_,_=cv2.connectedComponentsWithStats(ad_)
    def tall(x,y):
        c=ink[:,x]; z=[v for v in range(y-4,y+5) if c[v]]
        if not z: return 0
        a=e=z[0]
        while c[a-1]: a-=1
        while c[e+1]: e+=1
        return e-a+1
    for i in range(1,n_):
        x,y,w,h,_a=s_[i]; yc=int(y+h/2)
        if ONE and w>22 and any(abs(yc-v)<9 for q in LY for v in q[:5]):      # as level as the staff line it lies on: a piece of that line between two signs. A tie runs through at a slant
            z=np.array([np.flatnonzero(l_[y:y+h,X]==i).mean() for X in range(x,x+w)])
            if abs(np.polyfit(np.arange(w),z,1)[0])<.12: continue
        if max(tall(x-3,yc),tall(x+w+2,yc))<=18: ink[l_==i]=1 
    before=ink.copy(); POLY=[]; BEAMS=[]; HW=2.5
    rect=lambda a,t_,e,u_:POLY.append([(a,t_),(e,t_),(e,u_),(a,u_)])
    def hrun(row,x,tol):
        z=np.flatnonzero(row[x-tol:x+tol+1])
        if not len(z): return None
        p=x-tol+z[np.abs(z-tol).argmin()]; a=p; e=p
        while row[a-1]: a-=1
        while row[e+1]: e+=1
        return a,e+1
    for a_,b_,c_,d_ in RULED: rect(min(a_,c_)-HW,min(b_,d_)-HW,max(a_,c_)+HW,max(b_,d_)+HW)
    nst=nbm=nbar=0; GEOM=[]
    for q in range(NS):
        L=LY[q]; r0=max(0,L[0]-PV.get('above',260)); r1=L[10]+(150 if FAT else 30); Z=ink[r0:r1]          # view into ink
        base=Z.copy()
        for y in L[:M]: base[y-r0-3:y-r0+4,xL:xR]=1
        ok=np.zeros(Wf,bool); ok[int(92*k):E(1012,q)]=1
        for a_,e_ in PV.get('skip_stems',{}).get(str(q+1),[]): ok[int(a_*k):int(e_*k)]=0
        def bars_y(t_,u_):
            for i,j in ((0,4),(5,10),(0,10))[:1 if ONE else 3]:
                if abs(t_-L[i])<26 and abs(u_-L[j])<26: return i,j
        # thick repeat bar
        th=cv2.morphologyEx(base,cv2.MORPH_OPEN,np.ones((180,18),np.uint8)); n_,l_,s_,_=cv2.connectedComponentsWithStats(th)
        for i in range(1,n_):
            x,y,w,h,_a=s_[i]
            if x<int(80*k) or w>60: continue
            bj=bars_y(y+r0,y+h+r0)
            if FAT and not bj and (h>L[5]-L[0] or x+w>xR-40 and h>L[4]-L[0]): bj=(0,10); y,h=L[0]-r0,L[10]-L[0]      # an end is broken; at the right edge only a piece of it may be left
            if not bj: continue
            e=14 if FAT and x+w>xR-40 else 3; Z[max(0,y-6):y+h+6,x-e:x+w+3]=0; base[y:y+h,x-e:x+w+3]=0      # at the edge of the page it leans
            rect(x,L[bj[0]]-2,x+w,L[bj[1]]+3); nbar+=1
        # beams and the bracket line of the 1st ending
        bm=[]
        op=cv2.morphologyEx(Z,cv2.MORPH_OPEN,np.ones((1,110),np.uint8)); n_,l_,s_,_=cv2.connectedComponentsWithStats(cv2.dilate(op,np.ones((7,1),np.uint8)))
        for i in range(1,n_):
            x,y,w,h,_a=s_[i]
            if w<140 or x<int(92*k): continue
            xs=np.arange(x+12,x+w-12,3); m=(l_[:,xs]==i)
            mid=(m*np.arange(Z.shape[0])[:,None]).sum(0)/np.maximum(m.sum(0),1); P=[]
            for X_,yc in zip(xs,mid):
                yc=int(round(yc)); col=Z[:,X_]
                if not col[yc]: continue
                a_=yc;e_=yc
                while a_>0 and col[a_-1]: a_-=1
                while e_<len(col)-1 and col[e_+1]: e_+=1
                P.append((X_,(a_+e_)/2,e_-a_+1))
            P=np.array(P,float)
            if len(P)<20: continue
            T_=np.median(P[:,2]); P=P[np.abs(P[:,2]-T_)<5]
            if len(P)<15 or T_>37 or 10<=T_<20: continue      # 10-20 thick: a slur
            f1=np.polyfit(P[:,0],P[:,1],1); res=P[:,1]-np.polyval(f1,P[:,0]); f1=np.polyfit(P[np.abs(res)<5,0],P[np.abs(res)<5,1],1)
            if T_<10: 
                if y+r0>L[0]-60 or FAT and w<300: continue      # short: the frame round a letter
                if abs(np.polyfit(P[:,0]-x-w/2,P[:,1],2)[0])*w*w/4>6: continue      # bows in the middle: a flat tie
                f1=np.array([0,np.polyval(f1,x+w/2)]); T_=5
            bm.append(dict(a=x,e=x+w,f=f1,t=T_,h=T_>=10))
        bm=[b_ for b_ in bm if b_['h'] or not any(o is not b_ and not o['h'] and abs(o['a']-b_['a'])<20 and abs(o['e']-b_['e'])<20 for o in bm)]      # top and bottom of the frame round a letter
        # short beams (two sixteenths, or the inner beam of a group): only next to a parallel one, so nothing else is taken for one
        op=cv2.morphologyEx(Z,cv2.MORPH_OPEN,np.ones((8,70),np.uint8)); n_,l_,s_,_=cv2.connectedComponentsWithStats(op); sb=[]
        for i in range(1,n_):
            x,y,w,h,_a=s_[i]
            if w<78 or x<int(92*k) or h>75+w*.45: continue
            P=[]
            for X_ in range(x+6,x+w-6,2):
                v=np.flatnonzero(l_[y:y+h,X_]==i)
                if not len(v): continue
                a_=e_=y+int(v.mean()); col=Z[:,X_]
                if not col[a_]: continue
                while a_>0 and col[a_-1]: a_-=1
                while e_<len(col)-1 and col[e_+1]: e_+=1
                if e_-a_<42: P.append((X_,(a_+e_)/2,e_-a_+1))
            if len(P)<w*.25: continue
            P=np.array(P,float); T_=np.median(P[:,2]); P=P[np.abs(P[:,2]-T_)<5]
            if len(P)<w*.2 or not 20<=T_<=36: continue
            f1=np.polyfit(P[:,0],P[:,1],1)
            if np.percentile(np.abs(P[:,1]-np.polyval(f1,P[:,0])),80)>2.5 or abs(f1[0])>.45: continue
            if any(o['h'] and o['a']-14<x+w/2<o['e']+14 and abs(np.polyval(o['f'],x+w/2)-np.polyval(f1,x+w/2))<20 for o in bm): continue
            b_=dict(a=x,e=x+w,f=f1,t=T_,h=True)
            if w<150: sb.append(b_)
            elif abs(f1[0])>.18 and len(P)>w*.3: bm.append(b_); print('  steep beam, system',q+1,'x',int(x/k),'y',int((P[0,1]+r0)/k))
        for b_ in sb:
            c_=(b_['a']+b_['e'])/2
            if any(o is not b_ and o['h'] and o['a']-14<c_<o['e']+14 and 25<abs(np.polyval(o['f'],c_)-np.polyval(b_['f'],c_))<60 and abs(o['f'][0]-b_['f'][0])<.12 for o in bm+sb): bm.append(b_); print('  short beam, system',q+1,'x',int(b_['a']/k),'y',int((np.polyval(b_['f'],c_)+r0)/k))
        # a beam runs on as far as its ink does
        for b_ in bm:
            if not b_['h']: continue
            for end,sg in(('a',-1),('e',1)):
                X_=int(b_[end]); far=X_; miss=0
                while abs(X_-b_[end])<120 and miss<4 and 0<=X_+sg<Z.shape[1]:
                    X_+=sg; y_=np.polyval(b_['f'],X_); r_=Z[max(0,int(y_-b_['t']/2+4)):int(y_+b_['t']/2-3),X_]; over=Z[max(0,int(y_-b_['t']/2-9)):max(0,int(y_-b_['t']/2-5)),X_]; under=Z[int(y_+b_['t']/2+6):int(y_+b_['t']/2+10),X_]
                    if r_.size and r_.mean()>.9 and not(over.all() and under.all()): far=X_; miss=0
                    else: miss+=1
                if abs(far-b_[end])>25: print('  beam runs on, system',q+1,'x',int(b_[end]),'->',far); b_[end]=far
        # vertical lines: bar lines and stems
        wide=cv2.morphologyEx(Z,cv2.MORPH_OPEN,np.ones((1,18),np.uint8))
        thin=cv2.morphologyEx(Z&~wide&1,cv2.MORPH_CLOSE,np.ones((25,1),np.uint8))
        op=cv2.morphologyEx(cv2.dilate(thin,np.ones((1,5),np.uint8)),cv2.MORPH_OPEN,np.ones((48,1),np.uint8)); op[:,~ok]=0
        n_,l_,s_,_=cv2.connectedComponentsWithStats(op); st=[]
        for i in range(1,n_):
            x,y,w,h,_a=s_[i]; R_=[]
            for y_ in range(y,y+h):
                xs=np.flatnonzero(l_[y_,x:x+w]==i)
                if not len(xs): continue
                u=hrun(Z[y_],int(x+xs.mean()),8)
                if u and u[1]-u[0]<=(24 if x>PALE else 15): R_.append((y_,(u[0]+u[1])/2))
            if len(R_)<40: continue
            R_=np.array(R_); f1=np.polyfit(R_[:,0],R_[:,1],1); e_=np.abs(R_[:,1]-np.polyval(f1,R_[:,0]))
            xm=float(np.median(R_[:,1])); t_,u_=int(R_[0,0]),int(R_[-1,0])+1; info=(q+1,int(xm/k),int((t_+r0)/k),u_-t_,round(float(np.percentile(e_,80)),1),round(float(f1[0]),3))
            grace=any(abs(xm/k-g)<7 for g in PV.get('grace_stems',{}).get(str(q+1),[]))
            bar=bars_y(t_+r0,u_+r0)
            if ONE and bar and np.percentile(e_,80)>1.1: print('  wavy, not a bar line',info); continue
            onbeam=any(b_['h'] and b_['a']-14<xm<b_['e']+14 and min(abs(t_-np.polyval(b_['f'],xm)),abs(u_-np.polyval(b_['f'],xm)))<30 for b_ in bm)
            short=onbeam and t_+r0>L[0]-20                 # inside the staff a short stem under a beam is real; above it it may be part of a sign
            intab=bool(FAT and onbeam and u_-t_>=60 and any(b_['h'] and b_['a']-14<xm<b_['e']+14 and (abs(t_-yc)<30 and yc+r0<L[5]+12 or abs(u_-yc)<30 and yc+r0>L[10]-12) for b_ in bm for yc in [np.polyval(b_['f'],xm)]))      # the beam lies on the top or bottom line of the TAB
            if ONE and bar and np.percentile(e_,80)>1.1: print('  wavy, not a bar line',info); continue
            if not bar and (t_+r0>L[5]-45 and not intab or u_-t_<(70 if grace else 48 if short else 60 if onbeam else 95) or np.percentile(e_,80)>(3 if short else 1.6 if ONE else 2.6) or abs(f1[0])>.05):
                print('  not a stem (system,x,y,len,wobble,slant)',info); continue
            head=max(Z[max(0,int(c_)-14):int(c_)+14,int(xm)-46:int(xm)-10].mean() for c_ in range(int(u_)-20,int(u_)+30,5))>.93      # a high note: a solid head at its foot
            if not bar and not grace and not onbeam and not head and not(ONE and u_-t_>110 and np.percentile(e_,80)<1) and u_+r0<L[0]-(L[4]-L[0])*.375: print('  above the staff, part of a sign',info); continue
            if grace: print('  grace stem',info)
            xi=int(round(xm))
            if not bar:                                    # reach into the notehead
                for _ in range(14):
                    if u_<len(wide) and wide[u_,xi-6:xi+7].any(): u_+=1
                    if wide[t_-1,xi-6:xi+7].any(): t_-=1
            st.append(dict(x=xm,t=t_,u=u_,g=grace,tab=intab))
        # a head all alone: next to the spine its stem can be too pale for ink, but the photo still shows a line at its side
        solid=cv2.morphologyEx(Z,cv2.MORPH_OPEN,np.ones((34,34),np.uint8)); n_,l_,s_,_=cv2.connectedComponentsWithStats(solid); lone=[]
        for i in range(1,n_):
            x,y,w,h,_a=s_[i]
            if not(42<w<85 and 40<h<75 and L[0]-250<y+r0<L[5]-130) or x<int(92*k) or x+w/2>(xR if BENT else XE[q])-60 or any(x-14<v_['x']<x+w+14 and v_['t']-60<y+h/2<v_['u']+60 for v_ in st) or any(b_['a']-14<x+w/2<b_['e']+14 and abs(np.polyval(b_['f'],x+w/2)-y-h/2)<45 for b_ in bm): continue
            mates=[v_['x'] for v_ in st if not v_['g'] and x-14<v_['x']<x+w+14 and (0<=y+h/2-v_['u']<170 or 0<=v_['t']-y-h/2<170)]      # the other heads of its chord have a stem: it can only be the same one
            for sg,xs in((-1,range(x+w-10,x+w+13)),(1,range(x-12,x+11))):
                if mates: xs=[X_ for X_ in xs if min(abs(X_-o) for o in mates)<14]
                if not len(xs): continue
                rows=[r_ for r_ in(range(y+h//2-28,y+h//2-280,-1) if sg<0 else range(y+h//2+28,y+h//2+280)) if 0<=r_<len(Z)]
                def seen(X_): return [min(int(b[r_+r0,X_-13]),int(b[r_+r0,X_+13]))-int(b[r_+r0,X_-2:X_+3].min())>14 or min(abs(r_+r0-y_) for y_ in L)<9 for r_ in rows]
                def reach(X_):
                    miss=0; far=0
                    for j,v_ in enumerate(seen(X_)):
                        miss=0 if v_ else miss+1
                        if v_: far=j
                        if miss>12: break
                    return far
                n_far,X_=max((reach(v_),-abs(v_-(xs[0]+xs[-1])/2),v_) for v_ in xs)[::2]
                if n_far>=75: lone.append((n_far,sg,X_,y+h//2,rows[n_far]))
            c_=max((o for o in lone if o[3]==y+h//2 and abs(o[2]-x-w/2)<w),default=None)
            if c_:
                if any(abs(v_['x']-c_[2])<14 and v_['t']<max(c_[3],c_[4]) and v_['u']>min(c_[3],c_[4]) for v_ in st): continue      # the lower head of a chord: its stem is there already
                own=min((v_ for v_ in st if not v_['g'] and abs(v_['x']-c_[2])<14 and (0<=c_[3]-v_['u']<170 or 0<=v_['t']-c_[3]<170)),key=lambda v_:min(abs(c_[3]-v_['u']),abs(c_[3]-v_['t'])),default=None)
                if own: own['t'],own['u']=min(own['t'],int(c_[3])),max(own['u'],int(c_[3])); print('  stem runs on through its chord, system',q+1,'x',int(c_[2])); continue
                ends=[int(np.polyval(b_['f'],c_[2])) for b_ in bm if b_['h'] and b_['a']-14<c_[2]<b_['e']+14]; ends=[v_ for v_ in ends if -30<c_[1]*(v_-c_[4])<120]      # it ends at a beam: on to the outermost one
                if ends:                               # a second beam under it that was not found as one: the length of the note cannot be told
                    lo,hi=sorted((int(ends[0]+c_[1]*-22) if len(ends)==1 else c_[4],int(c_[3]+c_[1]*45))); side=[max(map(len,''.join('#' if v_ else ' ' for v_ in Z[max(0,lo):hi,int(c_[2])+a_:int(c_[2])+a_+16].all(1)).split()),default=0) for a_ in(-30,14)]
                    if len(ends)==1 and max(side)>=18: print('  pale stem at a beam that was not found, left as is, system',q+1,'x',int(c_[2])); continue
                if ends: c_=(*c_[:4],max(ends,key=lambda v_:c_[1]*v_))
                st.append(dict(x=float(c_[2]),t=min(c_[3],c_[4]),u=max(c_[3],c_[4]),g=False)); print('  pale stem, system',q+1,'x',int(c_[2]),'y',int(c_[3]+r0),'long',c_[0])
        # a beam reaches the stem that ends just beside it
        for b_ in bm:
            for v_ in st:
                for end,sg in(('a',-1),('e',1)):
                    if b_['h'] and not v_['g'] and 14<=sg*(v_['x']-b_[end])<32 and min(abs(v_[z_]-np.polyval(b_['f'],v_['x'])) for z_ in 'tu')<60: print('  beam reaches its stem, system',q+1,'x',int(v_['x'])); b_[end]=int(v_['x'])
        st=[v_ for v_ in st if not(v_['g'] and any(o['g'] and o['t']<v_['t'] and abs(o['x']-v_['x'])<40 for o in st))]      # below a grace note: the side of its P or H
        # a faint stem that stops in white just short of a beam runs on to it
        for v_ in st:
            if v_['g']: continue
            xi=int(round(v_['x'])); on=[np.polyval(b_['f'],v_['x']) for b_ in bm if b_['h'] and b_['a']-14<v_['x']<b_['e']+14]
            if any(min(abs(yc-v_['t']),abs(yc-v_['u']))<30 for yc in on): continue
            for far,sg in(('t',-1),('u',1)):
                y_=v_[far]
                for yc in on:
                    if 30<=sg*(yc-y_)<80 and not wide[max(0,y_-12):y_+13,max(0,xi-20):xi+21].any(): print('  stem runs on to its beam, system',q+1,'x',xi); v_[far]=int(round(yc)); break
        # and one that stops in white just short of its head runs on to it
        for v_ in st:
            if v_['g']: continue
            xi=int(round(v_['x'])); on=[np.polyval(b_['f'],v_['x']) for b_ in bm if b_['h'] and b_['a']-14<v_['x']<b_['e']+14]
            for far,sg in(('t',-1),('u',1)):
                y_=v_[far]
                if not any(abs(yc-v_['u' if far=='t' else 't'])<30 for yc in on) or any(abs(yc-y_)<30 for yc in on): continue
                solid=cv2.morphologyEx(Z[max(0,y_-60):y_+200,xi-90:xi+91],cv2.MORPH_OPEN,np.ones((30,30),np.uint8)); c_=min(60,y_); near=solid[:,40:141].any(1)
                if near[max(0,c_-4):c_+5].any(): continue
                more=[d for d in range(5,100) if 0<=c_+sg*d<len(near) and near[c_+sg*d]]
                if more: v_[far]=y_+sg*(more[0]+12); print('  stem runs on to its head, system',q+1,'x',xi)
        # the leg of a letter right under a head lines up with the stem above it, but has no head of its own
        def leg(v_):
            up=[o for o in st if o is not v_ and not o['g'] and abs(o['x']-v_['x'])<7 and 0<v_['t']-o['u']<70 and any(b_['h'] and b_['a']-14<o['x']<b_['e']+14 and abs(np.polyval(b_['f'],o['x'])-o['t'])<30 for b_ in bm)]
            if v_['g'] or not up or v_['u']-v_['t']>110: return False
            xi=int(v_['x']); z_=cv2.morphologyEx(Z[max(0,v_['t']-10):v_['u']+40,max(0,xi-38):xi+39],cv2.MORPH_OPEN,np.ones((30,30),np.uint8)); return not z_[25:].any()
        for v_ in [v_ for v_ in st if leg(v_)]: print('  leg of a letter, system',q+1,'x',int(v_['x'])); st=[o for o in st if o is not v_]
        # a stem ends at its outer beam: what goes on above (the dot of a fermata) is another sign
        for v_ in st:
            on=[np.polyval(b_['f'],v_['x']) for b_ in bm if b_['h'] and b_['a']-14<v_['x']<b_['e']+14]
            if on and not v_['g'] and 25<min(on)-v_['t']<90 and v_['u']-max(on)>60: v_['t']=int(round(min(on))); print('  stem cut at its beam, system',q+1,'x',int(v_['x']))
            low=[yc for b_ in bm if b_['h'] and b_['a']-34<v_['x']<b_['e']+34 for yc in [np.polyval(b_['f'],v_['x'])] if yc+r0>L[4]+40]
            if low and not v_['g'] and min(low)-v_['t']>25 and v_['u']-max(low)>60: v_['t']=int(round(min(low))); print('  stem cut at its beam over the TAB, system',q+1,'x',int(v_['x']))
        # the closed end of two beams is no stem
        def stub(v_):
            on=[np.polyval(b_['f'],v_['x']) for b_ in bm if b_['h'] and b_['a']-14<v_['x']<b_['e']+14]
            return len(on)>1 and max(on)-min(on)<70 and not v_['g'] and v_['t']>min(on)-25 and v_['u']<max(on)+25
        st=[v_ for v_ in st if not stub(v_)]
        # near the spine a stem can be too faint to find: a beam never ends without one, so look for the head below or above its end
        for b_ in bm:
            if not b_['h']: continue
            for e_,sg in((b_['a'],-1),(b_['e'],1)):
                if any(abs(v_['x']-e_)<25 for v_ in st) or sum(b_['a']-14<v_['x']<b_['e']+14 for v_ in st)<2: continue
                yc=np.polyval(b_['f'],e_); all_=[np.polyval(o['f'],e_) for o in bm if o['h'] and o['a']-14<e_<o['e']+14 and abs(np.polyval(o['f'],e_)-yc)<90]+[yc]; up=np.mean([v_['u']-np.polyval(b_['f'],v_['x']) > np.polyval(b_['f'],v_['x'])-v_['t'] for v_ in st if b_['a']-14<v_['x']<b_['e']+14])>.5
                a_=int(e_)-30; w_=cv2.morphologyEx(Z[:,a_:int(e_)+30],cv2.MORPH_OPEN,np.ones((24,24),np.uint8)).any(1); ys=np.flatnonzero(w_); ys=ys[(ys>max(all_)+40)&(ys<yc+450)] if up else ys[(ys<min(all_)-40)&(ys>yc-450)]
                if not len(ys): continue
                x=float(e_-sg*HW); y=int(ys[0]+12 if up else ys[-1]-12); st.append(dict(x=x,t=int(min(all_)) if up else y,u=y if up else int(max(all_)),g=False)); print('  stem added at the end of a beam, system',q+1,'x',int(x/k))
        # sixteenths: a stem that stops at the inner beam really runs on to the outer one
        for v_ in st:
            for far,sg in(('t',-1),('u',1)):
                on=[np.polyval(b_['f'],v_['x']) for b_ in bm if b_['h'] and b_['a']-14<v_['x']<b_['e']+14]
                if not any(abs(yc-v_[far])<30 for yc in on): continue
                more=[yc for yc in on if 30<sg*(yc-v_[far])<80]
                if more: v_[far]=int(round(sg*max(sg*yc for yc in more)))
        if FAT:                                          # two strokes in one column are not one stem: keep the longest part that has ink all along; and it ends at its outer beam
            for v_ in st:
                if bars_y(v_['t']+r0,v_['u']+r0): continue
                xi=int(round(v_['x'])); t_,u_=max(0,int(v_['t'])),min(len(Z),int(v_['u'])); on=[np.polyval(b_['f'],v_['x']) for b_ in bm if b_['h'] and b_['a']-14<v_['x']<b_['e']+14]
                z=[t_-11]+[y_ for y_ in range(t_,u_) if Z[y_,xi-4:xi+5].any() or min(abs(y_+r0-y) for y in L)<10]+[u_+11]; cut=[j for j in range(1,len(z)) if z[j]-z[j-1]>10]
                P=[(z[b_-1]-z[a_],z[a_],z[b_-1]) for a_,b_ in zip(cut,cut[1:]) if b_>a_]
                if P and max(P)[0]<u_-t_-12: print('  stem ends where its ink ends, system',q+1,'x',xi,'y',t_+r0,u_+r0,'->',max(P)[1]+r0,max(P)[2]+r0); v_['t'],v_['u']=max(P)[1:]; v_['part']=not any(min(abs(yc-v_['t']),abs(yc-v_['u']))<30 for yc in on)
                if on and 8<min(on)-v_['t']<100 and v_['u']-max(on)>50: v_['t']=int(round(min(on)))
                if on and 8<v_['u']-max(on)<100 and min(on)-v_['t']>50: v_['u']=int(round(max(on)))
            st=[v_ for v_ in st if v_['u']-v_['t']>(80 if v_.get('part') else 40)]      # a short part that touches no beam: the side of a letter
        # a bar line crosses both staff and TAB; a stem that happens to span the staff does not
        for v_ in st: v_['bj']=bars_y(v_['t']+r0,v_['u']+r0)
        for v_ in st:
            if ONE and v_['bj']:                           # no TAB to cross: a stem has a head or a beam at its side, a bar line has nothing
                xi=int(round(v_['x'])); t_=max(0,int(v_['t'])-40); z=Z[t_:int(v_['u'])+40]; z=[y_ for y_ in range(len(z)) if min(abs(y_+t_+r0-y) for y in L[:M])>7 and (z[y_,xi-20:xi-12].all() or z[y_,xi+13:xi+21].all())]
                if len(z)>14: v_['bj']=None
            elif v_['bj'] and v_['bj']!=(0,10) and not any(o['bj'] and o['bj']!=v_['bj'] and abs(o['x']-v_['x'])<40 for o in st): v_['bj']=None
        st=[v_ for v_ in st if v_['bj'] or v_.get('tab') or v_['t']+r0<L[5]-45]      # sides of digits in one column, no bar line in the staff above: not a line
        for v_ in st: v_['b']=v_['bj']
        bl=[v_ for v_ in st if v_['b']]
        for v_ in bl:
            mate=sorted(o['x'] for o in bl if abs(o['x']-v_['x'])<40 and o['b']!=v_['b']); own=sorted(o['x'] for o in bl if abs(o['x']-v_['x'])<40 and o['b']==v_['b'])
            v_['xx']=(v_['x']+mate[own.index(v_['x'])])/2 if len(mate)==len(own) else v_['x']      # double bar: left goes with left, right with right
        for v_ in st:
            xi=int(round(v_['x'])); on=[]
            if ONE and v_['b']: w_=[u[1]-u[0] for y_ in range(max(0,v_['t']),min(Z.shape[0],v_['u'])) if (u:=hrun(Z[y_],xi,8)) and u[1]-u[0]<25]; v_['fat']=float(np.median(w_)) if w_ else 0      # printed thicker than a stem
            for y_ in range(max(0,v_['t']-3-(FAT if v_['b'] else 0)),min(Z.shape[0],v_['u']+3+(FAT if v_['b'] else 0))):
                u=hrun(Z[y_],xi,8)
                if u and u[1]-u[0]<=(24 if xi>PALE or ONE and v_['b'] else 26 if FAT and v_['b'] else 10+2*FAT if (xi<960*k or not BENT) and min(abs(y_+r0-y) for y in L)>10 else 17) and not (not v_['b'] and y_<v_['t']+60 and Z[y_,u[1]+1:u[1]+50].any() and not any(b_['h'] and abs(np.polyval(b_['f'],xi)-v_['t'])<30 for b_ in bm)): Z[y_,u[0]:u[1]]=0
        double=lambda b_,v_:b_['h'] and any(o is not b_ and o['h'] and o['a']-14<v_['x']<o['e']+14 and 25<abs(np.polyval(o['f'],v_['x'])-np.polyval(b_['f'],v_['x']))<80 for o in bm)
        for b_ in bm:
            near=[v_ for v_ in st if not v_['b'] and b_['a']-14<v_['x']<b_['e']+14 and (v_['t']+30<np.polyval(b_['f'],v_['x'])<v_['u']-30 and double(b_,v_) or min(abs(v_['t']-np.polyval(b_['f'],v_['x'])),abs(v_['u']-np.polyval(b_['f'],v_['x'])))<30)]
            if b_['h']:
                if len(near)<2: print('  beam without stems, left as is, system',q+1,'x',b_['a']); b_['skip']=1; continue
                b_['a2']=min(v_['x'] for v_ in near)-HW; b_['e2']=max(v_['x'] for v_ in near)+HW
                if b_['a2']-b_['a']>25: print('  beam start has no stem',q+1,int(b_['a']/k)); b_['a2']=b_['a']
                if b_['e']-b_['e2']>25: print('  beam end has no stem',q+1,int(b_['e']/k)); b_['e2']=b_['e']
                for v_ in near:
                    yc=np.polyval(b_['f'],v_['x'])
                    e_='t' if abs(v_['t']-yc)<abs(v_['u']-yc) else 'u'
                    if abs(v_[e_]-yc)<30 or not double(b_,v_): v_[e_]=yc
            else:
                b_['a2'],b_['e2']=b_['a'],b_['e']
                for v_ in near: b_['a2']=v_['x']-HW; v_['t']=np.polyval(b_['f'],0)-2.5
        for b_ in bm:
            if b_.get('skip'): continue
            for X_ in range(int(b_['a'])-10,int(b_['e'])+11):
                yc=int(round(np.polyval(b_['f'],X_))); a_=int(b_['t']/2)+7; Z[max(0,yc-a_):yc+a_+1,X_]=0
            h_=b_['t']/2; p=lambda X_,o:(X_,np.polyval(b_['f'],X_)+o+r0)
            POLY.append([p(b_['a2'],-h_),p(b_['e2'],-h_),p(b_['e2'],h_),p(b_['a2'],h_)]); nbm+=1; BEAMS.append(POLY[-1])
        for v_ in st:
            if v_['b']: i,j=v_['b']; wide=(v_['fat']/2 if ONE and v_.get('fat') else HW); rect(v_['xx']-wide,L[i]-2,v_['xx']+wide,L[j]+3); nbar+=1
            else: rect(v_['x']-HW,v_['t']+r0,v_['x']+HW,v_['u']+r0); nst+=1
        flt=lambda **d:{a:round(float(b_),1) for a,b_ in d.items()}
        GEOM.append(dict(lines=[y-y0 for y in L],
            stems=[flt(x=v_['x']-x0,t=v_['t']+r0-y0,u=v_['u']+r0-y0) for v_ in st if not v_['b']],
            beams=[flt(a=b_['a2']-x0,e=b_['e2']-x0,ya=np.polyval(b_['f'],b_['a2'])+r0-y0,ye=np.polyval(b_['f'],b_['e2'])+r0-y0,t=b_['t']) for b_ in bm if b_['h'] and not b_.get('skip')],
            bars=sorted({round(v_['xx']-x0) for v_ in st if v_['b'] and v_['b'][0]==0})+[(xR if BENT else XE[q]-2)-x0]))
        # left edge of the system
        for X_ in ([xL] if BENT else [xL,XE[q]-3]):
            if ONE and X_==xL: continue                    # no line at the start of a single staff
            for y_ in range(L[0]-6,L[M-1]+7):
                if X_!=xL and L[4]+7<y_<L[5]-6 and not FAT: continue
                u=hrun(ink[y_],X_,12)
                if u and u[1]-u[0]<=16+FAT: ink[y_,u[0]:u[1]]=0
        if not ONE: rect(xL-HW,L[0]-2,xL+HW,L[10]+3); nbar+=1
    print('straight: stems',nst,'beams',nbm,'bar lines',nbar)
    # beams that are left: those under the TAB, and those whose stems were not found. Long, thick and even all along, so a line whatever it hangs on
    n_,l_,s_,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((9,60),np.uint8))); late=0; LATE=[]
    for i in range(1,n_):
        x,y,w,h,_a=s_[i]
        if w<140 or h>60+w*.3: continue
        m=l_[y:y+h,x:x+w]==i; xs=np.flatnonzero(m.any(0)); mid=(m*np.arange(h)[:,None]).sum(0)[xs]/m.sum(0)[xs]; P=[]
        for X_,yc in zip(xs+x,mid):
            a_=e_=int(round(yc))+y
            if not ink[a_,X_]: continue
            while ink[a_-1,X_]: a_-=1
            while ink[e_+1,X_]: e_+=1
            P.append((X_,(a_+e_)/2,e_-a_+1,a_,e_))
        P=np.array(P,float); T_=np.median(P[:,2]) if len(P) else 0; on=abs(P[:,2]-T_)<6 if len(P) else []
        if not 20<=T_<=42 or np.sum(on)<w*.6: continue
        if min(np.median(P[6:30,2]),np.median(P[-30:-6,2]))<T_-6: continue      # it runs out thin: a slur
        if max(abs(np.polyfit((P[on,0]-P[on,0].mean())/(w/2),P[on,c],2)[0]) for c in (3,4))>5.5: continue      # an edge is bowed: a slur or a stroke of a big letter (beams stay under 4.5)
        g_=np.polyfit(P[on,0],P[on,1],1); off=abs(P[on,1]-np.polyval(g_,P[on,0]))
        if np.percentile(off,90)>6: continue
        if (off<4).sum()>30: g_=np.polyfit(P[on,0][off<4],P[on,1][off<4],1)
        T_=np.median(P[on,2])
        for X_,_c,t_,a_,e_ in P:
            c_=np.polyval(g_,X_)
            if t_<T_+10: ink[int(a_):int(e_)+1,int(X_)]=0
            else: ink[int(c_-T_/2+2):int(c_+T_/2-1),int(X_)]=0      # a stem goes on from here: it stays joined
        q_=lambda X_,o:(X_,np.polyval(g_,X_)+o)
        POLY.append([q_(x,-T_/2),q_(x+w,-T_/2),q_(x+w,T_/2),q_(x,T_/2)]); late+=1; BEAMS.append(POLY[-1]); LATE.append((x,x+w,np.polyval(g_,x),np.polyval(g_,x+w),T_))
    print('straight: beams without stems',late)
    # a lump left between two beams that lie close together
    B_=np.zeros_like(ink); [cv2.fillPoly(B_,[np.round(np.array(P)).astype(np.int32)],1) for P in BEAMS]; B_=cv2.morphologyEx(B_,cv2.MORPH_CLOSE,np.ones((41,1),np.uint8))
    n_,l_,s_,_=cv2.connectedComponentsWithStats(ink,connectivity=8)
    for i in range(1,n_):
        x,y,w,h,_a=s_[i]
        if 14<w<70 and h<40 and B_[y:y+h,x:x+w][m:=l_[y:y+h,x:x+w]==i].all(): ink[y:y+h,x:x+w][m]=0
    # stems too pale to become ink where they leave the beam: in the photo a thin even line still goes on from it. Drawn until it is ink again
    G_=cv2.GaussianBlur(f,(3,9),0).astype(np.float32); side=np.minimum(np.roll(G_,16,1),np.roll(G_,-16,1)); near_=np.minimum(np.roll(G_,9,1),np.roll(G_,-9,1)); dark=(side-G_>45)&(near_-G_>25)      # darker than what is on both sides of it
    old_=ink.copy(); [cv2.fillPoly(old_,[np.round(np.array(P)).astype(np.int32)],1) for P in POLY]; nps=0
    for P in BEAMS:
        a_,e_=P[0][0],P[1][0]
        for up in (1,0):
            edge=lambda X_:np.interp(X_,[a_,e_],[P[0][1],P[1][1]] if up else [P[3][1],P[2][1]]); s_=-1 if up else 1
            xs=np.arange(int(a_)-2,int(e_)+3); ys=np.array([np.round(edge(xs)+s_*(8+j)).astype(int) for j in range(40)])
            if ys.min()<0 or ys.max()>=H: continue
            on=dark[ys,xs[None]].mean(0); hit=on>.85; n_=0
            for r_ in np.split(np.flatnonzero(hit),np.flatnonzero(np.diff(np.flatnonzero(hit))>3)+1):
                if not len(r_): continue
                x_=xs[r_].mean(); y=int(round(edge(x_)))+s_*4; end_=y; miss=0; pale=0
                while 0<y<H-1 and miss<8:
                    i_=int(round(x_)); d_=dark[y,i_-3:i_+4]
                    if old_[y,i_-3:i_+4].any() and abs(y-edge(x_))>8:
                        if pale: break
                    elif not d_.any(): miss+=1
                    else: miss=0; pale+=1; x_+=.06*(np.flatnonzero(d_).mean()-3+i_-x_)
                    if miss==0: end_=y
                    y+=s_
                if pale<12: continue
                y0_=(P[0][1]+P[3][1])/2+(edge(x_)-edge(a_)); X_=xs[r_].mean()
                Y_=sorted((y0_,end_+s_*4)); rect(X_-HW,Y_[0],X_+HW,Y_[1]); nps+=1; print('  pale stem',round(X_-x0),round(Y_[0]-y0),round(Y_[1]-y0))
    print('straight: pale stems',nps)
    # crumbs left where lines were lifted out
    n,l,s,_=cv2.connectedComponentsWithStats(ink,connectivity=8); lut=np.ones(n,np.uint8); lut[0]=0
    for i in range(1,n):
        old=before[s[i,1]-1:s[i,1]+s[i,3]+1,s[i,0]-1:s[i,0]+s[i,2]+1].sum()
        if s[i,4]<200 and old>s[i,4]*1.25: lut[i]=0
    ink=lut[l]
    c=ink[y0:y1,x0:x1]
    # for recognize.py: symbols with every straight line lifted out, plus where those lines were (same pixel grid)
    cv2.imwrite(work('symbols.png'),255-c*255)
    cv2.imwrite(work('gray.png'),f[y0:y1,x0:x1])          # the photo itself on the same grid, staff lines and all
    json.dump(dict(systems=GEOM,px=k,left=xL-x0,**({'late':[[float(a-x0),float(e-x0),float(ya-y0),float(ye-y0),float(t)] for a,e,ya,ye,t in LATE]} if ONE else {})),open(work('geometry.json'),'w'))
    lines=[]
    d=trace_all(c)
    for (a,e),(t_,u_) in BARS:
        X=[(v-x0)*S for v in (a,e)]; Z=[(v-y0)*S for v in (t_,u_)]
        lines.append(f'M{X[0]:.2f} {Z[0]:.2f}H{X[1]:.2f}V{Z[1]:.2f}H{X[0]:.2f}Z'); c[t_-y0:u_-y0,a-x0:e-x0]=1
    PM=np.zeros_like(c)
    for P in POLY:
        Q=[((x-x0),(y-y0)) for x,y in P]
        if sum(Q[i][0]*Q[(i+1)%4][1]-Q[(i+1)%4][0]*Q[i][1] for i in range(4))<0: Q=Q[::-1]
        lines.append('M'+'L'.join(f'{x*S:.2f} {y*S:.2f}' for x,y in Q)+'Z'); [cv2.fillPoly(m_,[np.round(np.array(Q)).astype(np.int32)],1) for m_ in (c,PM)]
    cv2.imwrite(work('ink.png'),255-c*255)
    np.save(work('before.npy'),before[y0:y1,x0:x1])
    dd=lambda m:cv2.dilate(m,np.ones((15,15),np.uint8)); o_=before[y0:y1,x0:x1]
    for nm,m in (('lost',o_&~dd(c)&1),('added',PM&~dd(pre[y0:y1,x0:x1])&1)):
        n_,_l,s_,_=cv2.connectedComponentsWithStats(m.astype(np.uint8)); print(nm,[(int(v[0]/k+12),int(v[1]/k+70),int(v[4])) for v in s_[1:] if v[4]>25][:20])
    json.dump(dict(lines=''.join(lines),d=d,w=round(c.shape[1]*S,1),h=round(c.shape[0]*S,1),sx=k*S,tab=[[ (yy(v)-y0)*S for v in V[q*11+5:q*11+11]] for q in range(NS)],staff=[(yy(V[q*11])-y0)*S for q in range(NS)]),open(work('path.json'),'w'))
    print('bytes',len(d),'sec',round(time.time()-t,1))
    h,w=c.shape;i=255-c*255
    cv2.imwrite(work('ink_s.jpg'),cv2.resize(i,None,fx=1500/h,fy=1500/h,interpolation=cv2.INTER_AREA))
    cv2.imwrite(work('ink_r.jpg'),cv2.resize(i[int(h*.6):int(h*.97),int(w*.6):],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
