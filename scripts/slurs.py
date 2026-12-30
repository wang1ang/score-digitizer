"""Slurs and ties as two smooth arcs that share their end points: pointed ends, thickest in the middle."""
import cv2,numpy as np
from scipy.optimize import least_squares,linear_sum_assignment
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

def size(geo,q):
    """distance between two staff lines"""
    L=geo['systems'][q]['lines']; return (L[4]-L[0])/4

def find(rest,geo):
    """thin bent marks between the notes; returns (system, x, y, mask of the slur, mask of the whole piece)"""
    out=[]
    for q,s in enumerate(geo['systems']):
        L=s['lines']; gap=(L[4]-L[0])/4; top=int(L[0]-3.5*gap); bottom=int(L[5]-(L[10]-L[5])/5*.6)
        for i in symbols.parts(rest[top:bottom,geo['left']+4:],geo['left']+4,top,300,q,'staff'):
            m=i['img']; low=m.shape[0]-1-m[::-1].argmax(0)
            if i['w']<gap or i['h']>i['w']*.9: continue
            if i['y']==top and (rest[top-1,i['x']:i['x']+i['w']]&m[0]).any(): continue      # cut in two by the edge of where we look: a letter in its frame
            thin=m.copy()
            if i['h']>i['w']*.6:                                 # a flag hangs onto the slur: follow the lower edge only
                for x,y in enumerate(low): thin[:max(0,y-int(gap*.27)),x]=0
            if np.median(thin.sum(0))>gap*.42: continue
            c=[np.flatnonzero(col).mean() if col.any() else np.nan for col in thin.T]; c=np.array(c); k=np.arange(len(c)); ok=np.isfinite(c); f=np.polyfit(k[ok],c[ok],2)
            bow=f[0]*len(c)**2/4                                 # + bends up, - bends down
            if abs(bow)<gap*.08: continue
            out.append((q,i['x'],i['y'],thin,m,bow,np.polyval(f,[0,len(c)-1])))
    return out

def refit(v,gray,geo,q,block,below=None):
    """melted into a line or a flag: look again in the photo itself, thickness fixed, only near where the slur must be. below: how far under the line between its ends to look"""
    L=geo['systems'][q]['lines']; gap=(L[4]-L[0])/4; x0,x1=int(v[0]-gap*.4),int(v[2]+gap*.4); ym=int(min(v[1],v[3])-gap*1.3); X=np.arange(x0,x1,dtype=float); Y=np.arange(ym,int(max(v[1],v[3])+gap*1.3),dtype=float); w=(slice(ym,ym+len(Y)),slice(x0,x1))
    g=gray[w].astype(np.float32); hi=np.percentile(g,85); D=np.clip((hi-g)/(hi-np.percentile(g,2))*1.15-.1,0,1); see=block[w]==0
    for l in L: see&=abs(Y-l)[:,None]>5
    chord=np.interp(X,[v[0],v[2]],[v[1],v[3]]); a,b=edges(v,X); mid=np.where(np.isfinite(a),(a+b)/2,chord); z=Y[:,None]
    see&=((z>chord-gap*.12)&(z<chord+gap*below) if below>0 else (z<chord+gap*.12)&(z>chord+gap*below)) if below else abs(z-mid)<gap*.4
    def full(u): return np.array([*u[:4],.28,u[4],u[5],v[7]])
    def err(u): return np.concatenate([(cover(full(u),X,Y)-D)[see],np.array([*(u[:2]-v[:2]),*(u[2:4]-v[2:4])])/gap*4,[(u[4]-u[5])/gap*8,max(0,.1-np.sign(below)*(u[4]+u[5])*.375/max(1,u[2]-u[0]))*60 if below else 0]])
    s=[v[0],v[1],v[2],v[3],v[5],v[6]]; best=None
    for k in((.5,1,1.6) if below else (1,)):
        r=least_squares(err,[*s[:4],s[4]*k,s[5]*k],x_scale=[5]*6,diff_step=1e-4,max_nfev=80)
        if best is None or r.cost<best.cost: best=r
    c=cover(full(best.x),X,Y)>.5; seen=float(D[c&see].mean()) if (c&see).sum()>40 else 0; return full(best.x),seen

def under(v,gap,before):
    """what goes away with a slur that was melted into a line: the slur and the lump on its hollow side's back"""
    a,b=int(v[0]-6),int(v[2]+7); C=np.arange(a,b,dtype=float); up,lo=edges(v,C); ch=np.interp(C,[v[0],v[2]],[v[1],v[3]]); up=np.where(np.isfinite(up),up,ch); lo=np.where(np.isfinite(lo),lo,ch)
    if v[5]+v[6]>0: top,bot=up-4,up+gap*.42
    else: top,bot=lo-gap*.42,lo+4
    t=int(top.min()); y=np.arange(t,int(bot.max())+2)[:,None]; m=((y>top)&(y<bot)).astype(np.uint8)
    p=int(gap*.8); z=cv2.morphologyEx(before[t-p:t+len(y)+p,a:b],cv2.MORPH_OPEN,np.ones((int(gap*.75),1),np.uint8)); m&=1-cv2.dilate(z,np.ones((1,5),np.uint8))[p:-p]      # not the stem that runs through it
    return [v,a,t,m,m]

def contrast(v,gray,block,lines,gap):
    """how dark the photo is on the arc, and how much darker than just above and below it"""
    X=np.arange(int(v[0])+3,int(v[2])-2,dtype=float); a,b=edges(v,X); m=(a+b)/2; d=[];o=[]; n=0
    for x,y in zip(X.astype(int),m):
        if not np.isfinite(y): continue
        n+=1; free=lambda t:not block[t,x] and min(abs(t-l) for l in lines)>5; z=[int(round(y+k)) for k in(-gap*.24,0,gap*.24)]; z[1]=next((int(round(y+k)) for k in(0,-3,3,-5,5) if free(int(round(y+k)))),z[1]); ok=[free(t) for t in z]
        if ok[1] and (ok[0] or ok[2]): d.append(gray[z[1],x]); o.append(min(gray[t,x] for t,k in zip((z[0],z[2]),(ok[0],ok[2])) if k))
    return (np.mean(np.array(o,float)-d)/np.percentile(gray,80),len(d)/max(n,1)) if len(d)>gap*.25 else (0,0)

def first_fit(rest,ink,geo,before,ledgers,given):
    """an arc for every bent mark that was traced: [arc, x, y, mask of the piece, mask of the slur, system, how far off]"""
    res=[]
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
        for a,b,l in ledgers: hide[np.ix_(abs(Y-l)<=6,(X>a-4)&(X<b+4))]=1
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
        print(f"  slur system {q+1} x {v[0]:.0f}-{v[2]:.0f} thick {v[7]*1.5:.0f} px, visible {(o&see).sum()/o.sum():.0%}, differs {miss:.0%}, bow {(v[5]+v[6])*.375/(v[2]-v[0]):.2f}")
        if abs(v[5]+v[6])*.375>v[2]-v[0]: print('    bent back on itself: left as traced'); continue
        if PAGE['vectorize'].get('ties') and (o&see).sum()<.4*o.sum() and abs(v[5]+v[6])*.375<.05*(v[2]-v[0]): print('    flat and mostly hidden, not a slur: left as traced'); continue
        res.append([v,x,y,m,thin,q,miss])
    return res

def covered(ink,geo,heads,graces,ledgers):
    """where the photo says nothing about slurs: stems, heads and ledger lines"""
    block=np.zeros_like(ink)
    for s in geo['systems']:
        for u in s['stems']: block[max(0,int(u['t'])):int(u['u']),int(u['x']-7):int(u['x']+8)]=1
    for some,w,h in((heads,.72,.56),(graces,.46,.38)):
        for q,x,y in some: gap=size(geo,q); cv2.ellipse(block,(int(x),int(y)),(int(gap*w),int(gap*h)),-25,0,360,1,-1)
    for a,b,l in ledgers: block[int(l-6):int(l+7),int(a-4):int(b+4)]=1
    return block

def check(res,T,gray,geo,block,before,heads,graces):
    """a slur much fatter than the others (T), or a bad fit, has a line or a flag in it: look in the photo. Returns the good ones, and what else has to go from the traces"""
    stay=[]; wipe=[]; pairs=[]; done=set()
    for q,x,y in graces:
        gap=size(geo,q); near=[h for h in heads if h[0]==q and gap*.7<h[1]-x<gap*2.4 and abs(h[2]-y)<gap*2.6]
        if near: _,X,Y=min(near,key=lambda h:abs(h[2]-y)+abs(h[1]-x)*.3); pairs.append((q,x,y,X,Y))
    def of(r):
        """which grace note this slur belongs to"""
        gap=size(geo,r[5]); a,b,c,d=r[0][:4]
        return next((k for k,(q,x,y,X,Y) in enumerate(pairs) if q==r[5] and x-gap*.3<a<X and x<c<X+gap*.5 and min(y,Y)-gap*.2<(b+d)/2<max(y,Y)+gap*1.3),None)
    for r in res:
        k=of(r); gap=size(geo,r[5]); bad=r[0][7]>T*1.22 or r[6]>.35
        if not bad: stay.append(r[:5]); done.add(k); continue
        if k is not None: continue                               # a grace note: from its two heads, below
        if not any(g==r[5] and np.hypot(x-a,y-b)<gap*1.5 for g,x,y in heads for a,b in(r[0][:2],r[0][2:4])): print(f'  no note at either end of {r[0][0]:.0f}-{r[0][2]:.0f}, system {r[5]+1}: not a slur, left as traced'); continue
        r[0][7]=T; v,seen=refit(r[0],gray,geo,r[5],block); print(f'  slur system {r[5]+1} x {v[0]:.0f}-{v[2]:.0f} looked up in the photo: {seen:.0%} dark')
        if seen>.6: stay.append([v,*r[1:5]]); wipe.append(under(v,gap,before))
        else: print('    does not fit one arc: left as traced')
    for k,(q,x,y,X,Y) in enumerate(pairs):
        if k in done: continue
        gap=size(geo,q); v,seen=refit(np.array([x+gap*.35,y+gap*.45,X-gap*.4,Y+gap*.55,.28,gap*.35,gap*.35,T]),gray,geo,q,block,.75); print(f'  slur of a grace note, system {q+1} x {v[0]:.0f}-{v[2]:.0f} from the photo: {seen:.0%} dark')
        if seen<.6: print('    not found: left as it is'); continue
        stay.append(under(v,gap,before))
    return stay,wipe

def alone(marks,arcs,geo):
    """every S, H or P has a slur of its own: the letters that have none yet"""
    owned=set(); used=set(); near=[]
    for i,(q,mx,my) in enumerate(marks):
        for j,v in enumerate(arcs):
            d=abs((v[1]+v[3])/2-my)
            if v[0]-size(geo,q)*.6<mx<v[2]+size(geo,q)*.6 and d<size(geo,q)*5.5: near.append((d,i,j))
    for d,i,j in sorted(near):
        if i not in owned and j not in used: owned.add(i); used.add(j)
    return [m for i,m in enumerate(marks) if i not in owned]

def at_letters(marks,arcs,T,gray,geo,block,before,heads):
    """look for the missing slurs between the notes next to their letters"""
    found=[]; ys_,xs_=np.mgrid[-1:1.01:.25,-1:1.01:.25]; disc=np.hypot(ys_,xs_)<=1; paper=np.percentile(gray,80)
    def blob(x,y,gap):
        """is there a small filled head about here? then all of a little disc is dark"""
        return any((gray[(y+dy*gap+ys_[disc]*gap*.2).astype(int),(x+dx*gap+xs_[disc]*gap*.27).astype(int)]<paper*.6).mean()>.9 for dx in(-.15,0,.15) for dy in(-.15,0,.15))
    for q,mx,my in alone(marks,arcs,geo):
        L=geo['systems'][q]['lines']; gap=size(geo,q); best=None
        ys=[y for g,x,y in marks if g==q and abs(x-mx)<gap]      # letters of two voices one above the other: the slur may be next to either
        close=lambda Y:min(abs(Y-y) for y in ys)<gap*3.5
        for real in(True,False):                                 # the second time: from a grace note that was not named
            for X,Y in [(X,Y) for g,X,Y in heads if g==q and mx-gap*.3<X<mx+gap*2.6 and close(Y)]:
                left=[(x,y,k) for k in(.6,.4,.25) for g,x,y in heads if g==q and mx-gap*2.6<x<min(mx+gap*.5,X-gap) and close(y) and abs(y-Y)<gap*2.6 and not any(g==q and x+gap*.8<u<X-gap*.8 and abs(w-(y+Y)/2)<gap*1.5 for g,u,w in heads)] if real else [(X-k*gap,Y+j*gap,.35) for k in(1.3,1.6,1.9) for j in(0,.5,1) if blob(X-k*gap,Y+j*gap,gap)]
                for x,y,r in left:
                    for s in(1,-1):
                        v,seen=refit(np.array([x+gap*r,y+s*gap*{.6:.45,.4:.6,.25:.75,.35:.45}[r],X-gap*.45,Y+s*gap*.55,.28,s*gap*.35,s*gap*.35,T]),gray,geo,q,block,.75 if s>0 else -.75); c,part=contrast(v,gray,block,L,gap); c*=min(1,(v[2]-v[0])/max(1,X-x-gap*1.05))      # it reaches from note to note
                        if any(min(v[2],w[2])-max(v[0],w[0])>gap*.4 and abs(v[1]+v[3]-w[1]-w[3])<gap*1.2 for w in arcs): continue      # that one is drawn already
                        if v[2]-v[0]>gap*.5 and s*(v[5]+v[6])*.375>.045*(v[2]-v[0]) and min(s*v[5],s*v[6])>0 and seen>.55 and part>.25 and (best is None or c>best[0]): best=(c,v,seen)
            if best and best[0]>.4: break
        if best and best[0]>.4: print(f'  slur at the letter {mx:.0f},{my:.0f}: x {best[1][0]:.0f}-{best[1][2]:.0f}, {best[2]:.0%} dark, contrast {best[0]:.2f}'); found.append(under(best[1],gap,before)); arcs.append(best[1])
        else: print(f'  no slur found at the letter {mx:.0f},{my:.0f} system {q+1}'+(f', best {best[0]:.2f}' if best else ''))
    return found

def between_equals(gray,geo,block,heads):
    """a tie joins two notes of one height: between neighbours that are alike, the arcs that are dark all along and light on both sides, or make a staff line thicker. Returns [score, arc, system]"""
    paper=float(np.percentile(gray,80)); g=cv2.GaussianBlur(gray,(3,3),0).astype(np.float32); H,W=gray.shape; found=[]; U_=np.linspace(0,1,41); w3=3*U_*(1-U_)
    for q,s in enumerate(geo['systems']):
        L=s['lines'][:5]; gap=size(geo,q); d=gap*.24; bar=np.zeros(W,bool); line=np.full(H,-1); fat=[]
        for b in s['bars']: bar[max(0,int(b)-9):int(b)+10]=1
        for k,l in enumerate(L):
            l=int(l); line[l-5:l+7]=k; z=cv2.blur((paper-g[l-8:l+10]).clip(0).sum(0)[None],(9,1))[0]; fat.append(z/max(np.median(z),1))
        fat=np.array(fat); hs=sorted({(X,round((L[4]-Y)/gap*2)):(X,Y) for k,X,Y in heads if k==q}.items())
        def score(p):
            x0,x1,y0,y1,rise,a=(v[:,None] for v in p); bx=w3*(1-U_)*a+w3*U_*(1-a)+U_**3; X=x0+(x1-x0)*bx; Y=y0+(y1-y0)*bx-rise*w3*4/3
            xi=np.clip(X.round().astype(int),0,W-1); y=lambda o:np.clip((Y+o).round().astype(int),0,H-1); m,up,dn=y(0),y(-d),y(d); c=np.minimum(np.minimum(g[y(-2),xi],g[y(2),xi]),g[m,xi])
            side=np.minimum(np.where((block[up,xi]>0)|(line[up]>=0),999,g[up,xi]),np.where((block[dn,xi]>0)|(line[dn]>=0),999,g[dn,xi])); on=line[m]>=0; hid=(block[m,xi]>0)|bar[xi]; see=~hid&~on&(side<900); on&=~hid
            k=np.clip((side-c)/paper,-.3,.5)-.17; f=np.clip((fat[line[m],xi]-1.3)*.5,-.12,.12); n=see.sum(1); good=(see&(k>-.05)).sum(1)/np.maximum(n,1)
            v=np.where(see,k,np.where(on,f,-.03)).sum(1)*(x1-x0)[:,0]/len(U_)/gap; return np.where((good>.8)&(n>len(U_)*.2),v,-9)
        grid=np.array(np.meshgrid(np.arange(.25,1.7,.3),np.arange(.25,1.5,.3),np.arange(.25,1.05,.2),(-.2,0,.2),np.arange(.2,1.2,.18),(.17,.28),indexing='ij')).reshape(6,-1); near=np.random.default_rng(1)
        for (xa,sa),(_,ya) in hs:
            for nxt in [h[1] for h in hs if h[0][1]==sa and gap*2.2<h[0][0]-xa<gap*16][:2]:
                for sg in(1,-1):                                     # above, below
                    place=lambda G:[xa+G[0]*gap,nxt[0]-G[1]*gap,ya-sg*G[2]*gap,nxt[1]-sg*(G[2]+G[3])*gap,sg*G[4]*gap,G[5]]
                    G=grid[:,nxt[0]-xa-(grid[0]+grid[1])*gap>gap*.9]; v=score(place(G)); mine=[]
                    for j in np.argsort(-v)[:400]:
                        if v[j]<0 or len(mine)>3: break
                        if all(abs(G[2,j]+G[4,j]-b[2]-b[4])>.28 for b in mine): mine.append(G[:,j])
                    for b in mine:
                        best=(-9,b)
                        for r in(.15,.08,.04):
                            t=best[1][:,None]+near.normal(size=(6,250))*np.array([r,r,r,r,r,.03])[:,None]; t[:,0]=best[1]; t[5]=t[5].clip(.12,.36); t[:2]=t[:2].clip(.15,1.8); t[4]=t[4].clip(.15,1.3); u=score(place(t)); j=int(u.argmax()); best=(float(u[j]),t[:,j])
                        if best[0]>.8 and best[1][4]*gap*18>nxt[0]-xa: x0,x1,y0,y1,rise,a=(float(k) for k in place(best[1])); found.append([best[0],np.array([x0,y0,x1,y1,a,-rise*4/3,-rise*4/3,0]),q,(xa,sa)])
    arcs=[]; pairs=sorted({(f[2],)+f[3] for f in found})           # every note one arc, every arc one pair: the best choice all together
    for f in sorted(found,key=lambda f:-f[0]):
        k=next((i for i,a in enumerate(arcs) if apart(a,f[1])<size(geo,f[2])*.28),len(arcs)); arcs[k:]=arcs[k:] or [f[1]]; f.append(k)
    best={}
    for f in found:
        k=pairs.index((f[2],)+f[3]),f[4]
        if k not in best or best[k][0]<f[0]: best[k]=f
    M=np.zeros((len(pairs),len(arcs)))
    for k,f in best.items(): M[k]=min(f[0],2)
    return [best[k] for k in zip(*linear_sum_assignment(-M)) if k in best]
def apart(v,w):
    """how far two arcs are from each other on the stretch they share"""
    a,b=max(v[0],w[0]),min(v[2],w[2])
    if b-a<.5*min(v[2]-v[0],w[2]-w[0]): return 1e9
    X=np.linspace(a+2,b-2,15); m=lambda v:np.mean(edges(v,X),0); return float(np.nanmean(abs(m(v)-m(w))))

def tied(res,ties,geo,rest,given):
    """the ties found between equal notes take the place of what was traced there: lines run through them, two of them melt into one"""
    new=[]; drop=set()
    for _,v,q,*_ in ties:
        gap=size(geo,q); near=[i for i,r in enumerate(res) if apart(r[0],v)<gap*.45]
        top=(v[0]+v[2])/2,(v[1]+v[3])/2+.375*(v[5]+v[6])
        if any(np.hypot((x0+x1)/2-top[0],(y0+y1)/2-rise-top[1])<gap*.35 or apart(np.array([x0,y0,x1,y1,.28,-rise*4/3,-rise*4/3,0]),v)<gap*.45 for x0,y0,x1,y1,rise in given): continue      # drawn by hand
        if any(apart(res[i][0],v)<gap*.15 and max(abs(res[i][0][[0,2]]-v[[0,2]]))<gap*.5 for i in near): continue      # traced well
        drop|={*near}; v[7]=gap*.13; x,X=int(v[0]-gap*.3),int(v[2]+gap*.3); C=np.arange(x,X,dtype=float); a,b=edges(v,np.clip(C,v[0]+2,v[2]-2)); r=gap*.16; y=int(min(a)-r); Y=np.arange(y,int(max(b)+r)+2)[:,None]; m=((Y>a-r)&(Y<b+r)).astype(np.uint8)
        p=int(gap*.8); stem=cv2.morphologyEx(rest[y-p:y+len(Y)+p,x:X],cv2.MORPH_OPEN,np.ones((int(gap*.75),1),np.uint8)); m&=1-cv2.dilate(stem,np.ones((1,5),np.uint8))[p:-p]; new.append([v,x,y,m,m])
    print(f'  {len(ties)} ties between equal notes: {len(new)} drawn from the photo, {len(drop)} traced ones replaced'); return [r for i,r in enumerate(res) if i not in drop]+new

def fit(rest,ink,geo,heads,graces,ledgers,marks):
    """all slurs of the page. heads, graces, marks (letters): (system, x, y); ledgers: (left, right, y)"""
    before=(np.load(work('before.npy'))>0).astype(np.uint8); gray=cv2.imread(work('gray.png'),0); given=PAGE['vectorize'].get('slurs',[])
    res=first_fit(rest,ink,geo,before,ledgers,given); T=np.median([r[0][7] for r in res]) if res else 0      # one thickness for the page
    block=covered(ink,geo,heads,graces,ledgers); res,wipe=check(res,T,gray,geo,block,before,heads,graces)
    res+=at_letters(marks,[v for v,*_ in res]+[g[:4] for g in given],T,gray,geo,block,before,heads)
    if PAGE['vectorize'].get('ties'): res=tied(res,between_equals(gray,geo,block,heads),geo,rest,given)
    for _,x,y,m,_ in wipe: rest[y:y+m.shape[0],x:x+m.shape[1]]&=1-m
    for x0,y0,x1,y1,rise in given:  # melted into a staff line: drawn as given (rise: middle above the ends), what was there is wiped
        gap=min((abs(s['lines'][2]-y0),(s['lines'][4]-s['lines'][0])/4) for s in geo['systems'])[1]; h=-rise*4/3; a,b=int(min(y0,y1)-max(rise,0)-10),int(max(y0,y1)+max(-rise,0)+16); m=np.ones((b-a,x1-x0+8),np.uint8); v=np.array([x0,y0,x1,y1,.1 if x1-x0>gap*20 else .28,h,h,gap*.13])      # a tie across a whole bar turns flat soon
        if x1-x0>gap*20: up,lo=edges(v,np.clip(np.arange(x0-4.,x1+4),x0,x1)); Y=np.arange(a,b)[:,None]; m=((Y>up-gap*.3)&(Y<lo+gap*.3)).astype(np.uint8)      # and much stands under it that stays
        res.append((v,x0-4,a,m,m))
    return res
