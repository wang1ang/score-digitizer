"""Vector paths + notes -> svg, midi, and the page data for the player. Stops if TAB and staff disagree."""
import json,re,subprocess,sys
import midi
from page import PAGE,BARS,NOTE,above,NAME,OUT,ROOT,DIST,PIECE,work,copy_player,piece_pages
T0=PAGE['title']
G=json.load(open(work('path.json'))); R=json.load(open(work('restamp.json'))); SY='<defs>'+''.join(f'<path id="s{i}" d="{d}"/>' for i,d in enumerate(R['shapes']))+'</defs>'+''.join(f'<use href="#s{i}" x="{x}" y="{y}"/>' for i,x,y in R['places'])
# string.fret, g=grace, l=slurred (H/P/SL), n r t=harmonics, x=muted, d=knock on the body
FOUND=json.load(open(work('bars.json')))['bars']; BARS=BARS or FOUND     # hand-checked notes win over recognized ones
M=[(m['tab'],m['x']) for m in BARS]
LOW=[m.get('low') or (f['low'] if f and len(f['low'])==len(m['tab']) else ['']*len(m['tab'])) for m,f in zip(BARS,FOUND+[None]*len(BARS))]                    # bass voice, from the stems
Mj=[dict(n=n,x=x,a=int(m.get('arpeggio',False)),gx=m.get('grace_offset',0),**({'t':m['t']} if 't' in m else {})) for m,(n,x) in zip(BARS,M)]
for m,v in zip(Mj,LOW): m['low']=v
HOLD=2                                                            # a fermata: this many eighths longer
for m,b in zip(Mj,BARS):
    size=b.get('len',6); t=m.get('t') or list(range(len(m['n'])))
    for k in b.get('hold',[]): t=[v+HOLD*(i>k) for i,v in enumerate(t)]; m['t']=t; size+=HOLD
    if size!=6: m['len']=size
    m.update({k:b[k] for k in('quiet','row') if k in b})
for some,bpm in PAGE.get('tempo',{}).items():                      # "tempo": {"1-6": 72}: bars of this page played at a speed of their own
    a,*b=map(int,some.split('-')); f=PAGE['bpm']/bpm
    for m in Mj[a-1:(b or [a])[0]]: m['t']=[round(v*f,4) for v in m.get('t') or range(len(m['n']))]; m['len']=round(m.get('len',6)*f,4)
for k,v in PAGE.get('repeat',{}).items(): Mj[v-1][k]=1            # start / first / end: bar numbers on this page
# independent check: written pitches read from the staff
staff=[m['staff'] for m in BARS]
N=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];O=[0]+PAGE['open_strings']
bad=0
for i,(m,s) in enumerate(zip(M,staff)):
    for p,(a,b) in enumerate(zip(m[0],s.split())):
        w=sorted(O[int(s_)]+above(k,int(f),int(at or 0))+12 for k,s_,f,at in(re.fullmatch(NOTE,q).groups() for q in a.split()) if k not in('x','d'))
        e=sorted(N.index(x[0])+('#' in x)-('b' in x)+12*(int(o)+1) for x,o in re.findall(r'([A-G][#b]?)(\d)',b))
        if w!=e: bad+=1; print('MISMATCH m',i+1,'pos',p+1,w,e)
print('TAB vs staff mismatches:',bad)
if bad: sys.exit(1)
order=lambda s:[i-1 for r in s.split() for i in range(int(r.split('-')[0]),int(r.split('-')[-1])+1)]      # "play": bars of the whole piece in the order they are played, "1-16 9-15 ..."
js=(ROOT/'player'/'player.js').read_text()
data=dict(title=T0,bpm=PAGE['bpm'],capo=PAGE['capo'],open=O,**({'play':order(PAGE['play'])} if 'play' in PAGE else {}),**{k:G[k] for k in('w','h','sx','tab','staff')},ink=R['d'],lines=G['lines']+R['lines'],shapes=R['shapes'],places=R['places'],bars=Mj)
(DIST/f'{NAME}.js').write_text('Score.add('+json.dumps(data,ensure_ascii=False,separators=(',',':'))+')\n')
copy_player()
(DIST/f'{PIECE}.html').write_text(f'<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{PIECE}</title><body>\n<script src="player.js"></script>\n<script src="guitar.js"></script>\n'+''.join(f'<script src="{n}.js"></script>\n' for n in piece_pages())+'<script>const player=Score.mount(document.body)</script>\n</body></html>\n')
open(OUT/f'{T0} 谱面.svg','w').write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -20 {G["w"]} {G["h"]+30}"><rect y="-20" width="100%" height="100%" fill="#fff"/><path fill-rule="evenodd" d="{G["d"]}"/><path d="{G["lines"]}"/></svg>')
open(OUT/f'{T0} 谱面（模板版）.svg','w').write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -20 {G["w"]} {G["h"]+30}"><rect y="-20" width="100%" height="100%" fill="#fff"/><path fill-rule="evenodd" d="{R["d"]}"/><path d="{G["lines"]}{R["lines"]}"/><g fill-rule="evenodd">{SY}</g></svg>')
ev=json.loads(subprocess.run(['node','-'],input=js+f"console.log(JSON.stringify(Score.build({json.dumps(Mj)},{O},{PAGE['capo']})))",stdout=subprocess.PIPE,check=True,text=True).stdout); print('events',len(ev))
midi.write(OUT/f'{T0}.mid',ev,[m.get('len',6) for m in Mj],PAGE['bpm'],PAGE.get('time','6/8'),PAGE.get('sharps',1))
print('written to',DIST,'and',OUT)
