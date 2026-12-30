"""Whole piece, all pages, repeats played: one MIDI, one audio file, and one html that can be sent to someone.
python scripts/export.py <any page of the piece>"""
import json,re,subprocess
import browser,midi
from page import DIST,PAGE,PIECE,WORK,copy_player,piece_pages
copy_player()                 # the pages may have been built with an older one
js=(DIST/'player.js').read_text()+''.join((DIST/f'{n}.js').read_text() for n in piece_pages())+'console.log(JSON.stringify(Score.sequence(Score.pages)))'
q=json.loads(subprocess.run(['node','-'],input=js,stdout=subprocess.PIPE,check=True,text=True).stdout)
midi.write(DIST/f'{PIECE}.mid',q['notes'],q['len'],PAGE['bpm'],PAGE.get('time','6/8'),PAGE.get('sharps',1)); print(len(q['order']),'bars played,',len(q['notes']),'notes; order',[i+1 for i in q['order']])
was=WORK.parent/piece_pages()[0]/'played.json'; starts=[sum(q['len'][:k]) for k in range(len(q['len']))]
now=[[n['m']+1,n['s'],n.get('f',0),n.get('k',''),n['p'],round(n['b']-max(s for s,i in zip(starts,q['order']) if i==n['m'] and s<=n['b']+.5),3),round(n.get('v',0),3),n.get('to',0),n.get('begin',0),n.get('clear',0)] for n in q['notes']]
if was.exists():      # what a change did elsewhere: only the bars asked for should be here
    old=json.loads(was.read_text()); bar=lambda N,c:{b:{(*n[1:5],*n[c]) for n in N if n[0]==b} for b in {n[0] for n in N}}
    for what,c in(('timing',slice(5,6)),('strength',slice(6,7)),('slides',slice(7,10))): a,b=bar(old,c),bar(now,c); print('changed since the last export,',what+': bars',[k for k in sorted({*a,*b}) if a.get(k)!=b.get(k)])
was.write_text(json.dumps(now))
h=re.sub(r'<link rel="stylesheet" href="([^"]+)">',lambda m:'<style>'+(DIST/m[1]).read_text()+'</style>',(DIST/f'{PIECE}.html').read_text())
h=re.sub(r'<script src="([^"]+)"></script>',lambda m:'<script>'+(DIST/m[1]).read_text().replace('</script','<\\/script')+'</script>',h)
f=DIST/f'{PIECE}（单文件）.html'; f.write_text(h); print('written to',f)
got=browser.run("""onerror=e=>fetch('/result?ERR '+e);Score.opened.then(p=>p.render()).then(b=>{const L=b.getChannelData(0),R=b.getChannelData(1),o=new Float32Array(2*L.length);for(let i=0;i<L.length;i++){o[2*i]=L[i];o[2*i+1]=R[i]}return fetch('/audio',{method:'POST',body:o})}).catch(e=>fetch('/result?ERR '+e))""",[f'--screenshot={WORK/"export.png"}'],170,180)
if not got or isinstance(got[0],str): raise SystemExit(f'no audio: {got}')
subprocess.run(['ffmpeg','-v','error','-y','-f','f32le','-ar','48000','-ac','2','-i','-','-ac','1','-ar','22050',WORK.parent/piece_pages()[0]/'played.wav'],input=got[0],check=True)      # as the page plays it, for follow.py: the levelling below lifts quiet sections
subprocess.run(['ffmpeg','-v','error','-y','-f','f32le','-ar','48000','-ac','2','-i','-','-af','loudnorm=I=-17:TP=-1.5:LRA=11','-ar','48000','-c:a','aac','-b:a','192k',DIST/f'{PIECE}.m4a'],input=got[0],check=True); print('audio',len(got[0])//8//48000,'s')
