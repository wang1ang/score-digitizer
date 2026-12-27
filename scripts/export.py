"""Whole piece, all pages, repeats played: one MIDI, one audio file, and one html that can be sent to someone.
python scripts/export.py <any page of the piece>"""
import json,re,subprocess
import browser,midi
from page import DIST,PAGE,PIECE,WORK,copy_player,piece_pages
copy_player()                 # the pages may have been built with an older one
js=(DIST/'player.js').read_text()+''.join((DIST/f'{n}.js').read_text() for n in piece_pages())+'console.log(JSON.stringify(Score.sequence(Score.pages)))'
q=json.loads(subprocess.run(['node','-'],input=js,stdout=subprocess.PIPE,check=True,text=True).stdout)
midi.write(DIST/f'{PIECE}.mid',q['notes'],q['len'],PAGE['bpm'],PAGE.get('time','6/8'),PAGE.get('sharps',1)); print(len(q['order']),'bars played,',len(q['notes']),'notes; order',[i+1 for i in q['order']])
h=re.sub(r'<script src="([^"]+)"></script>',lambda m:'<script>'+(DIST/m[1]).read_text().replace('</script','<\\/script')+'</script>',(DIST/f'{PIECE}.html').read_text())
f=DIST/f'{PIECE}（单文件）.html'; f.write_text(h); print('written to',f)
got=browser.run("""onerror=e=>fetch('/result?ERR '+e);player.render().then(b=>{const L=b.getChannelData(0),R=b.getChannelData(1),o=new Float32Array(2*L.length);for(let i=0;i<L.length;i++){o[2*i]=L[i];o[2*i+1]=R[i]}return fetch('/audio',{method:'POST',body:o})}).catch(e=>fetch('/result?ERR '+e))""",[f'--screenshot={WORK/"export.png"}'],50,60)
if not got or isinstance(got[0],str): raise SystemExit(f'no audio: {got}')
subprocess.run(['ffmpeg','-v','error','-y','-f','f32le','-ar','48000','-ac','2','-i','-','-af','loudnorm=I=-17:TP=-1.5:LRA=11','-ar','48000','-c:a','aac','-b:a','192k',DIST/f'{PIECE}.m4a'],input=got[0],check=True); print('audio',len(got[0])//8//48000,'s')
