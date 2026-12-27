"""Play the finished page in headless Chrome for ~2 s; fail unless it makes sound. Saves check.png."""
import json,re
from page import NAME,ROOT,WORK,piece_pages
import browser
FIRST=sum(len(json.loads((ROOT/'build'/n/'bars.json').read_text())['bars']) for n in piece_pages()[:piece_pages().index(NAME)])      # where this page starts
OWN=len(json.loads((WORK/'bars.json').read_text())['bars'])
TEST="""onerror=e=>fetch('/result?ERR '+e);player.ready.then(()=>{player.bar(START+7);document.getElementById('play').click();const ac=player.audio,a=ac.createAnalyser();player.output.connect(a);let pk=0;const d=new Float32Array(2048);setInterval(()=>{a.getFloatTimeDomainData(d);for(const v of d)pk=Math.max(pk,Math.abs(v))},20);setTimeout(()=>{fetch('/result?peak='+pk.toFixed(2)+'&state='+ac.state+'&notes='+player.notes.length);scrollTo(0,0)},1800)})""".replace('START+7',str(FIRST+min(7,OWN-2)))
HIGH=1650*len(piece_pages())+120; ZOOM=min(2,16000/HIGH)      # Chrome takes no picture taller than 16384 dots
shot=WORK/'check.png'; shot.unlink(missing_ok=True)
got=browser.run(TEST,[f'--window-size=1150,{HIGH}',f'--force-device-scale-factor={ZOOM:.3f}',f'--screenshot={shot}'],10)
print(got,'screenshot:',shot if shot.exists() else 'MISSING')
m=re.search(r'peak=([\d.]+)&state=running',' '.join(got))
if not m or float(m[1])<.05 or 'ERR' in ' '.join(got) or not shot.exists(): raise SystemExit('playback check FAILED')
print('playback check ok')
