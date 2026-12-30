"""The finished page as a zip for a Xiaohongshu mini tool. Nothing is converted: the page already keeps the rules, they are only checked here.
python scripts/minitool.py <any page of the piece>        (after build.py)
Rules: https://miniapp-sandbox.xiaohongshu.com/minitool/doc (index.html on top, no inline script, no network, Chrome 61, zip up to 10 MiB)"""
import re,zipfile
from page import DIST,PIECE,copy_player,piece_pages
LIMIT=10*2**20
copy_player()                 # the pages may have been built with an older one
page=(DIST/f'{PIECE}.html').read_text(); files=re.findall(r'(?:src|href)="\./([^"]+)"',page)
bad=[q for q in (r'<script(?![^>]*\bsrc=)',r'\son\w+=',r'(?:src|href)="(?!\./)') if re.search(q,page)]
bad+=[f'{q} in player.js' for q in (r'\beval\(',r'\bfetch\(',r'XMLHttpRequest',r'WebAssembly',r'https?://(?!www\.w3\.org/)') if re.search(q,(DIST/'player.js').read_text())]
bad+=[f'{n} is missing' for n in files if not (DIST/n).exists()]
if bad: raise SystemExit('not allowed in a mini tool: '+', '.join(bad))
z=DIST/f'{PIECE}（小红书小工具）.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as f:
    f.writestr('index.html',page)
    for n in files: f.write(DIST/n,n)
size=z.stat().st_size; print('written to',z,f'{size/2**20:.2f} MiB,',len(piece_pages()),'pages')
if size>LIMIT: raise SystemExit('too big: the limit is 10 MiB')
