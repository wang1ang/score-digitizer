"""Open the finished piece in headless Chrome with a test script added; returns what the script sends to /result."""
import http.server,subprocess,tempfile,threading,time
from page import DIST,PIECE
CHROME='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
TYPES={'.js':'text/javascript','.css':'text/css'}
def run(script,args,hold,timeout=30):
    html=(DIST/f'{PIECE}.html').read_text().replace('</body>','<img src="/slow" width=0 height=0><script>'+script+'</script></body>').encode(); got=[]
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(s):
            if s.path.startswith('/result'): got.append(s.path[8:]); done.set()
            if s.path=='/slow': done.wait(hold); time.sleep(.3)      # keeps the page "loading" until the test is over
            f=DIST/s.path[1:]; body=html if s.path=='/' else f.read_bytes() if f.suffix in TYPES and f.is_file() else None
            s.send_response(204 if body is None else 200)
            s.send_header('Content-Type',TYPES.get(f.suffix,'text/html; charset=utf-8'))
            s.end_headers()
            if body: s.wfile.write(body)
        def do_POST(s):
            got.append(s.rfile.read(int(s.headers['Content-Length']))); s.send_response(204); s.end_headers(); done.set()
        def log_message(*a): pass
    done=threading.Event(); srv=http.server.ThreadingHTTPServer(('127.0.0.1',0),H); threading.Thread(target=srv.serve_forever,daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        try: subprocess.run([CHROME,'--headless=new','--autoplay-policy=no-user-gesture-required','--disable-audio-output','--user-data-dir='+d,*args,f'http://127.0.0.1:{srv.server_port}/'],timeout=timeout,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired: print('Chrome timed out')
    return got
