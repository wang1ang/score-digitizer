"""Notes -> MIDI file (6/8, G major, steel guitar). A string rings until it is played again."""
import struct
def write(path,ev,bars,bpm,time="6/8",sharps=1):
    """bars: length of every bar in eighths; time: the usual bar, sharps: of the key (flats: below 0)"""
    T=480;E=T//2;ms=[];b=0;was=6;end=sum(bars)
    for n in bars:
        if n!=was and n==int(n): n=int(n); ms.append((round(b*E),-1,b'\xff\x58\x04'+(bytes([n//2,2,24,8]) if n in(2,4,8) else bytes([n,3,36,8]))))      # 2/4 or 9/8 for a while
        was=n if n==int(n) else was;b+=n      # a bar at a speed of its own is no change of meter
    for i,e in enumerate(ev):
        if not e['s'] or e['k']=='d': continue                                        # silence: ends every string, sounds nothing itself
        nx=min([x['b'] for x in ev[i+1:] if x['s'] in(e['s'],0)]+[e['b']+6,end+2]); a=max(0,round(e['b']*E)); z=a+30 if e['k']=='x' else max(a+20,round(nx*E)-2)
        ms+=[(a,1,bytes([0x90,e['midi'],min(127,int(e['v']*105))])),(z,0,bytes([0x80,e['midi'],0]))]
    ms.sort(key=lambda q:q[:2])
    def vl(n):
        b=[n&127]
        while n>>7: n>>=7; b.insert(0,(n&127)|128)
        return bytes(b)
    tr=b'\0\xff\x51\x03'+int(60e6/bpm).to_bytes(3,'big')+b'\0\xff\x58\x04'+(b'\x06\x03\x24\x08' if time=='6/8' else bytes([int(time.split('/')[0]),int(time.split('/')[1]).bit_length()-1,24,8]))+b'\0\xff\x59\x02'+bytes([sharps&255,0])+b'\0\xc0\x19';t=0
    for a,_,b in ms: tr+=vl(a-t)+b; t=a
    tr+=b'\0\xff\x2f\0'
    open(path,'wb').write(b'MThd'+struct.pack('>IHHH',6,0,1,T)+b'MTrk'+struct.pack('>I',len(tr))+tr)
