# make_bgl_sample.py - turns the BGL log (Loghub) into a small sample file for Paper 2.
# Usage:  python make_bgl_sample.py  C:\path\to\BGL.log
# Output: bgl_sample.txt  (one sequence per line: <letters> TAB TRUE/FALSE) - send this small file to Claude.
# Method: each BGL line starts with "-" (normal) or an alert label. Lines are turned into event types by masking numbers/addresses
# in the message, the 51 most frequent event types get a letter each (all others share one letter), then every window of 20
# consecutive lines becomes one sequence. A window is anomalous (FALSE) if it holds at least one alert line, normal (TRUE) otherwise.
# 3000 normal and 3000 anomalous windows are drawn at random (seed 1); duplicates are removed first.
import sys,re,random
from collections import Counter
W=20; PER=3000; LETTERS="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXY"; OTHER="Z"
path=sys.argv[1] if len(sys.argv)>1 else "BGL.log"
num=re.compile(r"0x[0-9a-fA-F]+|\b[0-9a-fA-F]{6,}\b|\d+")
def event(parts):
    msg=" ".join(parts[8:]) if len(parts)>8 else " ".join(parts[5:])   # text after "RAS <COMP> <LEVEL>"
    comp=" ".join(parts[6:8]) if len(parts)>8 else ""
    return comp+"|"+num.sub("*",msg)[:80]
labels=[];events=[]
with open(path,errors="ignore") as f:
    for line in f:
        p=line.split()
        if len(p)<6: continue
        labels.append(p[0]!="-"); events.append(event(p))
        if len(events)%1000000==0: print(len(events),"lines read",flush=True)
print(len(events),"lines total;",sum(labels),"alert lines")
top=[e for e,_ in Counter(events).most_common(len(LETTERS))]
sym={e:LETTERS[i] for i,e in enumerate(top)}
print("event types:",len(set(events)),"; letters used:",len(sym))
code=[sym.get(e,OTHER) for e in events]
pos=set();neg=set()
step=W//2
for i in range(0,len(code)-W+1,step):
    s="".join(code[i:i+W]); (neg if any(labels[i:i+W]) else pos).add(s)
neg-=pos
print("distinct windows: normal",len(pos),"anomalous",len(neg))
rng=random.Random(1); n=min(PER,len(pos),len(neg))
P=rng.sample(sorted(pos),n); N=rng.sample(sorted(neg),n)
with open("bgl_sample.txt","w") as o:
    for s in P: o.write(s+"\tTRUE\n")
    for s in N: o.write(s+"\tFALSE\n")
print("wrote bgl_sample.txt with",2*n,"sequences")
