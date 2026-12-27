"""Verify every clip on its own, then assemble the dataset. final.py records_dir clips_dir recheck_dir out_dir [n_val n_test]"""
import csv,json,os,sys,random,subprocess
from collections import Counter,defaultdict
from multiprocessing.pool import ThreadPool
from pathlib import Path
rec,clips,re_,out=map(Path,sys.argv[1:5]); nv,nt=map(int,sys.argv[5:7]) if len(sys.argv)>5 else (4,4)
_a=sys.argv; sys.argv=['x','.']; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cmp import norm
from build import ed
T='/home/m15kh/m15kh/Own_Projects/evaluation_telegram_asr/transcribe'; M='/home/m15kh/TinyASR'; re_.mkdir(parents=True,exist_ok=True)
def again(p):
    o=re_/f'{p.stem}.jsonl'
    if o.exists(): return
    a=subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(p),'-ac','1','-ar','16000','-f','f32le','-'],capture_output=True,check=True).stdout
    r=subprocess.run([T,f'{M}/models/en-fa.tzf',f'{M}/runtime/models/silero_vad.onnx','fa','4','1'],input=a,capture_output=True,check=True).stdout
    t=o.with_suffix('.part'); t.write_bytes(r); t.rename(o)
with ThreadPool(12) as P: P.map(again,sorted(clips.glob('*.flac')),chunksize=4)
C=[c for f in sorted(rec.glob('*.json')) for c in json.load(open(f))]; good=[]; seen=set()
near=lambda a,b: ed(a,b)<=max(1,len(a)//3)
for c in C:
    p=clips/f"{c['id']}.flac"
    if not p.exists():
        if not c['reject']: c['reject']=['transcripts_disagree']
        continue
    a=norm(c['text']); h=[w for l in open(re_/f"{c['id']}.jsonl") for x in json.loads(l) for w in norm(x['text'])]
    A,B=''.join(a),''.join(h); key=A
    if not h or not near(A[:6],B[:6]) or not near(A[-6:],B[-6:]) or not(near(a[0],h[0]) or B.startswith(a[0])) or not(near(a[-1],h[-1]) or B.endswith(a[-1])): c['reject']=['edge_word_mismatch']
    elif ed(A,B)/max(len(A),1)>.05: c['reject']=['unstable_transcript']
    elif key in seen: c['reject']=['duplicate']
    else: seen.add(key); good.append(c)
vids=sorted({c['video_id'] for c in good}); random.Random(42).shuffle(vids)
sp={v:'validation' if i<nv else 'test' if i<nv+nt else 'train' for i,v in enumerate(vids)}
sh=lambda c:{tuple(w[i:i+8]) for w in[norm(c['text'])] for i in range(len(w)-7)}
tr=set().union(*(sh(c) for c in good if sp[c['video_id']]=='train'))
keep=[]
for c in good:
    if sp[c['video_id']]!='train' and sh(c)&tr: c['reject']=['also_in_train']
    else: keep.append(c)
if out.exists(): sys.exit(f'{out} already exists, not overwriting')
F=['file_name','text','video_id','start','end','duration']; by=defaultdict(list)
for c in keep: by[sp[c['video_id']]].append(c)
for s,v in by.items():
    (out/s/'clips').mkdir(parents=True)
    with open(out/s/'metadata.csv','w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,F,extrasaction='ignore'); w.writeheader()
        for c in v: os.link(clips/f"{c['id']}.flac",out/s/'clips'/f"{c['id']}.flac"); w.writerow(c|{'file_name':f"clips/{c['id']}.flac"})
rej=[c for c in C if c['reject']]
with open(out.parent/(out.name+'_rejected.csv'),'w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,['id','reject','text','subtitle_text','video_id','start','end','duration','cer'],extrasaction='ignore'); w.writeheader(); w.writerows(c|{'reject':' '.join(c['reject'])} for c in rej)
H=lambda v:sum(c['duration'] for c in v)/3600
print(f'candidates {len(C)} {H(C):.2f}h -> kept {len(keep)} {H(keep):.2f}h')
for s in('train','validation','test'): print(s,len({c['video_id'] for c in by[s]}),'videos',len(by[s]),'clips',f'{H(by[s]):.2f}h')
h=Counter()
for c in rej: h[c['reject'][0]]+=c['duration']/3600
print('rejected hours',{k:round(v,2) for k,v in h.most_common()})
