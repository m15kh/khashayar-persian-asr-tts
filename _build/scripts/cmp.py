"""Compare each SRT with the TinyASR words. usage: cmp.py tts_data out.csv"""
import csv,json,re,sys,unicodedata,difflib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
R=Path(sys.argv[1])
def norm(s):
    s=unicodedata.normalize('NFKC',s).lower().translate(str.maketrans('يىكةأإٱؤ','ییکهاااو')).replace('ۀ','ه').replace('ـ','')
    s=''.join(c for c in s if unicodedata.category(c)!='Mn')
    s=''.join(str(unicodedata.digit(c)) if c.isdigit() else c for c in s).replace('\u200c','')
    return re.sub(r'[^\w\s]|_',' ',s).split()
def cues(p):
    for b in re.split(r'\n\s*\n',p.read_text(encoding='utf-8-sig').strip()):
        L=b.splitlines()
        m=re.match(r'(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)',L[1]) if len(L)>2 else None
        if m:
            g=list(map(int,m.groups())); t=lambda x:x[0]*3600+x[1]*60+x[2]+x[3]/1000
            yield t(g[:4]),t(g[4:]),' '.join(L[2:])
def one(r):
    b=r['file'][:-4]; j=R/'asr_tinyasr'/f'{b}.words.jsonl'
    if not j.exists(): return None
    d='srt' if r['subtitle']=='manual' else 'srt_auto'
    a=[w for _,_,t in cues(R/d/f'{b}.srt') for w in norm(t)]
    h=[w for l in open(j) for x in json.loads(l) for w in norm(x['text'])]
    diff=0; sp=0; ex=Counter()
    for t,i,k,m,n in difflib.SequenceMatcher(None,a,h,autojunk=False).get_opcodes():
        if t=='equal': continue
        if ''.join(a[i:k])==''.join(h[m:n]): sp+=1; continue   # only word-spacing differs
        diff+=max(k-i,n-m); ex[(' '.join(a[i:k]),' '.join(h[m:n]))]+=1
    return dict(file=b,kind=r['subtitle'],hours=float(r['seconds'])/3600,srt_words=len(a),asr_words=len(h),differ=round(diff/max(len(a),1),4),title=r['title']),ex
if __name__=='__main__':
    rows=list(csv.DictReader(open(R/'metadata.csv',encoding='utf-8-sig')))
    with Pool(8) as p: res=[x for x in p.imap_unordered(one,rows) if x]
    out=sorted((x for x,_ in res),key=lambda x:-x['differ']); ex=sum((e for _,e in res),Counter())
    with open(sys.argv[2],'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,out[0]); w.writeheader(); w.writerows(out)
    for k in('manual','auto'):
        v=[x for x in out if x['kind']==k]
        if v: print(k,len(v),'files; words differing',f"{sum(x['differ']*x['srt_words'] for x in v)/sum(x['srt_words'] for x in v):.1%}",'range',v[-1]['differ'],v[0]['differ'])
    print('worst:'); [print(x['file'],x['kind'],x['differ'],x['srt_words'],x['asr_words'],x['title']) for x in out[:12]]
    print('common differences (srt -> asr):'); [print(n,a or '-','->',b or '-') for (a,b),n in ex.most_common(50)]
