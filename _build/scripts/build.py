"""Cut long recordings into clean clips of at most 30 s.
build.py tts_data records_dir [--write out_dir --max-cer X] [--only N]"""
import argparse,csv,json,re,subprocess,sys,difflib,os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
_a=sys.argv; sys.argv=[_a[0],_a[1]]; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cmp import norm,cues
sys.argv=_a
SR=24000; HOP=240; MAXL=30.0; MINL=1.5; PAD=0.2
def runs(q):
    d=np.diff(np.r_[0,q.astype(np.int8),0]); return list(zip(np.where(d==1)[0],np.where(d==-1)[0]))
def ed(a,b):
    p=np.arange(len(b)+1); B=np.array(list(b)) if b else np.array([],dtype='<U1'); idx=np.arange(len(b)+1)
    for i,c in enumerate(a,1):
        n=np.empty_like(p); n[0]=i
        if len(b): n[1:]=np.minimum(p[:-1]+(B!=c),p[1:]+1)
        p=np.minimum.accumulate(n-idx)+idx
    return int(p[-1])
def one(job):
    r,R,rec,out,maxcer=job; b=r['file'][:-4]
    W=[w for l in open(R/'asr_tinyasr'/f'{b}.words.jsonl') for w in json.loads(l)]
    pcm=subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(R/'audio'/r['file']),'-ac','1','-ar',str(SR),'-f','s16le','-'],capture_output=True,check=True).stdout
    x=np.frombuffer(pcm,np.int16); n=len(x)//HOP
    db=10*np.log10(np.mean((x[:n*HOP].reshape(n,HOP)/32768.)**2,axis=1)+1e-10)
    sp=np.percentile(db,90); q=db<sp-26
    # silence between each pair of words: cuts[i] = (quiet_start, quiet_end) after word i
    cut={}
    for i in range(len(W)-1):
        a,e=int((W[i]['start']+.04)*100),int((W[i+1]['start']+.08)*100)
        rr=[(v-u,u,v) for u,v in runs(q[a:e])]
        if rr:
            L,u,v=max(rr)
            if L>=15: cut[i]=((a+u)/100,(a+v)/100)
    # align the subtitle text to the ASR words
    toks=[(t,i) for i,w in enumerate(W) for t in norm(w['text'])]; h=[t for t,_ in toks]
    sub='srt' if r['subtitle']=='manual' else 'srt_auto'
    s=[w for _,_,t in cues(R/sub/f'{b}.srt') for w in norm(t)]
    pos=np.zeros(len(h)+1,int)
    for t,i,k,m,o in difflib.SequenceMatcher(None,s,h,autojunk=False).get_opcodes():
        for z in range(m,o): pos[z]=i+(z-m if t=='equal' else round((z-m)*(k-i)/(o-m)))
    pos[len(h)]=len(s); first={}
    for z,(_,i) in enumerate(toks): first.setdefault(i,z)
    def tok(i):
        while i<len(W) and i not in first: i+=1
        return first.get(i,len(h))
    clips=[]; i=0; edge0=False
    while i<len(W):
        t0=max(cut[i-1][1]-PAD,sum(cut[i-1])/2) if i-1 in cut else max(0,W[i]['start']-.25)
        best=None; j=i; hard=False
        while j<len(W):
            last=j==len(W)-1; gap=0 if last else W[j+1]['start']-W[j]['end']
            end=min(cut[j][0]+PAD,sum(cut[j])/2) if j in cut else (min(W[j]['end']+.35,n/100) if last or gap>1.5 else None)
            if end is not None:
                if end-t0>MAXL: break
                c=W[j]['text'][-1]; g=cut[j][1]-cut[j][0] if j in cut else 0
                rank=3 if c in '.؟!?' or last else 2 if c in '،؛:,' else 1 if g>=.3 else 0
                if rank and (best is None or rank>=best[0]): best=(rank,j,end)
                if last or gap>1.5: best=(max(rank,1),j,end); hard=j not in cut and not last; break
            elif W[j]['end']-t0>MAXL: break
            j+=1
        if best is None:   # no safe place to cut: skip to the next real silence
            k=i
            while k<len(W)-1 and not(k in cut and W[k]['end']-t0>5): k+=1
            clips.append((i,k,t0,W[k]['end'],['no_silence_to_cut'])); i=k+1; edge0=False; continue
        why=[]
        if edge0 or hard: why.append('edge_not_silent')
        if best[0]<2: why.append('ends_mid_sentence')
        clips.append((i,best[1],t0,best[2],why)); edge0=hard; i=best[1]+1
    recs=[]
    for i,j,t0,t1,why in clips:
        text=' '.join(w['text'] for w in W[i:j+1]); m,o=tok(i),tok(j+1)
        A=''.join(h[m:o]); B=''.join(s[pos[m]:pos[o]]); cer=ed(A,B)/max(len(A),len(B),1); d=t1-t0
        seg=db[int(t0*100):int(t1*100)]; snr=float(np.percentile(seg,90)-np.percentile(seg,5)) if len(seg) else 0
        cps=len(A)/max(d,.1); pk=float(np.abs(x[int(t0*SR):int(t1*SR)].astype(np.int32)).max())/32768 if d>0 else 0
        if d<MINL: why=why+['too_short']
        if d>MAXL: why=why+['too_long']
        if snr<22: why=why+['background_noise_or_music']
        if not 5<=cps<=24: why=why+['odd_speech_rate']
        recs.append(dict(id=f"{r['id']}_{len(recs):04d}",text=text,subtitle_text=' '.join(s[pos[m]:pos[o]]),video_id=r['id'],start=round(t0,2),end=round(t1,2),duration=round(d,2),cer=round(cer,4),snr=round(snr,1),cps=round(cps,1),peak=round(pk,3),reject=why))
    if out:
        for c in recs:
            if not c['reject'] and c['cer']<=maxcer: subprocess.run(['ffmpeg','-y','-v','error','-f','s16le','-ar',str(SR),'-ac','1','-i','-','-c:a','flac',str(out/f"{c['id']}.flac")],input=x[int(c['start']*SR):int(c['end']*SR)].tobytes(),check=True)
    (rec/f'{b}.json').write_text(json.dumps(recs,ensure_ascii=False)); return recs
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('data',type=Path); p.add_argument('rec',type=Path); p.add_argument('--write',type=Path); p.add_argument('--max-cer',type=float,default=0); p.add_argument('--only',type=int); p.add_argument('-j',type=int,default=6)
    a=p.parse_args(); a.rec.mkdir(parents=True,exist_ok=True)
    if a.write: a.write.mkdir(parents=True,exist_ok=True)
    rows=[r for r in csv.DictReader(open(a.data/'metadata.csv',encoding='utf-8-sig')) if (a.data/'asr_tinyasr'/f"{r['file'][:-4]}.words.jsonl").exists()]
    rows=sorted(rows,key=lambda r:float(r['seconds']))[:a.only]
    with Pool(a.j) as P: C=[c for v in P.imap_unordered(one,[(r,a.data,a.rec,a.write,a.max_cer) for r in rows]) for c in v]
    from collections import Counter
    H=lambda v:sum(c['duration'] for c in v)/3600
    ok=[c for c in C if not c['reject']]; tot=sum(float(r['seconds']) for r in rows)/3600
    print(f'{len(rows)} videos {tot:.2f}h -> {len(C)} clips {H(C):.2f}h; pass audio checks {len(ok)} {H(ok):.2f}h'); print(Counter(w for c in C for w in c['reject']))
    print('durations',np.percentile([c['duration'] for c in ok],[0,10,25,50,75,90,100])); print('snr',np.percentile([c['snr'] for c in C],[1,5,25,50,75])); print('cps',np.percentile([c['cps'] for c in C],[1,5,50,95,99]))
    for t in(.02,.03,.05,.08,.1,.15,.2): v=[c for c in ok if c['cer']<=t]; print(f'cer<={t}: {len(v)} clips {H(v):.2f}h = {H(v)/tot:.0%}')
