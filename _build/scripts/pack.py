"""Pack hf_dataset (flac + csv) into Parquet files of about 450 MB, then compare every clip with the original."""
import csv,json,sys,shutil,hashlib
from multiprocessing import Pool
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
R=Path(__file__).resolve().parents[2]; I=R/'hf_dataset'; O=R/'hf_parquet'
val=lambda t:{'dtype':t,'_type':'Value'}
feat={'audio':{'sampling_rate':24000,'_type':'Audio'},'text':val('string'),'video_id':val('string'),'start':val('float64'),'end':val('float64'),'duration':val('float64')}
sch=pa.schema([('audio',pa.struct([('bytes',pa.binary()),('path',pa.string())])),('text',pa.string()),('video_id',pa.string()),('start',pa.float64()),('end',pa.float64()),('duration',pa.float64())],metadata={'huggingface':json.dumps({'info':{'features':feat}})})
def shard(j):
    s,k,n,rows=j; p=O/'data'/f'{s}-{k:05d}-of-{n:05d}.parquet'
    with pq.ParquetWriter(p,sch,compression='zstd') as w:
        for a in range(0,len(rows),100):
            w.write_table(pa.Table.from_pylist([{'audio':{'bytes':(I/s/r['file_name']).read_bytes(),'path':Path(r['file_name']).name},'text':r['text'],'video_id':r['video_id'],**{c:float(r[c]) for c in('start','end','duration')}} for r in rows[a:a+100]],schema=sch))
    i=0
    for b in pq.ParquetFile(p).iter_batches(100):
        for x in b.to_pylist():
            r=rows[i]; i+=1
            assert x['audio']['path']==Path(r['file_name']).name and x['audio']['bytes']==(I/s/r['file_name']).read_bytes() and x['text']==r['text'] and x['start']==float(r['start'])
    assert i==len(rows); return p.name,i,p.stat().st_size
if __name__=='__main__':
    if O.exists(): sys.exit(f'{O} already exists')
    (O/'data').mkdir(parents=True); jobs=[]
    for s in('train','validation','test'):
        rows=list(csv.DictReader(open(I/s/'metadata.csv',encoding='utf-8'))); size=sum((I/s/r['file_name']).stat().st_size for r in rows); n=max(1,round(size/450e6)); q=-(-len(rows)//n)
        jobs+=[(s,k,n,rows[k*q:(k+1)*q]) for k in range(n)]
    with Pool(4) as P: res=P.map(shard,jobs,chunksize=1)
    for r in res: print(r[0],r[1],'clips',round(r[2]/1e6),'MB')
    print('total',sum(r[1] for r in res),'clips, all identical to the originals')
    t=(I/'README.md').read_text(); m='tags:\n'; assert t.count(m)==1
    (O/'README.md').write_text(t.replace(m,'configs:\n- config_name: default\n  data_files:\n  - split: train\n    path: data/train-*\n  - split: validation\n    path: data/validation-*\n  - split: test\n    path: data/test-*\n'+m))
