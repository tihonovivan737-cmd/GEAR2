"""Deterministically split prior train.jsonl into calibration, distill and dev.
Never use eval.jsonl for tuning. Refuses exact overlap with held-out data.
"""
import argparse, hashlib, json, pathlib

def digest(text):
    return hashlib.sha256(' '.join(text.split()).encode('utf-8')).hexdigest()

def read(path):
    with path.open(encoding='utf-8') as f:
        for lineno,line in enumerate(f,1):
            if not line.strip(): continue
            row=json.loads(line)
            if not isinstance(row.get('text'),str) or not row['text'].strip():
                raise ValueError(f'{path}:{lineno}: missing text')
            yield row

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--train',type=pathlib.Path,required=True); ap.add_argument('--eval',type=pathlib.Path,required=True); ap.add_argument('--out',type=pathlib.Path,required=True); ap.add_argument('--seed',default='42'); args=ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()): raise SystemExit('output directory must be empty')
    held={digest(r['text']) for r in read(args.eval)}
    rows=list(read(args.train)); seen=set(); buckets={'calibration':[],'distill':[],'dev':[]}
    for row in rows:
        h=digest(row['text'])
        if h in held: raise ValueError('exact train/eval overlap detected: '+h)
        if h in seen: continue
        seen.add(h)
        v=int(hashlib.sha256((args.seed+':'+h).encode()).hexdigest()[:16],16)%100
        key='calibration' if v<75 else ('distill' if v<90 else 'dev')
        buckets[key].append(row)
    if any(not v for v in buckets.values()): raise ValueError('a split is empty; provide more documents')
    args.out.mkdir(parents=True,exist_ok=True)
    counts={}
    for split, vals in buckets.items():
        counts[split]=len(vals)
        with (args.out/(split+'.jsonl')).open('w',encoding='utf-8') as f:
            for row in vals: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    (args.out/'manifest.json').write_text(json.dumps({'seed':args.seed,'counts':counts,'exact_overlap_check':True,'note':'No near-duplicate check; independently inspect provenance.'},indent=2),encoding='utf-8')
    print(counts)
if __name__=='__main__': main()
