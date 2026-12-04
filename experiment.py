"""Experimental GEAR² pipeline for Transformers Inkling2Loop.

This reference implementation masks experts at inference but retains their
weights. It does not export a smaller model or integrate with PolyStrata.
"""
import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from gear2_torch import install
from measure import Monitor, prepare_tasks, task_accuracy, generation_speed


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def read_records(path):
    records=[]
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                obj=json.loads(line)
                if not isinstance(obj.get('text'),str): raise ValueError(f'{path}: missing text')
                records.append(obj)
    if not records: raise ValueError(f'{path}: empty dataset')
    return records


def batches(records, tokenizer, max_tokens, limit):
    count=0
    for row in records:
        encoded=tokenizer(row['text'],return_tensors='pt',truncation=True,max_length=max_tokens)
        if encoded['input_ids'].shape[-1] < 2: continue
        yield encoded['input_ids']
        count+=1
        if count>=limit: break
    if not count: raise ValueError('No usable tokenized examples')


def set_mode(wrappers, mode, tau=None):
    for _,wrapper in wrappers:
        wrapper.mode=mode
        if tau is not None: wrapper.tau=tau


def logits(model, ids):
    return model(input_ids=ids.to(model.get_input_embeddings().weight.device),use_cache=False).logits.float()


@torch.no_grad()
def nll(model, tokenizer, records, max_tokens, limit):
    total=0.; tokens=0
    for ids in batches(records,tokenizer,max_tokens,limit):
        pred=logits(model,ids)[:,:-1,:]
        target=ids[:,1:].to(pred.device)
        total+=F.cross_entropy(pred.reshape(-1,pred.shape[-1]),target.reshape(-1),reduction='sum').item()
        tokens+=target.numel()
    return {'nll':total/tokens,'perplexity':math.exp(min(total/tokens,50)), 'tokens':tokens}


def save_checkpoint(path, wrappers, extra):
    # Do not serialize frozen model weights or temporary calibration accumulators.
    tensors={}
    for name,w in wrappers:
        tensors[name]={k:getattr(w,k).detach().cpu() for k in ('A','B','keep','mean','scale','error')}
    torch.save({'layers':tensors,'metadata':extra},path)


def save_compacted(path, wrappers, extra):
    layers={}
    for name,w in wrappers:
        layers[name]={k:getattr(w,k).detach().cpu() for k in ('A','B','keep','mean','scale','error','expert_map')}
        layers[name]['gate_up_proj']=w.base.gate_up_proj.detach().cpu()
        layers[name]['down_proj']=w.base.down_proj.detach().cpu()
    torch.save({'layers':layers,'metadata':extra},path)


def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed)
    if args.device_map == 'auto' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for the full Inkling experiment')
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    paths={key:args.data/(key+'.jsonl') for key in ('calibration','distill','dev')}
    paths['eval']=args.eval
    sets={name:read_records(path) for name,path in paths.items()}
    # Verify exact disjointness again even if files were prepared elsewhere.
    digests={k:{hashlib.sha256(' '.join(r['text'].split()).encode()).digest() for r in v} for k,v in sets.items()}
    for i,a in enumerate(digests):
        for b in list(digests)[i+1:]:
            if digests[a] & digests[b]: raise ValueError(f'exact duplicate between {a} and {b}')
    manifest={'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              'file_sha256':{k:sha(v) for k,v in paths.items()},'torch':torch.__version__,
              'cuda':torch.version.cuda,'adaptations':['shared loop-pass statistics and residual','REAP-like ranking', 'physical compaction after training' if args.compact else 'logical masking only'],
              'limitations':['no PolyStrata export','peak GPU values reflect this process, not all GPU processes'],
              'python':sys.version,'gpu_names':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
              'source_hashes':{p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('gear2_torch.py'),Path(__file__).with_name('measure.py'))}}
    try: manifest['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception: manifest['git_commit']=None
    try: manifest['pip_freeze']=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()
    except Exception: manifest['pip_freeze']=None
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    if args.gguf_file:
        from inkling_gguf import load, SHA, TOKENIZER_REPO, TOKENIZER_REV
        from huggingface_hub import hf_hub_download
        from transformers import PreTrainedTokenizerFast
        tokenizer_file = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REV)
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_file)
        if tokenizer.encode("Hello, world!", add_special_tokens=False) != [32269, 11, 150770, 0]:
            raise RuntimeError("Inkling tokenizer sanity check failed")
        path = Path(args.gguf_file).expanduser()
        model = load(path, args.weight_cache, args.device_map)
        manifest.update(gguf_sha256=SHA, tokenizer_revision=TOKENIZER_REV,
                        layer_devices=model.gear2_layer_devices,
                        weight_execution="GGUF decoded to FP16 with designated FP32 modules")
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    else:
        tokenizer=AutoTokenizer.from_pretrained(args.model,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(args.model,device_map=args.device_map,
                                                  dtype=torch.float16,trust_remote_code=False)
    if model.config.model_type not in ('inkling2_loop','inkling2_loop_text'):
        raise ValueError(f'not Inkling2Loop: {model.config.model_type}')
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    wrappers=install(model,args.rank)
    print(f'Found {len(wrappers)} physical MoE layers',flush=True)
    input_device=model.get_input_embeddings().weight.device
    if input_device.type == 'meta': raise RuntimeError('input embeddings are offloaded to meta; choose a supported device map')
    set_mode(wrappers,'calibrate')
    with torch.no_grad():
        for step,ids in enumerate(batches(sets['calibration'],tokenizer,args.sequence_length,args.calibration_samples),1):
            logits(model,ids)
            if step%10==0: print('calibration',step,flush=True)
    for name,w in wrappers:
        try: w.finalize(args.prune_fraction)
        except RuntimeError as e: raise RuntimeError(f'{name}: {e}') from e
    per_expert=[w.base.gate_up_proj[0].numel()+w.base.down_proj[0].numel() for _,w in wrappers]
    total_slots=sum(w.n for _,w in wrappers); kept_slots=sum(int(w.keep.sum()) for _,w in wrappers)
    expert_params=sum(w.n*p for (_,w),p in zip(wrappers,per_expert))
    kept_params=sum(int(w.keep.sum())*p for (_,w),p in zip(wrappers,per_expert))
    total_params=sum(t.numel() for t in model.parameters())
    print(f'Prune {args.prune_fraction:.0%}: {total_slots-kept_slots}/{total_slots} experts removed '
          f'({(total_slots-kept_slots)//max(1,len(wrappers))} per layer), expert params '
          f'{expert_params/1e9:.2f}B -> {kept_params/1e9:.2f}B, total model '
          f'{total_params/1e9:.2f}B -> {(total_params-expert_params+kept_params)/1e9:.2f}B', flush=True)
    scores={}
    for tau in (0.90,0.95,0.98,0.99,1.0):
        set_mode(wrappers,'gear',tau)
        scores[str(tau)]=nll(model,tokenizer,sets['dev'],args.sequence_length,args.dev_samples)['nll']
        print('threshold',tau,'NLL',scores[str(tau)],flush=True)
    best=min(scores,key=lambda x:(scores[x],-float(x))); set_mode(wrappers,'gear2',float(best))
    params=[p for _,w in wrappers for p in (w.A,w.B)]
    optimizer=torch.optim.AdamW(params,lr=args.learning_rate)
    train=list(batches(sets['distill'],tokenizer,args.sequence_length,args.distill_samples))
    model.eval()  # freeze dropout; gradients remain enabled for A/B
    dev_eval=list(batches(sets['dev'],tokenizer,args.sequence_length,args.dev_eval_batches))
    @torch.no_grad()
    def dev_metrics():
        kl=nll_total=tokens=0
        for ids in dev_eval:
            set_mode(wrappers,'teacher'); teacher=logits(model,ids)
            set_mode(wrappers,'gear2',float(best)); student=logits(model,ids)
            kl+=F.kl_div(F.log_softmax(student[:,:-1],dim=-1),F.softmax(teacher[:,:-1],dim=-1),reduction='sum').item()
            target=ids[:,1:].to(student.device)
            nll_total+=F.cross_entropy(student[:,:-1].reshape(-1,student.shape[-1]),target.reshape(-1),reduction='sum').item()
            tokens+=target.numel()
        return kl/tokens,nll_total/tokens
    history=[]; best_kl=float('inf'); best_state=None; step=0
    total_steps=args.distill_epochs*len(train)
    for epoch in range(args.distill_epochs):
        random.shuffle(train)
        for ids in train:
            set_mode(wrappers,'teacher')
            with torch.no_grad(): teacher=logits(model,ids).detach()
            set_mode(wrappers,'gear2',float(best))
            optimizer.zero_grad(set_to_none=True)
            student=logits(model,ids)
            loss=F.kl_div(F.log_softmax(student[:,:-1],dim=-1),F.softmax(teacher[:,:-1],dim=-1),reduction='sum')/(ids.shape[1]-1)
            if not torch.isfinite(loss): raise RuntimeError('non-finite distillation loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.0)
            optimizer.step()
            step+=1
            history.append(float(loss.detach().cpu()))
            if step%args.log_every==0 or step==total_steps:
                kl,dev_nll=dev_metrics()
                print(f'step {step}/{total_steps} epoch {epoch+1}/{args.distill_epochs} KL {history[-1]:.6f} dev_kl {kl:.6f} dev_nll {dev_nll:.6f}',flush=True)
                if kl<best_kl:
                    best_kl=kl
                    best_state=[{k:getattr(w,k).detach().cpu().clone() for k in ('A','B')} for _,w in wrappers]
            else:
                print('step',step,'KL',history[-1],flush=True)
    if best_state is not None:
        for (_,w),state in zip(wrappers,best_state):
            for k in ('A','B'): getattr(w,k).data.copy_(state[k].to(getattr(w,k).device))
        print(f'Restored residual with best dev KL {best_kl:.6f}',flush=True)
    save_checkpoint(out/'gear2.pt',wrappers,{'threshold':float(best),'rank':args.rank,'prune_fraction':args.prune_fraction,'distill_epochs':args.distill_epochs,'best_dev_kl':best_kl})
    tasks=prepare_tasks(args.task_limit,args.seed) if args.task_limit else []
    (out/'tasks.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf-8')
    results={'threshold_nll':scores,'selected_threshold':float(best),'training_kl':history,
             'distillation':{'samples':args.distill_samples,'epochs':args.distill_epochs,
                             'steps':step,'best_dev_kl':best_kl},
             'pruning':{'prune_fraction':args.prune_fraction,
                        'experts_total':total_slots,'experts_removed':total_slots-kept_slots,
                        'experts_per_layer':total_slots//max(1,len(wrappers)),
                        'kept_per_layer':kept_slots//max(1,len(wrappers)),
                        'expert_params_total':expert_params,'expert_params_kept':kept_params,
                        'total_params':total_params,
                        'total_params_after_prune':total_params-expert_params+kept_params},
             'eval':{}}
    order={'teacher':0,'gear':1,'gear2':2}
    modes={m.strip() for m in args.eval_modes.split(',') if m.strip()}
    unknown=modes-set(order)
    if not modes or unknown: raise ValueError(f'eval-modes must be a non-empty subset of {sorted(order)}, got {sorted(unknown)}')
    modes=sorted(modes,key=order.get)
    compacted=False
    for mode in modes:
        if mode!='teacher' and args.compact and not compacted:
            # Compare before/after compaction on identical inputs before reporting it.
            set_mode(wrappers,'gear',float(best))
            ids=next(batches(sets['dev'],tokenizer,args.sequence_length,1))
            with torch.no_grad(): before=logits(model,ids).detach().cpu()
            for _,w in wrappers: w.compact()
            with torch.no_grad(): after=logits(model,ids).detach().cpu()
            max_diff=(before-after).abs().max().item()
            if max_diff > 1e-3: raise RuntimeError(f'compaction changed logits: max abs difference {max_diff}')
            results['compaction_max_logit_difference']=max_diff
            save_compacted(out/'compacted-experts.pt',wrappers,{'model':args.model,'gguf_file':args.gguf_file,'threshold':float(best)})
            compacted=True
        set_mode(wrappers,mode,float(best))
        for i in range(torch.cuda.device_count()): torch.cuda.reset_peak_memory_stats(i)
        started=time.perf_counter()
        with Monitor() as monitor:
            result=nll(model,tokenizer,sets['eval'],args.sequence_length,args.eval_samples)
            if tasks: result['accuracy']=task_accuracy(model,tokenizer,tasks)
            result['generation']=generation_speed(model,tokenizer,'Explain what a Python function is.',args.generation_tokens)
        result['elapsed_s']=time.perf_counter()-started
        result['torch_peak_vram_bytes']=[torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())]
        result['process_memory']=monitor.report()
        # Separate instrumented one-pass count: FFN execution multiplicity includes loop visits.
        for _,w in wrappers:
            w.observed_tokens=0; w.expert_token_evaluations=0; w.instrument=True
        ids=next(batches(sets['eval'],tokenizer,args.sequence_length,1))
        with torch.no_grad(): logits(model,ids)
        result['routed_expert_parameter_uses_per_token']=sum(
            w.expert_token_evaluations*(w.base.gate_up_proj[0].numel()+w.base.down_proj[0].numel())
            for _,w in wrappers)/ids.numel()
        result['parameter_count_note']='Routed FFN expert parameter uses only; includes repeated visits and excludes attention, shared components and residual. Not total unique active parameters.'
        for _,w in wrappers: w.instrument=False
        results['eval'][mode]=result
        print(mode,results['eval'][mode],flush=True)
        (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--model',help='HF repo or local model folder with tokenizer and config')
    source.add_argument('--gguf-file',help='local Inkling 2 Mini UD-Q2_K_XL GGUF path')
    p.add_argument('--weight-cache',type=Path,default=Path.home()/'.cache/gear2')
    p.add_argument('--data',type=Path,required=True,help='directory from split_data.py')
    p.add_argument('--eval',type=Path,required=True,help='untouched held-out JSONL')
    p.add_argument('--output',type=Path,required=True,help='new output directory')
    p.add_argument('--device-map',default='auto'); p.add_argument('--rank',type=int,default=32)
    p.add_argument('--prune-fraction',type=float,default=.25); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--sequence-length',type=int,default=128); p.add_argument('--calibration-samples',type=int,default=1024)
    p.add_argument('--dev-samples',type=int,default=16); p.add_argument('--distill-samples',type=int,default=64)
    p.add_argument('--distill-epochs',type=int,default=1)
    p.add_argument('--log-every',type=int,default=16); p.add_argument('--dev-eval-batches',type=int,default=8)
    p.add_argument('--eval-samples',type=int,default=256)
    p.add_argument('--eval-modes',default='teacher,gear,gear2',help='comma-separated subset of teacher,gear,gear2')
    p.add_argument('--task-limit',type=int,default=256,help='questions per task; 0 skips task scoring')
    p.add_argument('--generation-tokens',type=int,default=32)
    p.add_argument('--compact',action='store_true',help='physically compact ordinary dense expert tensors after teacher evaluation')
    p.add_argument('--learning-rate',type=float,default=5e-4)
    args=p.parse_args()
    if min(args.distill_epochs,args.log_every,args.dev_eval_batches)<=0 or args.sequence_length<2:
        p.error('distill-epochs, log-every and dev-eval-batches must be positive; sequence length at least 2')
    run(args)

if __name__=='__main__': main()
