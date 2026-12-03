"""Identical task scoring and generation measurements for a loaded model."""
import os
import threading
import time
import psutil
import torch
from datasets import load_dataset

TASKS=[('ARC-Challenge','allenai/ai2_arc','ARC-Challenge','test'),
       ('CommonsenseQA','tau/commonsense_qa',None,'validation'),
       ('MMLU-math','cais/mmlu','high_school_mathematics','test'),
       ('MMLU-CS','cais/mmlu','high_school_computer_science','test')]


class Monitor:
    def __init__(self):
        self.stop_event=threading.Event(); self.cpu_peak=0; self.gpu_peak={}; self.error=None
    def __enter__(self):
        self.thread=threading.Thread(target=self.sample,daemon=True); self.thread.start(); return self
    def sample(self):
        import pynvml as nv
        try:
            nv.nvmlInit(); handles=[nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
            process=psutil.Process(os.getpid())
            while not self.stop_event.is_set():
                try: self.cpu_peak=max(self.cpu_peak,process.memory_info().rss)
                except psutil.Error: pass
                for i,h in enumerate(handles):
                    procs=nv.nvmlDeviceGetComputeRunningProcesses(h)
                    for p in procs:
                        if p.pid==os.getpid() and p.usedGpuMemory is not None and 0<=p.usedGpuMemory<2**63:
                            self.gpu_peak[i]=max(self.gpu_peak.get(i,0),p.usedGpuMemory)
                self.stop_event.wait(.1)
        except Exception as e: self.error=str(e)
        finally:
            try: nv.nvmlShutdown()
            except Exception: pass
    def __exit__(self,*_):
        self.stop_event.set(); self.thread.join()
    def report(self): return {'cpu_peak_rss_bytes':self.cpu_peak,'gpu_process_peak_bytes':self.gpu_peak,'sampling_interval_s':.1,'monitor_error':self.error}


def prepare_tasks(limit,seed=42):
    result=[]
    for name,repo,config,split in TASKS:
        data=load_dataset(repo,config,split=split).shuffle(seed=seed)
        for row in data.select(range(min(limit,len(data)))):
            choices=row['choices']
            if isinstance(choices,dict):
                answer=choices['label'].index(row['answerKey']); choices=choices['text']
            else: answer=int(row['answer'])
            options='\n'.join(f'{chr(65+i)}. {v}' for i,v in enumerate(choices))
            result.append({'task':name,'prompt':f"Choose the correct answer.\n\n{row['question']}\n{options}\nAnswer:", 'choices':len(choices),'answer':answer})
    return result


@torch.no_grad()
def task_accuracy(model,tokenizer,rows,max_context=2048):
    labels=[]
    for i in range(8):
        ids=tokenizer.encode(' '+chr(65+i),add_special_tokens=False)
        if len(ids)!=1: raise RuntimeError(f'answer label {chr(65+i)} is not one token; no comparable score')
        labels.append(ids[0])
    counts={}
    device=model.get_input_embeddings().weight.device
    for row in rows:
        ids=tokenizer(row['prompt'],return_tensors='pt',add_special_tokens=True)['input_ids'].to(device)
        if ids.shape[1]>max_context: raise ValueError('task prompt exceeds context; do not silently truncate')
        scores=model(input_ids=ids,use_cache=False).logits[0,-1,labels[:row['choices']]]
        c=counts.setdefault(row['task'],{'correct':0,'total':0})
        c['correct']+=int(scores.argmax().item()==row['answer']); c['total']+=1
    for c in counts.values(): c['accuracy']=c['correct']/c['total']
    return counts


@torch.no_grad()
def generation_speed(model,tokenizer,prompt,tokens):
    device=model.get_input_embeddings().weight.device
    ids=tokenizer(prompt,return_tensors='pt')['input_ids'].to(device)
    # Identical greedy decode with caching disabled: portable but not a production benchmark.
    start=time.perf_counter()
    for _ in range(tokens):
        next_id=model(input_ids=ids,use_cache=False).logits[:,-1,:].argmax(-1,keepdim=True)
        ids=torch.cat((ids,next_id.to(ids.device)),dim=-1)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    return {'output_tokens':tokens,'seconds':elapsed,'tokens_per_second':tokens/elapsed,'use_cache':False,'decoding':'greedy'}
