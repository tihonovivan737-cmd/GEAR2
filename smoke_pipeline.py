"""CPU-only end-to-end synthetic smoke test. Never downloads model or datasets."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
from experiment import run, nll, read_records
from gear2_torch import load_compacted

torch.manual_seed(10)
with tempfile.TemporaryDirectory() as root:
    root=Path(root); model_path=root/'model'; data=root/'data'; data.mkdir()
    cfg=Inkling2LoopTextConfig(vocab_size=128,unpadded_vocab_size=128,hidden_size=16,num_hidden_layers=4,
        num_attention_heads=2,num_key_value_heads=1,head_dim=8,swa_num_attention_heads=2,
        swa_num_key_value_heads=1,swa_head_dim=8,d_rel=4,rel_extent=16,sliding_window_size=16,
        moe_intermediate_size=8,n_routed_experts=4,num_experts_per_tok=2,loop_layer_index_start=2,
        loop_layer_index_end=4,loop_num_passes=3,loop_gate_rank=4,n_layers_per_attn_res_block=2,
        eos_token_id=1,pad_token_id=0)
    model=Inkling2LoopForCausalLM(cfg); model.save_pretrained(model_path)
    tok=Tokenizer(models.WordLevel({**{'[UNK]':0,'[EOS]':1},**{f't{i}':i+2 for i in range(126)}},unk_token='[UNK]'))
    tok.pre_tokenizer=pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok,unk_token='[UNK]',eos_token='[EOS]',pad_token='[UNK]').save_pretrained(model_path)
    for j,key in enumerate(('calibration','distill','dev','eval')):
        path=data/f'{key}.jsonl'
        with path.open('w') as f:
            for i in range(16):
                text=' '.join(f't{(i*9+k*7+j)%126}' for k in range(16))
                f.write(json.dumps({'text':text})+'\n')
    args=SimpleNamespace(model=str(model_path),gguf_file=None,data=data,eval=data/'eval.jsonl',output=root/'out',
        device_map='cpu',rank=2,prune_fraction=.25,seed=42,sequence_length=16,calibration_samples=16,
        dev_samples=2,distill_samples=4,eval_samples=2,distill_epochs=1,log_every=1,dev_eval_batches=1,eval_modes='teacher,gear,gear2',learning_rate=.0005,task_limit=0,
        generation_tokens=2,compact=True)
    run(args)
    result=json.loads((root/'out'/'results.json').read_text())
    assert set(result['eval'])=={'teacher','gear','gear2'}
    assert (root/'out'/'gear2.pt').exists() and (root/'out'/'compacted-experts.pt').exists()
    fresh=Inkling2LoopForCausalLM.from_pretrained(model_path,dtype=torch.float16).eval()
    load_compacted(fresh,root/'out'/'compacted-experts.pt')
    tokenizer=PreTrainedTokenizerFast.from_pretrained(model_path)
    rerun=nll(fresh,tokenizer,read_records(data/'eval.jsonl'),16,2)
    assert abs(rerun['nll']-result['eval']['gear2']['nll'])<2e-3
    print('PASS: full pipeline on a tiny random Inkling model')
