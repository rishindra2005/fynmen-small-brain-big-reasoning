"""Stage 2 trainer for one 8 GB GPU (train_tpu.py plus gradient checkpointing and accumulation).
Single-device Qwen3.5-2B LoRA continuation. No torchrun, FLA, CUDA, or PEFT runtime required.
TPU: use the image's matching torch and torch_xla. CPU and GPU modes exercise identical maths.
"""
import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")

def digest(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def conv(x, weight, bias=None, activation=None, **kwargs):
    """Equivalent to a depthwise causal convolution, avoiding thousands of TPU groups."""
    n = x.shape[-1]
    k = weight.shape[-1]
    p = F.pad(x, (k-1, 0))
    y = sum(p[..., j:j+n] * weight[None, :, j:j+1] for j in range(k))
    if bias is not None:
        y = y + bias[None, :, None]
    assert activation in (None, 'silu', 'swish')
    return F.silu(y) if activation else y

def delta(query, key, value, g, beta, initial_state=None, output_final_state=False,
          use_qk_l2norm_in_kernel=False, **kwargs):
    """Chunked gated DeltaNet with a block triangular inverse in place of solve_triangular."""
    assert initial_state is None and not output_final_state
    b,t,h,d = query.shape
    n = 128
    assert t % n == 0 and value.shape == query.shape
    q,k,v = [x.transpose(1,2).float().reshape(b,h,t//n,n,d) for x in (query,key,value)]
    if use_qk_l2norm_in_kernel:
        q,k = [x * torch.rsqrt(x.square().sum(-1,keepdim=True)+1e-6) for x in (q,k)]
    q = q * (d ** -0.5)
    beta = beta.transpose(1,2).float().reshape(b,h,t//n,n,1)
    s = g.transpose(1,2).float().reshape(b,h,t//n,n).cumsum(-1)
    i = torch.arange(n,device=q.device)
    decay = (s.unsqueeze(-1)-s.unsqueeze(-2)).masked_fill(i[:,None]<i[None,:], -torch.inf).exp()
    kt = k.transpose(-1,-2)
    L = -((beta*k) @ kt)*decay * (i[:,None]>i[None,:])
    # Invert I-L by repeatedly joining diagonal blocks. The combined lower-left
    # block is D_inv @ L21 @ A_inv. Avoid raising L to high powers, which can
    # overflow when many consecutive padding tokens share the same key.
    def diag_blocks(size):
        return torch.stack([L[...,p:p+size,p:p+size] for p in range(0,n,size)],dim=-3)
    tiny = diag_blocks(8)
    inverse = torch.eye(8,dtype=q.dtype,device=q.device) + tiny
    for _ in range(2):
        tiny = tiny @ tiny
        inverse = inverse + tiny @ inverse
    for size in (8,16,32,64):
        left,right = inverse[...,::2,:,:], inverse[...,1::2,:,:]
        off = diag_blocks(size*2)[...,size:,:size]
        upper = torch.cat((left,torch.zeros_like(left)),dim=-1)
        lower = torch.cat((right @ (off @ left),right),dim=-1)
        inverse = torch.cat((upper,lower),dim=-2)
    block = inverse.squeeze(-3) @ torch.cat((v*beta, k*beta*s.exp().unsqueeze(-1)),dim=-1)
    u,r = block.chunk(2,dim=-1)
    att = (q @ kt)*decay
    read = q*s.exp().unsqueeze(-1)
    write = k*(s[...,-1:] - s).exp().unsqueeze(-1)
    state = torch.zeros((b,h,d,d),device=q.device,dtype=torch.float32)
    out = []
    for j in range(t//n):
        z = u[:,:,j] - r[:,:,j] @ state
        out.append(read[:,:,j] @ state + att[:,:,j] @ z)
        state = state * s[:,:,j,-1].exp()[...,None,None] + write[:,:,j].transpose(-1,-2) @ z
    return torch.cat(out,dim=2).transpose(1,2).to(query.dtype), None

class LoRA(torch.nn.Module):
    def __init__(self,base,a,b):
        super().__init__()
        self.base = base
        self.a = torch.nn.Parameter(a.float().clone())
        self.b = torch.nn.Parameter(b.float().clone())
    def forward(self,x):
        return self.base(x) + F.linear(F.linear(x,self.a.to(x.dtype)),self.b.to(x.dtype))

def attach(model,adapter,last):
    cfg = json.loads((adapter/'adapter_config.json').read_text())
    assert cfg['lora_alpha'] == cfg['r'] == 32 and not cfg['use_rslora'] and not cfg['use_dora']
    original = load_file(str(adapter/'adapter_model.safetensors'))
    trained = {}
    used = set()
    for a in original:
        if not a.endswith('.lora_A.weight'): continue
        b = a.replace('.lora_A.weight','.lora_B.weight')
        path = a.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
        base = model.get_submodule(path)
        assert base.weight.shape == (original[b].shape[0], original[a].shape[1])
        if int(path.split('.')[2]) < len(model.model.layers)-last:
            with torch.no_grad():
                base.weight.copy_(base.weight.float() + original[b].float() @ original[a].float())
        else:
            parent,attr = path.rsplit('.',1)
            mod = LoRA(base,original[a],original[b])
            setattr(model.get_submodule(parent),attr,mod)
            trained[a],trained[b] = (mod,'a'),(mod,'b')
        used.update((a,b))
    assert used == set(original) and trained
    return original,trained

def main():
    start = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument('--device',choices=['xla','cuda','cpu'],default='xla')
    ap.add_argument('--model',default='Qwen/Qwen3.5-2B')
    for name in ('train','val','out','init-adapter'):
        ap.add_argument('--'+name,type=Path,required=True)
    for name,default in [('steps',128),('seed',77),('batch',2),('length',512),('targets',128),
                         ('last-layers',4),('val-every',32),('save-every',32),('val-batches',4)]:
        ap.add_argument('--'+name,type=int,default=default)
    ap.add_argument('--lr',type=float,default=3e-5); ap.add_argument('--accum',type=int,default=1,help='micro-batches per update')
    ap.add_argument('--time-limit',type=float,default=1.4,help='wall hours including loading')
    a = ap.parse_args()
    assert a.length%128 == 0 and 0<a.targets<a.length and 0<a.last_layers<=24
    assert min(a.batch,a.steps,a.val_every,a.val_batches,a.save_every)>0
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(min(6,os.cpu_count() or 1))
    logs=a.out/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    def emit(name,**record):
        line=json.dumps(dict(elapsed=round(time.monotonic()-start,2),**record),default=str)
        with open(logs/name,'a' if name.endswith('.jsonl') else 'w') as f: print(line,file=f)
        print(line,flush=True)
    if a.device=='xla':
        os.environ.setdefault('PJRT_DEVICE','TPU')
        import torch_xla
        import torch_xla.core.xla_model as xm
        dev=torch_xla.device() if hasattr(torch_xla,'device') else xm.xla_device()
        sync=xm.mark_step
        print('XLA',torch_xla.__version__,dev,flush=True)
    else:
        dev=torch.device(a.device)
        sync=lambda:None
    import transformers
    from transformers import AutoTokenizer,Qwen3_5ForCausalLM
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    qwen.torch_chunk_gated_delta_rule=delta
    qwen.causal_conv1d_fn=conv
    tok=AutoTokenizer.from_pretrained(a.model)
    lm=Qwen3_5ForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,attn_implementation='eager')
    lm.eval().requires_grad_(False)
    original,trained=attach(lm,a.init_adapter,a.last_layers)
    lm.to(dev)
    params=[getattr(m,n) for m,n in trained.values()]
    # recompute each trained layer in the backward pass: far less memory, identical gradients
    from torch.utils.checkpoint import checkpoint
    def remat(layer):
        f=layer.forward
        layer.forward=lambda *x,**k: checkpoint(f,*x,use_reentrant=False,**k) if torch.is_grad_enabled() else f(*x,**k)
    for layer in lm.model.layers[len(lm.model.layers)-a.last_layers:]: remat(layer)
    assert all(p.requires_grad and p.dtype==torch.float32 for p in params)
    seq=torch.arange(a.length)
    # Right padding only. Causality prevents padded suffixes influencing any trained position.
    mask=torch.zeros(a.length,a.length,dtype=torch.bfloat16).masked_fill(seq[None,:]>seq[:,None],-torch.inf)
    masks={'full_attention':mask[None,None].to(dev),'linear_attention':None}
    def batches(path,count):
        rows=list(map(json.loads,open(path)))
        random.Random(a.seed).shuffle(rows)
        data=[]
        for row in rows:
            prompt=tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=row['question'])],
                add_generation_prompt=True,enable_thinking=False,tokenize=False)
            ids=tok.encode(prompt,add_special_tokens=False)
            ans=tok.encode(row['solution'].strip()+'<|im_end|>',add_special_tokens=False)
            n=len(ids)+len(ans)
            if n>a.length: continue
            # Uniform subsampling of solution targets bounds the full-vocabulary head memory.
            picks=list(range(len(ans)))
            if len(picks)>a.targets: picks=sorted(random.Random(row['id']).sample(picks,a.targets))
            pad=a.targets-len(picks)
            data.append((ids+ans+[tok.pad_token_id]*(a.length-n),
                         [len(ids)-1+i for i in picks]+[0]*pad,[ans[i] for i in picks]+[-100]*pad,row['id']))
            if len(data)==a.batch*count: break
        assert len(data)==a.batch*count, 'Insufficient rows under length limit'
        return [data[i:i+a.batch] for i in range(0,len(data),a.batch)]
    train=batches(a.train,a.steps*a.accum)
    train=[train[i:i+a.accum] for i in range(0,len(train),a.accum)]
    val=batches(a.val,a.val_batches)
    emit('train_config.json',args=vars(a),torch=torch.__version__,transformers=transformers.__version__,
         trainable=sum(p.numel() for p in params),command=sys.argv,
         hashes={str(p):digest(p) for p in (a.train,a.val,a.init_adapter/'adapter_model.safetensors')},
         validation_ids=[r[3] for batch in val for r in batch])
    def forward(batch):
        ids,pos,y=(torch.tensor(z,dtype=torch.long).to(dev) for z in list(zip(*batch))[:3])
        h=lm.model(input_ids=ids,attention_mask=masks,use_cache=False).last_hidden_state
        selected=h.gather(1,pos.unsqueeze(-1).expand(-1,-1,h.shape[-1]))
        return F.cross_entropy(lm.lm_head(selected).flatten(0,1).float(),y.flatten())
    @torch.no_grad()
    def validate(step):
        losses=[]
        for batch in val:
            x=forward(batch)
            sync()
            losses.append(float(x.cpu()))
        emit('val.jsonl',step=step,loss=sum(losses)/len(losses))
    def save(folder):
        folder.mkdir(exist_ok=True)
        state=original.copy()
        for k,(m,n) in trained.items():
            state[k]=getattr(m,n).detach().cpu().contiguous()
            assert torch.isfinite(state[k]).all()
        save_file(state,str(folder/'adapter_model.safetensors'),metadata={'format':'pt'})
        shutil.copyfile(a.init_adapter/'adapter_config.json',folder/'adapter_config.json')
    # Adam moments are persistent. Transfer LR and bias corrections as tensors to avoid XLA
    # recompiling the entire training graph on each new Python scalar.
    moments=[(torch.zeros_like(p),torch.zeros_like(p)) for p in params]
    sync()
    validate(0)
    for step,batch in enumerate(train,1):
        lr=a.lr*min(1,step/5)*(.55+.45*math.cos(math.pi*(step-1)/a.steps))
        coeff=torch.tensor([lr/(1-.9**step),1/math.sqrt(1-.999**step)],dtype=torch.float32).to(dev)
        lm.zero_grad(set_to_none=True)
        loss=0.
        for micro in batch:
            part=forward(micro)/a.accum
            part.backward()
            loss=loss+part.detach()
        with torch.no_grad():
            gn=torch.sqrt(sum(p.grad.square().sum() for p in params))
            clip=torch.clamp(1/(gn+1e-6),max=1.)
            for p,(m,v) in zip(params,moments):
                g=p.grad*clip
                m.mul_(.9).add_(g,alpha=.1)
                v.mul_(.999).add_(g.square(),alpha=.001)
                p.sub_(coeff[0]*m/(v.sqrt()*coeff[1]+1e-8))
        sync()
        loss_value,norm=float(loss.detach().cpu()),float(gn.cpu())
        if not math.isfinite(loss_value+norm): raise FloatingPointError((step,loss_value,norm))
        emit('steps.jsonl',step=step,loss=loss_value,grad_norm=norm,lr=lr,ids=[r[3] for micro in batch for r in micro])
        if time.monotonic()-start>a.time_limit*3600 or step==a.steps: break
        if step%a.val_every==0: validate(step)
        if step%a.save_every==0: save(a.out/f'ckpt-{step}')
    save(a.out/'adapter')
    validate(step)
    emit('run_summary.json',steps=step,device=str(dev),weight_sha256=digest(a.out/'adapter/adapter_model.safetensors'))

if __name__=='__main__': main()
