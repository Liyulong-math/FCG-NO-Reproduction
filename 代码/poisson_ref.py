"""复核作者程序的变量尺度。保留五点模板 A0，等价计算 A0 X=f/c，X=N²u，c=(1+1/N)²。"""
from pathlib import Path
import json
import time
import argparse
import numpy as np
import torch
from core import SNO, DATA, DEVICE, mat, matrix, dot, systems, inverse, objective
from evaluate import solve

OUT = DATA / 'Poisson' / '作者尺度'
torch.set_num_threads(2)


def sample(n, count, seed):
    b, x = systems(n, count, seed)
    return b*(n*n), x


class SpectralBlock(torch.nn.Sequential):
    def forward(self, x):
        # 对应作者 DilatedConvBlock.__call__，不同于编码器使用的 linear_call。
        for layer in (self[0], self[1]):
            x = torch.nn.functional.gelu(layer(x), approximate="tanh")
        return self[2](x)


class PaperSNO(SNO):
    def __init__(self, n, width, nonlinear=False):
        super().__init__(n, width)
        # 父类在输入乘、输出除 self.n；作者直接映射单位残差。
        self.n = 1
        if nonlinear:
            self.spec = torch.nn.ModuleList(SpectralBlock(*layers) for layers in self.spec)
        for m in self.modules():
            if isinstance(m, torch.nn.Conv2d):
                bound = (m.in_channels * m.kernel_size[0] * m.kernel_size[1])**(-.5)
                torch.nn.init.uniform_(m.bias, -bound, bound)


@torch.no_grad()
def build(n, count):
    b, x = sample(n, count, 2)
    r = b - mat(x)
    p = r
    c = ((n+1)/n)**2
    bank = torch.empty((100, count, n, n), dtype=torch.float32)
    for k in range(100):
        rr = dot(r, r)
        bank[k].copy_(r/rr.sqrt())
        s = mat(p)
        r = r - rr/dot(p, s)*s
        p = r + dot(r, r)/rr*p
    x = bank.flatten(0, 1)
    y = torch.empty_like(x)
    for start in range(0, len(x), 128):
        sl = slice(start, start+128)
        y[sl] = torch.from_numpy(inverse(x[sl].double().numpy())/c)
    ids = np.arange(0, len(x), count) + np.arange(100)%count
    ref = matrix(n) @ y[ids].double().numpy().reshape(len(ids), -1).T
    residual = np.linalg.norm(c*ref.T-x[ids].numpy().reshape(len(ids), -1), axis=1)
    assert residual.max() < 1e-3
    return x, y, float(residual.max())


@torch.no_grad()
def test(n, net, seed=12, q=1, old_scale=False):
    b, x = sample(n, 20, seed)
    if old_scale:
        b /= n*n
    ans, its, last, calls, cv = solve(b, x, 'cg', net, q, record=True)
    def flat(v):
        return v.cpu().numpy().reshape(len(v),-1).T
    def norm(v):
        return np.linalg.norm(v,axis=0)
    a = matrix(n)
    err = flat(b)-a@flat(ans)
    rel = norm(err)/norm(flat(b)-a@flat(x))
    ref = inverse(b.cpu().numpy()).reshape(len(b),-1).T
    true_err = norm(flat(ans)-ref)/norm(ref)
    traces = torch.stack(cv).cpu().numpy()
    assert np.max(abs(rel-traces[-1])) < 1e-11
    return dict(seed=seed, interval=q, first=its.tolist(), last=last, calls=calls,
                converged=int((rel<=1e-6).sum()), mean=its.double().mean().item(),
                median=float(np.median(its.cpu().numpy())), maximum=float(rel.max()),
                rel_b=(norm(err)/norm(flat(b))).tolist(), sol_error=true_err.tolist(),
                trace=traces.tolist())


def check_supply():
    import sys
    if sys.platform=='win32':
        import ctypes
        status=(ctypes.c_ubyte*12)()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) or status[0]!=1:
            raise SystemExit('交流供电中断，退出训练，保留上一完整轮次的断点')


def fit(n, loss, name, lr=.0005, strict=False, count=None, resume=False):
    check_supply()
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/name
    checkpoint=path.with_suffix('.resume.pt')
    if path.with_suffix('.pt').exists() or path.with_suffix('.json').exists():
        raise FileExistsError(path)
    if checkpoint.exists() and not resume:
        raise FileExistsError('已有中间权重，核对后用 --resume 接续')
    batch, width = (32,32) if n <= 64 else (8,80)
    torch.manual_seed(40)
    torch.backends.cudnn.allow_tf32 = not strict
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    count = n if count is None else count
    r,e,err = build(n,count)
    r,e = r.cuda(),e.cuda()
    model = PaperSNO(n,width,nonlinear=True).cuda()
    g = torch.Generator(device=DEVICE).manual_seed(2026)
    per = len(r)//batch
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01,fused=True)
    ids = torch.arange(batch,device=DEVICE)
    def step():
        opt.zero_grad(set_to_none=True)
        y = e[ids]
        err_field = model(r[ids])-y
        if loss == 'relative_l2':
            # Rudikov 等式 (12)：先算各样本的相对二范数，再按批次平均。
            value = (dot(err_field,err_field)/dot(y,y)).clamp_min(1e-22).sqrt().mean()
        else:
            value = objective(err_field,y,loss)
        value.backward()
        return value
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        value = step()
    torch.cuda.synchronize()
    prep = time.perf_counter()-start
    report = dict(n=n, width=width, train=count, batch=batch, epochs=150, loss=loss, pairs=len(r),
                  spectral_gelu=True, train_seed=2, init_seed=40, batch_seed=2026,
                  lr=lr, tf32_conv=not strict,
                  updates=150*per, device=torch.cuda.get_device_name(), label_max=err,
                  torch=torch.__version__, setup_s=prep, history=[], validation=[])
    print(name, '标签残差',err,'准备秒',prep, flush=True)
    train_time = 0.
    start_epoch=1
    if resume:
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        for key in ['n','width','train','epochs','batch','lr','loss','tf32_conv','init_seed','batch_seed','train_seed']:
            assert state['report'][key]==report[key], key
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        g.set_state(state['generator'])
        train_time=state['train_time']
        report=state['report']
        start_epoch=len(report['history'])+1
        steps=(start_epoch-1)*per
        assert len(opt.state)==len(list(model.parameters()))
        assert {int(s['step']) for s in opt.state.values()}=={steps}
        print('恢复',start_epoch-1,'轮，累计更新',steps,'学习率',opt.param_groups[0]['lr'],flush=True)
        del state
    for epoch in range(start_epoch,151):
        if epoch in [51,101]:
            opt.param_groups[0]['lr'] *= .5
        start = time.perf_counter()
        total = torch.zeros((),device=DEVICE)
        draws = torch.randint(len(r),(per,batch),generator=g,device=DEVICE)
        for j in range(per):
            if j%100==0:
                check_supply()
            ids.copy_(draws[j])
            graph.replay()
            opt.step()
            total.add_(value.detach())
        avg = total.item()/per
        assert np.isfinite(avg)
        train_time += time.perf_counter()-start
        report['history'].append(avg)
        if n==128 or epoch in (1,5,10) or epoch%10==0:
            print(epoch, '损失 %.6g 累计训练 %.2f 秒 峰值 %.1f MiB'%(
                avg,train_time,torch.cuda.max_memory_allocated()/2**20),flush=True)
        if epoch in (50,100,150):
            v = test(n,model,271828)
            report['validation'].append([epoch,v['converged'],v['mean'],v['last']])
            print('验证',report['validation'][-1],flush=True)
        if n==128 or (n>=64 and (epoch==1 or epoch%10==0)):
            tmp=checkpoint.with_suffix('.writing')
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=g.get_state(),
                            train_time=train_time,report=dict(report,torch=str(torch.__version__))),tmp)
            tmp.replace(checkpoint)
    report.update(train_s=train_time,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},path.with_suffix('.pt'))
    result = test(n,model)
    report['test']=result
    path.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=1),encoding='utf8')
    print('训练后自检（种子 12）', {k:result[k] for k in ['converged','mean','median','last','maximum','first']},flush=True)


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--n',type=int,required=True)
    arg.add_argument('--loss',choices=['notay','l2','relative_l2'],required=True)
    arg.add_argument('--name',required=True)
    arg.add_argument('--lr',type=float,default=.0005)
    arg.add_argument('--strict',action='store_true')
    arg.add_argument('--count',type=int)
    arg.add_argument('--resume',action='store_true')
    args = arg.parse_args()
    fit(args.n,args.loss,args.name,args.lr,args.strict,args.count,args.resume)
