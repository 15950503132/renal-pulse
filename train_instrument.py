"""Build ATLAS subsample without pulse-evaluation videos. Select epoch on validation only."""
import csv,json
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from instrument import BASE,SIZE,InstrumentNet,torch,cv,np,F
from vip_frames import ATLAS,HERE


def select():
    exclude={p.parent.name[:11] for p in (HERE/'fusion_results').glob('*/metrics.json')}
    samples={'train':[], 'val':[], 'test':[]}
    for row in csv.DictReader((ATLAS/'audit.csv').open(encoding='utf-8-sig')):
        split,proc,vid=row['split'],row['procedure'],row['video']
        if vid in exclude:
            continue
        folder=ATLAS/'annotations'/split/proc/vid
        images=sorted(folder.glob('*/images/*.jpg'))
        if not images:continue
        n=min(len(images),128 if split=='train' else 48)
        for j in np.linspace(0,len(images)-1,n,dtype=int):
            samples[split].append(images[j].relative_to(ATLAS).as_posix())
    return samples


def read(name):
    im=ATLAS/name
    mask=im.parent.parent/'masks'/(im.stem+'.png')
    if not mask.exists():return None
    with Image.open(mask) as f:
        m=np.asarray(f.resize(SIZE,Image.Resampling.NEAREST))
    if m.ndim!=2 or (m==42).any():return None
    frame=cv.imdecode(np.fromfile(str(im),np.uint8),cv.IMREAD_COLOR)
    if frame is None:return None
    x=cv.resize(frame,SIZE,interpolation=cv.INTER_AREA)
    return np.dstack([x,(m==1).astype(np.uint8)])


def dataset():
    samples=select()
    output={}
    for key,names in samples.items():
        with ThreadPoolExecutor(6) as pool:
            items=[(n,s) for n,s in zip(names,pool.map(read,names)) if s is not None]
        samples[key]=[a for a,_ in items]
        output[key]=torch.from_numpy(np.stack([s for _,s in items])).cuda()
        print(key,len(items),len(set(n.split('/')[3] for n in samples[key])),flush=True)
    (BASE/'split.json').write_text(json.dumps(samples,indent=1))
    return output


def batches(data,training):
    ids=torch.randperm(len(data),device='cuda') if training else torch.arange(len(data),device='cuda')
    for group in ids.split(16):
        z=data[group].permute(0,3,1,2)
        x=z[:,:3].float()/127.5-1
        y=z[:,3:].float()
        if training:
            if np.random.random()<.5:x,y=x.flip(3),y.flip(3)
            if np.random.random()<.4:x,y=x.flip(2),y.flip(2)
            a=torch.rand((len(x),1,1,1),device='cuda')
            b=torch.rand((len(x),3,1,1),device='cuda')
            x=(x*(.75+.5*a)+.25*(b-.5)).clamp(-1,1)
        yield x.contiguous(memory_format=torch.channels_last),y


@torch.no_grad()
def metrics(net,data):
    net.eval()
    stats=[]
    for x,y in batches(data,False):
        with torch.cuda.amp.autocast():
            q=net(x)>0
        stats.append(torch.stack([(q*y).sum(),q.sum(),y.sum()]))
    a,b,c=torch.stack(stats).sum(0).cpu().tolist()
    return dict(dice=2*a/max(1,b+c),precision=a/max(1,b),recall=a/max(1,c))


def main():
    BASE.mkdir(exist_ok=False)
    torch.manual_seed(426)
    np.random.seed(426)
    cv.setNumThreads(1)
    data=dataset()
    net=InstrumentNet().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=.00012)
    scaler=torch.cuda.amp.GradScaler()
    history=[]
    best=-1
    for epoch in range(12):
        net.train()
        for x,y in batches(data['train'],True):
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                z=net(x)
            z=z.float()
            p=z.sigmoid()
            loss=F.binary_cross_entropy_with_logits(z,y)+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        scheduler.step()
        val=metrics(net,data['val'])
        print(epoch+1,val,flush=True)
        history.append(val)
        if val['dice']>best:
            best=val['dice']
            torch.save(net.state_dict(),BASE/'best.pt')
        (BASE/'training.json').write_text(json.dumps(history,indent=2))
    net.load_state_dict(torch.load(BASE/'best.pt',weights_only=True))
    test=metrics(net,data['test'])
    (BASE/'test.json').write_text(json.dumps(test,indent=2))
    print('test',test,flush=True)

if __name__=='__main__':
    main()
