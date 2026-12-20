"""Offline audit using independent pre/post landmark pairs. Deliberately no automatic ground truth."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import cv2 as cv
from v9_phase import window
from v9_eval import native
from hd_video import probe,frames
from v6_cache import get_case
from hd_phase import HD

def cardiac(path,start,end):
    with path.open(encoding='utf-8-sig') as f:
        data=np.array([[float(row['video_s']),float(row['bpm'])] for row in csv.DictReader(f)])
    if data.ndim!=2 or len(data)<2 or not np.isfinite(data).all():raise ValueError('bad rate record')
    t,h=data.T
    if (np.diff(t)<=0).any() or t[0]>start or t[-1]<end:raise ValueError('incomplete rate coverage')
    mask=(t>=start)&(t<=end)
    times=np.r_[start,t[mask],end]
    if np.diff(times).max()>1.5:raise ValueError('rate gap')
    r=np.interp(np.linspace(start,end,121),t,h)
    if r.min()<45 or r.max()>150 or np.ptp(r)>10:raise ValueError('unstable/out-of-band reference')
    return float(np.median(r))

def register(train,held,pts,max_error):
    # Local affine interpolation inside the annotated hull. Refuse extrapolation.
    train=np.array(train,dtype=float);held=np.array(held,dtype=float)
    if any(a.ndim!=2 or a.shape[1]!=4 or not np.isfinite(a).all() for a in (train,held)):
        raise ValueError('landmark rows must be pre_x,pre_y,post_x,post_y')
    if len(train)<6 or len(held)<4:raise ValueError('insufficient landmarks')
    allpairs=np.vstack([train,held])
    for side in (allpairs[:,:2],allpairs[:,2:]):
        if len(np.unique(side,axis=0))!=len(side):raise ValueError('duplicate or shared landmarks')
    src=train[:,:2];dst=train[:,2:]
    w,h=np.ceil(src.max(0)).astype(int)+4
    mesh=cv.Subdiv2D((0,0,int(w),int(h)))
    for p in src:mesh.insert(tuple(p))
    triangles=[]
    for a in mesh.getTriangleList().reshape(-1,3,2):
        idx=np.linalg.norm(a[:,None]-src,axis=2).argmin(1)
        if np.max(np.abs(a-src[idx]))>.05:continue
        b=dst[idx]
        def area(x):
            u,v=x[1:]-x[0]
            return u[0]*v[1]-u[1]*v[0]
        if abs(area(a))<1 or not .35<area(b)/area(a)<3:raise ValueError('folded or degenerate patch')
        transform=cv.getAffineTransform(a,b.astype('f'))
        triangles.append((a,transform))
    def project(q):
        for a,m in triangles:
            if cv.pointPolygonTest(a,tuple(map(float,q)),False)>=0:
                return (m*np.r_[q,1]).sum(1)
        raise ValueError('outside landmark hull')
    error=np.linalg.norm(np.stack([project(p) for p in held[:,:2]])-held[:,2:],axis=1)
    diag=dict(check_n=len(error),median_check=float(np.median(error)),max_check=float(error.max()))
    if not 0<max_error or error.max()>max_error:raise ValueError('held-out error exceeds tolerance')
    return np.array([project(p) for p in pts]),diag

def distance(mask,points):
    if mask.ndim!=2 or not (mask>0).any() or (mask>0).all():raise ValueError('invalid artery mask')
    u=np.rint(points).astype(int)
    if ((u<0)|(u>=mask.shape[::-1])).any():raise ValueError('projection outside reference')
    field=cv.distanceTransform((mask==0).astype('uint8'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    return field[u[:,1],u[:,0]].tolist()

def evaluate(doc,folder):
    if not all(doc.get(k) is True for k in ['same_view_verified','continuous_original','hidden_pre_verified','artery_post_verified','sync_verified']):
        return dict(status='unverified')
    video=folder/doc['video']
    size,rate,start,_=probe(video,float(doc['start_s']),6.2)
    fps=float(rate);n=2*round(3*fps)
    end=start+n/fps;post=float(doc['post_s'])
    if post<end or post-end>120:raise ValueError('post frame must follow the analysis window within 120s')
    _,rate2,start2,_=probe(video,start,post-start+0.1)
    if rate2!=rate or abs(start2-start)>.5/fps:raise ValueError('inconsistent timing')
    heart=cardiac(folder/doc['heart_csv'],start,end)
    # No post frames, annotations or spatial priors enter motion processing.
    data=get_case(HD(size),frames(video,size,start,n),fps)
    r=window(data,heart)
    report=dict(status=r['status'],start=start,center_s=start+n//2/fps,post_s=post,reference=heart)
    if abs(report['center_s']-float(doc['pre_center_s']))>.5/fps:raise ValueError('pre center mismatch')
    # Validate both annotation frame identities, including post-exposure mask time.
    import hashlib
    for tag,t in [('pre',report['center_s']),('post',post)]:
        f=list(frames(video,size,t,1))[0]
        if hashlib.sha256(f.tobytes()).hexdigest()!=doc[tag+'_sha256']:raise ValueError(tag+' frame mismatch')
    im=cv.imdecode(np.fromfile(str(folder/doc['artery_mask']),np.uint8),cv.IMREAD_GRAYSCALE)
    if im is None or im.shape!=size[::-1]:raise ValueError('mask resolution mismatch')
    train,held=doc['fit_pairs'],doc['check_pairs']
    xy=np.asarray(train+held).reshape(-1,2)
    if ((xy<0)|(xy>=size)).any():raise ValueError('landmark out of bounds')
    _,report['registration']=register(train,held,[],float(doc['max_error_px']))
    if not (im>0).any() or (im>0).all():raise ValueError('invalid mask')
    for method in ['blind','guided']:
        if not r[method]:
            report[method]=dict(status='no_point' if r['status'] in ('quiet','candidate') else 'rejected')
            continue
        s=r[method][0]
        q=[[s['x'],s['y']]]+(s['line']['points'] if s['line'] else [])
        points=(np.array(q)+.5)*np.array(size)/(np.array(data['raw'].shape[1:3][::-1])*8)-.5
        try:
            mapped,_=register(train,held,points,float(doc['max_error_px']))
            d=distance(im,mapped)
            report[method]=dict(status='measured',distance_px=d[0],line_distances=d[1:],bpm=s['bpm'],
                                abs_rate_error=abs(s['bpm']-heart))
        except ValueError as e:report[method]=dict(status='unevaluable',reason=str(e))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    a=p.parse_args()
    try:result=evaluate(json.loads(a.manifest.read_text(encoding='utf-8-sig')),a.manifest.parent)
    except (ValueError,KeyError,TypeError,OSError,cv.error) as e:result=dict(status='unevaluable',reason=str(e))
    print(json.dumps(result,ensure_ascii=False,indent=2))
