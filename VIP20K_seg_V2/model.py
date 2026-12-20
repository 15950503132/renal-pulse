import torch,math
from torch import nn
import torch.nn.functional as F
class Norm(nn.Module):
 def __init__(self,c):
  super().__init__()
  self.l=nn.LayerNorm(c)
 def forward(self,x):return self.l(x.permute(0,2,3,1)).permute(0,3,1,2)
class Block(nn.Module):
 def __init__(self,c,r):
  super().__init__()
  self.norm=Norm(c)
  self.reduce=nn.Sequential(nn.Conv2d(c,c,r,r),Norm(c)) if r>1 else nn.Identity()
  self.att=nn.MultiheadAttention(c,c//32,batch_first=True)
  self.ff=nn.Sequential(Norm(c),nn.Conv2d(c,c*4,1),nn.Conv2d(c*4,c*4,3,padding=1,groups=c*4),nn.GELU(),nn.Conv2d(c*4,c,1))
 def forward(self,x):
  z=self.norm(x)
  k=self.reduce(z).flatten(2).transpose(1,2)
  y=self.att(z.flatten(2).transpose(1,2),k,k,need_weights=False)[0]
  x=x+y.transpose(1,2).reshape_as(x)
  return x+self.ff(x)
class SegFormer(nn.Module):
 def __init__(self):
  super().__init__()
  self.enc=nn.ModuleList()
  self.proj=nn.ModuleList()
  a=3
  for c,r,s in zip([32,64,160,256],[8,4,2,1],[4,2,2,2]):
   self.enc.append(nn.Sequential(nn.Conv2d(a,c,2*s-1,s,s-1),Norm(c),Block(c,r),Block(c,r),Norm(c)))
   self.proj.append(nn.Conv2d(c,64,1))
   a=c
  self.head=nn.Sequential(nn.Conv2d(256,64,1),nn.BatchNorm2d(64),nn.ReLU(),nn.Dropout2d(.1),nn.Conv2d(64,1,1))
 def forward(self,x):
  size=x.shape[-2:]
  out=[]
  for e,p in zip(self.enc,self.proj):
   x=e(x)
   out.append(F.interpolate(p(x),size=(size[0]//4,size[1]//4),mode='bilinear',align_corners=False))
  return F.interpolate(self.head(torch.cat(out,1)),size=size,mode='bilinear',align_corners=False)
