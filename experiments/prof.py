from engine import *; import time
X,Y=load_data('fashion'); X=X.to(DEV); data=X[(Y==3).to(DEV)]; net=load_net('backbone_FashionMNIST_ResNet_zeros_conditional.pt')
z=torch.randn(10,1,32,32,device=DEV); lab=torch.full((10,),3,device=DEV)
def T(n,f):
    torch.cuda.synchronize(); t=time.time(); f(); torch.cuda.synchronize(); print(f'{n:14s}{time.time()-t:.3f}s',flush=True)
T('warm',lambda:posterior_mean(z,data,.5,3,'IS'))
T('net20',lambda:sample_net(net,z,20,lab)); T('net150',lambda:sample_net(net,z,150,lab))
for k in (3,9,17):
    for m in ('IS','LS','ELS','bbELS'): T(f'{m} k={k}',lambda:posterior_mean(z,data,.5,k,m))
