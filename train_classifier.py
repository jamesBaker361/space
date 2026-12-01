'''
the morphology classifier behind GalaxySD's consistency metric (Ma et al. 2025: ResNet-18 from scratch, Adam 1e-3,
cross-entropy, class-balanced training, early stopping on validation loss). Here it reads all four normalized bands
(not an RGB rendering), predicts the Galaxy10 / Galaxy6 class, and sees random dihedral transforms. Validation is a
stratified 10% of the training split; the test split is never touched (evaluate.py reports its accuracy as
consistency_real, the classifier's own ceiling).

usage: sbatch runpygpu_chip.sh train_classifier.py --cond class   -> weights/classifier_class/model.pt
'''
import os
import time
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from experiment_helpers.gpu_details import print_details
from data import GalaxyData,dihedral,stratified_split

parser=argparse.ArgumentParser()
parser.add_argument("--data",type=str,default="data/galaxy10_ls.h5")
parser.add_argument("--cond",type=str,default="class",choices=["class","class10"])
parser.add_argument("--batch_size",type=int,default=128)
parser.add_argument("--lr",type=float,default=1e-3)
parser.add_argument("--max_epochs",type=int,default=200)
parser.add_argument("--patience",type=int,default=10)
parser.add_argument("--save_dir",type=str,default="weights")
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--overwrite",action="store_true")


def build_resnet18(num_classes:int,in_channels:int=4)->nn.Module:
    import torchvision
    net=torchvision.models.resnet18(weights=None,num_classes=num_classes)
    net.conv1=nn.Conv2d(in_channels,64,kernel_size=7,stride=2,padding=3,bias=False)
    return net


def load_classifier(path,device):
    st=torch.load(path,map_location="cpu",weights_only=False)
    net=build_resnet18(st["num_classes"]).to(device)
    net.load_state_dict(st["model"])
    return net.eval()


@torch.no_grad()
def predict(net,y:torch.Tensor,device,batch:int=256)->np.ndarray:
    # y: normalized images (N,4,96,96) -> predicted class ids
    out=[]
    for i in range(0,len(y),batch):
        out.append(net(y[i:i+batch].to(device).float()).argmax(1).cpu())
    return torch.cat(out).numpy()


def main(args):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir=os.path.join(args.save_dir,f"classifier_{args.cond}")
    path=os.path.join(out_dir,"model.pt")
    if os.path.exists(path) and not args.overwrite:
        print(f"{path} exists; nothing to do")
        return
    os.makedirs(out_dir,exist_ok=True)
    torch.manual_seed(args.seed)
    data=GalaxyData(args.data,"train",args.cond)
    labels=data.class_labels(torch.arange(len(data))).numpy()
    is_val=stratified_split(labels,0.1,args.seed+1)==1
    tr,va=np.flatnonzero(~is_val),np.flatnonzero(is_val)
    y_all=data.transform.forward(data.flux)
    counts=np.bincount(labels[tr],minlength=data.num_classes)
    # class-balanced: draw training images with probability 1/count of their class
    w=1.0/counts[labels[tr]]
    w=torch.as_tensor(w/w.sum())
    net=build_resnet18(data.num_classes).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=args.lr)
    steps=len(tr)//args.batch_size
    best,bad,history=float("inf"),0,[]
    g=torch.Generator().manual_seed(args.seed)
    for epoch in range(args.max_epochs):
        net.train()
        tl=[]
        for _ in range(steps):
            idx=tr[torch.multinomial(w,args.batch_size,replacement=True,generator=g).numpy()]
            x=y_all[idx].to(device)
            x=dihedral(x,torch.randint(0,8,(len(idx),),device=device))
            loss=F.cross_entropy(net(x),torch.as_tensor(labels[idx],device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        net.eval()
        with torch.no_grad():
            logits=torch.cat([net(y_all[va[i:i+256]].to(device)).cpu() for i in range(0,len(va),256)])
        yv=torch.as_tensor(labels[va])
        # balanced validation loss: mean over classes of the per-class mean loss
        per=F.cross_entropy(logits,yv,reduction="none")
        vloss=float(np.mean([per[yv==c].mean().item() for c in range(data.num_classes) if (yv==c).any()]))
        acc=float((logits.argmax(1)==yv).float().mean())
        history.append({"epoch":epoch,"train_loss":float(np.mean(tl)),"val_loss":vloss,"val_acc":acc})
        print(f"epoch {epoch} train {np.mean(tl):.4f} val {vloss:.4f} acc {acc:.3f}",flush=True)
        if vloss<best:
            best,bad=vloss,0
            torch.save({"model":net.state_dict(),"num_classes":data.num_classes,"epoch":epoch,"val_acc":acc,"cond":args.cond},path+".tmp")
            os.replace(path+".tmp",path)
        else:
            bad+=1
            if bad>=args.patience:
                break
    json.dump(history,open(os.path.join(out_dir,"history.json"),"w"),indent=1)
    print(f"best val loss {best:.4f}; saved {path}")


if __name__=="__main__":
    print_details()
    start=time.time()
    args=parser.parse_args()
    print(args)
    main(args)
    seconds=time.time()-start
    print(f"successful generating:) time elapsed: {seconds} seconds = {seconds/3600} hours")
    print("all done!")
