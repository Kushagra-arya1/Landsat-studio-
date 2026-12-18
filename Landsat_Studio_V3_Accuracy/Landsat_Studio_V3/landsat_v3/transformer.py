"""SegFormer-B0 fine-tuning, using six Landsat reflectance bands."""
from pathlib import Path
import json, argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation, SegformerConfig
from sklearn.metrics import classification_report

class Tiles(Dataset):
    def __init__(self,root,split): self.files=sorted(Path(root).glob(split+'_*.npz'))
    def __len__(self): return len(self.files)
    def __getitem__(self,i):
        with np.load(self.files[i]) as d:
            x=torch.from_numpy(d['x']); y=torch.from_numpy(d['y'].astype('int64'))-1
        y[y<0]=255
        return x,y

def build(pretrained=True):
    if pretrained:
        m=SegformerForSemanticSegmentation.from_pretrained('nvidia/mit-b0',num_labels=5,ignore_mismatched_sizes=True)
        emb=m.segformer.encoder.patch_embeddings[0]; old=emb.proj
        new=nn.Conv2d(6,old.out_channels,old.kernel_size,old.stride,old.padding,bias=old.bias is not None)
        with torch.no_grad():
            # Landsat B2,B3,B4 -> blue,green,red; extra spectral channels use average RGB weights.
            new.weight[:,:3]=old.weight[:,[2,1,0]]*.5
            new.weight[:,3:]=old.weight.mean(1,keepdim=True).expand(-1,3,-1,-1)*.5
            if old.bias is not None: new.bias.copy_(old.bias)
        emb.proj=new; m.config.num_channels=6
    else: m=SegformerForSemanticSegmentation(SegformerConfig(num_channels=6,num_labels=5))
    m.config.semantic_loss_ignore_index=255
    return m

def logits(model,x):
    return nn.functional.interpolate(model(pixel_values=x).logits,size=x.shape[-2:],mode='bilinear',align_corners=False)

def evaluate(model,loader,device):
    cm=np.zeros((5,5),dtype=np.int64); model.eval()
    with torch.inference_mode():
        for x,y in loader:
            p=logits(model,x.to(device)).argmax(1).cpu().numpy(); y=y.numpy(); good=y!=255
            cm+=np.bincount(5*y[good]+p[good],minlength=25).reshape(5,5)
    return cm

def summary(cm):
    tp=cm.diagonal(); den=cm.sum(0)+cm.sum(1); f=np.divide(2*tp,den,out=np.zeros(5),where=den>0); union=den-tp; iou=np.divide(tp,union,out=np.zeros(5),where=union>0)
    precision=np.divide(tp,cm.sum(0),out=np.zeros(5),where=cm.sum(0)>0); recall=np.divide(tp,cm.sum(1),out=np.zeros(5),where=cm.sum(1)>0)
    return dict(confusion_matrix=cm.tolist(),accuracy=float(tp.sum()/max(1,cm.sum())),macro_f1=float(f.mean()),mean_iou=float(iou.mean()),class_precision=precision.tolist(),class_recall=recall.tolist(),class_f1=f.tolist(),class_iou=iou.tolist())

def train(root,out,epochs=10,batch=2,pretrained=True):
    from engine import validate_dataset
    validate_dataset(root); torch.manual_seed(42); device='cuda' if torch.cuda.is_available() else 'cpu'
    if device!='cuda': raise RuntimeError('GPU required for this training workflow. Enable Colab GPU runtime.')
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    loaders={s:DataLoader(Tiles(root,s),batch_size=batch if s=='train' else 1,shuffle=s=='train',num_workers=0) for s in ['train','val','test']}
    model=build(pretrained).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=6e-5); best=-1; history=[]
    for epoch in range(epochs):
        model.train(); losses=[]
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(set_to_none=True); loss=nn.functional.cross_entropy(logits(model,x),y,ignore_index=255); loss.backward(); optimizer.step(); losses.append(loss.item())
        v=summary(evaluate(model,loaders['val'],device)); history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'val_macro_f1':v['macro_f1']}); print(history[-1],flush=True)
        if v['macro_f1']>best:
            best=v['macro_f1']; model.save_pretrained(out/'model',safe_serialization=True)
    model=SegformerForSemanticSegmentation.from_pretrained(out/'model').to(device); result=summary(evaluate(model,loaders['val'],device)); from comparison import dataset_id; result.update(history=history,split='val',model='SegFormer-B0',dataset_id=dataset_id(root),pretrained=pretrained); (out/'metrics.json').write_text(json.dumps(result,indent=2)); return result

def load_predictor(path):
    torch.set_num_threads(2); model=SegformerForSemanticSegmentation.from_pretrained(path,local_files_only=True).eval()
    if model.config.num_channels!=6 or model.config.num_labels!=5: raise ValueError('Expected V3 six-channel, five-class SegFormer checkpoint')
    def predict(a):
        with torch.inference_mode():
            h,w=a.shape[1:]; x=torch.from_numpy(a[None]); x=nn.functional.pad(x,(0,max(0,32-w),0,max(0,32-h))); return (logits(model,x).argmax(1)[0,:h,:w].numpy()+1).astype('uint8')
    return predict

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('dataset'); p.add_argument('output'); p.add_argument('--epochs',type=int,default=10); p.add_argument('--batch',type=int,default=2); a=p.parse_args(); print(train(a.dataset,a.output,a.epochs,a.batch))
