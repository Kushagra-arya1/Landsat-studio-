"""Experimental single-frame Prithvi encoder + trainable dense decoder.
TerraTorch 1.2.1 registry API. Run smoke test on GPU before training.
"""
import argparse,json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformer import Tiles,summary
from comparison import dataset_id
from engine import validate_dataset

class Prithvi(nn.Module):
    def __init__(self,pretrained):
        super().__init__()
        from terratorch.registry import BACKBONE_REGISTRY
        self.encoder=BACKBONE_REGISTRY.build('prithvi_eo_v2_100_tl',pretrained=pretrained,num_frames=1,bands=['BLUE','GREEN','RED','NIR_NARROW','SWIR_1','SWIR_2'],img_size=128)
        self.decoder=nn.Sequential(nn.Conv2d(768,256,3,padding=1),nn.GELU(),nn.Conv2d(256,5*16*16,1),nn.PixelShuffle(16))
        self.register_buffer('mean',torch.tensor([1087,1342,1433,2734,1958,1363]).view(1,6,1,1)/10000)
        self.register_buffer('std',torch.tensor([2248,2179,2178,1850,1242,1049]).view(1,6,1,1)/10000)
    def forward(self,x):
        # Undo common dataset normalization, then apply published HLS statistics.
        x=(x*.25+.25-self.mean)/self.std
        tokens=self.encoder(x.unsqueeze(2))[-1]
        if tokens.ndim!=3 or tokens.shape[1:]!=(65,768): raise RuntimeError(f'Unexpected backbone token shape: {tokens.shape}')
        return self.decoder(tokens[:,1:].transpose(1,2).reshape(-1,768,8,8))

def eval_cm(m,loader,device):
    import numpy as np
    cm=np.zeros((5,5),np.int64);m.eval()
    with torch.inference_mode():
        for x,y in loader:
            p=m(x.to(device)).argmax(1).cpu().numpy(); y=y.numpy(); g=y!=255
            cm+=np.bincount(5*y[g]+p[g],minlength=25).reshape(5,5)
    return cm

def train(root,out,epochs=10,batch=1):
    d=validate_dataset(root)
    if d['tile_size']!=128: raise ValueError('Use 128-pixel dataset')
    if not torch.cuda.is_available(): raise RuntimeError('Enable GPU runtime')
    torch.manual_seed(42); device='cuda'; m=Prithvi(True).to(device)
    with torch.no_grad(): assert m(torch.zeros(1,6,128,128,device=device)).shape==(1,5,128,128)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    loaders={s:DataLoader(Tiles(root,s),batch_size=batch if s=='train' else 1,shuffle=s=='train') for s in ('train','val')}
    opt=torch.optim.AdamW([{'params':m.encoder.parameters(),'lr':1e-5},{'params':m.decoder.parameters(),'lr':1e-4}]);best=-1;history=[]
    for epoch in range(epochs):
        m.train()
        for x,y in loaders['train']:
            opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x.to(device)),y.to(device),ignore_index=255);loss.backward();opt.step()
        v=summary(eval_cm(m,loaders['val'],device));history.append({'epoch':epoch+1,'val_macro_f1':v['macro_f1']});print(history[-1],flush=True)
        if v['macro_f1']>best:
            best=v['macro_f1'];torch.save(m.state_dict(),out/'prithvi.pt'); (out/'metrics.json').write_text(json.dumps(dict(v,model='Prithvi-EO 2.0 100M-TL',split='val',dataset_id=dataset_id(root),history=history),indent=2))

def load_predictor(path,device='cpu'):
    torch.set_num_threads(2);m=Prithvi(False);m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.to(device).eval()
    def pred(a):
        import numpy as np
        h,w=a.shape[1:]; result=np.zeros((h,w),np.uint8)
        with torch.inference_mode():
            for y in range(0,h,128):
                for x in range(0,w,128):
                    t=torch.from_numpy(a[:,y:y+128,x:x+128][None]).to(device);hh,ww=t.shape[-2:];t=F.pad(t,(0,128-ww,0,128-hh));result[y:y+hh,x:x+ww]=(m(t).argmax(1)[0,:hh,:ww].cpu().numpy()+1)
        return result
    return pred
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('output');p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch',type=int,default=1);a=p.parse_args();train(a.dataset,a.output,a.epochs,a.batch)
