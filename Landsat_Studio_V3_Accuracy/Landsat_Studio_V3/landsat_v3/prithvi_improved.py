"""Experimental single-frame Prithvi encoder + trainable dense decoder.
TerraTorch 1.2.1 registry API. Run smoke test on GPU before training.
"""
import argparse,json,hashlib
import numpy as np
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformer import Tiles,summary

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

def train(root, baseline, out, epochs=10, batch=1):
    root, baseline, out = map(Path, (root, baseline, out))
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a GPU runtime in Colab.')
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = 'cuda'
    train_ds, val_ds = Tiles(root, 'train'), Tiles(root, 'val')
    assert len(train_ds) == 378 and len(val_ds) == 80
    counts = np.zeros(6, dtype=np.int64)
    patch_weights = []
    for path in train_ds.files:
        with np.load(path) as d:
            x, y = d['x'], d['y']
            assert x.shape == (6,128,128) and y.shape == (128,128)
            assert np.isfinite(x).all() and np.isin(y, range(6)).all()
            counts += np.bincount(y.ravel().astype(int), minlength=6)
            patch_weights.append(8.0 if (y == 5).any() else 1.0)
    meta = json.loads((root / 'dataset.json').read_text())
    assert counts[1:].tolist() == [meta['counts']['train'][str(i)] for i in range(1,6)]
    assert counts[5] == 131
    # Moderate, capped weighting to avoid extreme inverse-frequency weights.
    weights = np.clip(np.sqrt(np.median(counts[1:]) / counts[1:]), .5, 40.)
    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    sampler = WeightedRandomSampler(patch_weights, len(train_ds), replacement=True,
                                    generator=torch.Generator().manual_seed(42))
    tr = DataLoader(train_ds, batch_size=batch, sampler=sampler, num_workers=0)
    va = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    model = Prithvi(False)
    model.load_state_dict(torch.load(baseline, map_location="cpu", weights_only=True))
    model.to(device).eval()
    with torch.inference_mode():
        assert model(torch.zeros(1,6,128,128,device=device)).shape == (1,5,128,128)
    base = summary(eval_cm(model, va, device))
    print('Training counts:', counts[1:].tolist(), flush=True)
    print('Barren-containing patches:', sum(w > 1 for w in patch_weights), flush=True)
    print('Loss weights:', weights.tolist(), flush=True)
    print('Baseline validation:', base, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": 5e-6}, {"params": model.decoder.parameters(), "lr": 5e-5}])
    best = -1.0
    history = []
    best_epoch = None
    for epoch in range(1, epochs+1):
        model.train()
        losses = []
        for x,y in tr:
            x,y = x.to(device), y.to(device)
            if not (y != 255).any():
                continue
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y, weight=weights, ignore_index=255)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        v = summary(eval_cm(model, va, device))
        row = dict(epoch=epoch, loss=float(np.mean(losses)), **v)
        history.append(row)
        print(f"Epoch {epoch}: loss={row['loss']:.4f}, macro F1={v['macro_f1']:.6f}, barren F1={v['class_f1'][4]:.6f}, barren precision={v['class_precision'][4]:.6f}, barren recall={v['class_recall'][4]:.6f}", flush=True)
        if v['macro_f1'] > best:
            best, best_epoch = v['macro_f1'], epoch
            torch.save(model.state_dict(), out / 'prithvi.pt')
        (out / 'history.json').write_text(json.dumps(history, indent=2))
    del opt
    model.load_state_dict(torch.load(out/'prithvi.pt', map_location='cpu', weights_only=True))
    selected = model
    result = summary(eval_cm(selected, va, device))
    result.update(model='Prithvi-EO 2.0 100M-TL improved', split='val', baseline_validation=base,
                  best_epoch=best_epoch, history=history, training_counts=counts[1:].tolist(),
                  class_weights=weights.tolist(), minority_patch_multiplier=8.0,
                  encoder_lr=5e-6, decoder_lr=5e-5, initialization=str(baseline),
                  beats_baseline_macro_f1=bool(result['macro_f1'] > base['macro_f1']),
                  evaluation='Dynamic World pseudo-label agreement, not independent accuracy')
    h = hashlib.sha256()
    for p in sorted(val_ds.files):
        h.update(p.name.encode()); h.update(hashlib.sha256(p.read_bytes()).digest())
    result['validation_fingerprint'] = h.hexdigest()
    (out/'metrics.json').write_text(json.dumps(result, indent=2))
    print('Best epoch:', best_epoch, 'Best validation macro F1:', best, flush=True)
    print('Baseline validation macro F1:', base['macro_f1'], flush=True)
    print('Selected experimental checkpoint saved:', out, flush=True)
    print('Test evaluation deferred; original baseline unchanged.', flush=True)
    return result

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset'); p.add_argument('baseline'); p.add_argument('output')
    p.add_argument('--epochs', type=int, default=10); p.add_argument('--batch', type=int, default=1)
    a = p.parse_args()
    train(a.dataset, a.baseline, a.output, a.epochs, a.batch)
