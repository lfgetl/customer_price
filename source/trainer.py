import random
from tqdm import tqdm

import torch
from transformers import get_linear_schedule_with_warmup

from .model import custom_loss

class Trainer:
    def __init__(self, model, cfg, device, batcher):
        self.model, self.cfg, self.device, self.batcher = model, cfg, device, batcher
        self.use_amp = device.type == 'cuda'

    def _to_device(self, arrs):
        return [torch.from_numpy(a).to(self.device) for a in arrs]

    def fit(self, features, func=None):
        cfg, model, device = self.cfg, self.model, self.device
        rng = random.Random(cfg.seed)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
        n_batches = (len(features) + cfg.bs - 1) // cfg.bs
        total = n_batches * cfg.epochs
        sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
        scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

        for ep in tqdm(range(cfg.epochs)):
            model.train()
            nb = 0
            run = 0.0
            for idxs in self.batcher.batches(features, cfg.bs, True, rng):
                ids, attention_mask, allowed, correct_start, correct_end = self._to_device(self.batcher.collate(features, idxs, True))
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=self.use_amp):
                    start, end = model(ids, attention_mask)
                loss = 0.5 * (custom_loss(start, correct_start, allowed) + custom_loss(end, correct_end, allowed))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
                run += loss.item()
                nb += 1
                if nb % 200 == 0:
                    print(f"эпоха {ep}: step {nb}/{n_batches} loss={run / max(nb, 1):.4f}")
            print(f"эпоха {ep}: loss={run / max(nb, 1):.4f}")
            if func:
                func(ep)

    def predict(self, features, decoder):
        self.model.eval()
        out = [None] * len(features)
        with torch.no_grad():
            for idxs in self.batcher.batches(features, self.cfg.bs, False):
                ids, attention_mask, allowed = self._to_device(self.batcher.collate(features, idxs, False)[:3])
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    start, end = self.model(ids, attention_mask)
                start = start.masked_fill(~allowed, -1e9).log_softmax(-1).cpu().numpy()
                end = end.masked_fill(~allowed, -1e9).log_softmax(-1).cpu().numpy()
                for b, i in enumerate(idxs):
                    n = len(features[i].ids)
                    out[i] = decoder.top_spans(start[b, :n], end[b, :n], features[i].tok_msg)
        return out
            
