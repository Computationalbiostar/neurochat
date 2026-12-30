"""Scan model for NeuroChat: names the tumour type and outlines it.

Run as a script to train one model; import ScanReader to analyse an image.
"""
import copy, json, random, sys, time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score

CLASSES = ["meningioma", "glioma", "pituitary tumour"]     # figshare labels 1, 2, 3
SIZE = 320
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def to_uint8(im, size=SIZE):
    """Any greyscale array to a size x size uint8 image, ignoring extreme pixel values."""
    im = np.asarray(im, dtype=np.float32)
    lo, hi = np.percentile(im, [0.5, 99.5])
    im = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.asarray(Image.fromarray((im * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR))


def normalise(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - mean) / std


def eval_batch(x):
    return normalise(x[:, None].float() / 255)


def train_batch(x, m):
    """Same random zoom, shift, rotation and mirror for image and mask, then brightness and contrast."""
    b, dev = len(x), x.device
    def rand(lo, hi): return torch.empty(b, device=dev).uniform_(lo, hi)
    x, m = x[:, None].float() / 255, m[:, None].float()
    s, a = rand(0.85, 1.1), torch.deg2rad(rand(-15, 15))
    flip = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.stack([torch.stack([s * flip * a.cos(), -s * flip * a.sin(), rand(-0.08, 0.08)], 1),
                         torch.stack([s * a.sin(), s * a.cos(), rand(-0.08, 0.08)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    m = (F.grid_sample(m, grid, align_corners=False) > 0.5).float()
    x = (x * rand(0.8, 1.2).view(-1, 1, 1, 1)).clamp(0, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (mean + (x - mean) * rand(0.8, 1.2).view(-1, 1, 1, 1)).clamp(0, 1)
    return normalise(x), m


class ScanNet(nn.Module):
    """EfficientNet-B0 with two outputs: tumour type and tumour outline (small U-Net decoder)."""
    def __init__(self, pretrained):
        super().__init__()
        self.enc = timm.create_model("efficientnet_b0", pretrained=pretrained, features_only=True)
        ch = self.enc.feature_info.channels()
        self.drop, self.cls = nn.Dropout(0.3), nn.Linear(ch[-1], len(CLASSES))
        def conv(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        widths, self.up, prev = [128, 64, 48, 32], nn.ModuleList(), ch[-1]
        for skip, w in zip(ch[-2::-1], widths):
            self.up.append(conv(prev + skip, w)); prev = w
        self.seg = nn.Conv2d(prev, 1, 1)

    def forward(self, x):
        feats = self.enc(x)
        pooled = feats[-1].mean((2, 3))
        d = feats[-1]
        for skip, block in zip(feats[-2::-1], self.up):
            d = block(torch.cat([F.interpolate(d, size=skip.shape[2:], mode="nearest"), skip], 1))
        mask = F.interpolate(self.seg(d), size=x.shape[2:], mode="bilinear", align_corners=False)
        return {"logits": self.cls(self.drop(pooled)), "mask": mask, "pooled": pooled, "last": feats[-1]}


def heatmap(model, last, cls):
    """Class activation map: exactly how much each location adds to the score of class `cls`."""
    cam = torch.einsum("bchw,bc->bhw", last.float(), model.cls.weight[cls].float())
    return F.interpolate(cam[:, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0]


def dice(p, t):
    return (2 * (p & t).sum((1, 2)) / ((p.sum((1, 2)) + t.sum((1, 2))).clamp(min=1))).float()


def train(cfg):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = dev == "cuda"
    torch.backends.cudnn.benchmark = True
    data = np.load(cfg["data"])
    X, M = torch.from_numpy(data["images"]).to(dev), torch.from_numpy(data["masks"]).to(dev)
    y = torch.from_numpy(data["y"]).long().to(dev)
    idx = {s: torch.from_numpy(np.flatnonzero(data["split"] == s)).to(dev) for s in ["train", "val", "test"]}
    for f in (random.seed, np.random.seed, torch.manual_seed, torch.cuda.manual_seed_all): f(cfg["seed"])

    model = ScanNet(cfg["pretrained"]).to(dev)
    bs, epochs, w = cfg["batch"], cfg["epochs"], cfg["mask_weight"]
    steps = len(idx["train"]) // bs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=epochs * steps, pct_start=0.1)
    ce, scaler = nn.CrossEntropyLoss(label_smoothing=0.05), torch.amp.GradScaler(dev, enabled=gpu)

    @torch.no_grad()
    def run(split):
        model.eval(); out = {k: [] for k in ["logits", "pooled", "dice", "hit"]}
        for i in idx[split].split(32):
            with torch.autocast(dev, enabled=gpu): r = model(eval_batch(X[i]))
            truth = M[i].bool()
            out["logits"].append(r["logits"].float()); out["pooled"].append(r["pooled"].float())
            out["dice"].append(dice(r["mask"][:, 0] > 0, truth))
            peak = heatmap(model, r["last"], r["logits"].argmax(1)).flatten(1).argmax(1)
            near = F.max_pool2d(truth[:, None].float(), 33, stride=1, padding=16)      # allow 16 pixels of error
            out["hit"].append(near.flatten(1).gather(1, peak[:, None])[:, 0])
        return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}

    yv, best, state, start = y[idx["val"]].cpu().numpy(), -1, None, time.time()
    for ep in range(1, epochs + 1):
        model.train(); tot = torch.zeros((), device=dev)
        order = idx["train"][torch.randperm(len(idx["train"]), device=dev)]
        for k in range(steps):
            i = order[k * bs:(k + 1) * bs]
            xb, mb = train_batch(X[i], M[i])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, enabled=gpu): r = model(xb)
            loss = ce(r["logits"].float(), y[i])
            if w > 0:
                logit, p = r["mask"].float(), r["mask"].float().sigmoid()
                soft = 1 - ((2 * (p * mb).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + mb.sum((1, 2, 3)) + 1)).mean()
                loss = loss + w * (F.binary_cross_entropy_with_logits(logit, mb) + soft)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= before: sched.step()
            tot += loss.detach()
        v = run("val"); f1 = f1_score(yv, v["logits"].argmax(1), average="macro")
        print(f"epoch {ep:2d}  loss {tot.item() / steps:.3f}  val macro-F1 {f1:.4f}  val outline Dice {v['dice'].mean():.3f}",
              flush=True)
        if f1 > best: best, state = f1, copy.deepcopy({k: t.cpu() for k, t in model.state_dict().items()})
    model.load_state_dict(state)
    res = {f"{s}_{k}": a for s in idx for k, a in run(s).items()}
    np.savez(cfg["out"] + ".npz", val_f1=best, minutes=(time.time() - start) / 60, **res)
    torch.save(state, cfg["out"] + ".pt")


class ScanReader:
    """Analyses one image. `settings` holds the values worked out on the validation set."""
    def __init__(self, weights, settings, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ScanNet(pretrained=False)
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.to(self.dev).eval()
        with open(settings) as f: self.s = json.load(f)
        self.bank = torch.tensor(np.load(self.s["feature_bank"]), device=self.dev)

    @staticmethod
    def unusualness(pooled, bank, k=5):
        """1 minus the mean cosine similarity to the k most similar training scans."""
        sims = F.normalize(pooled.float(), dim=1) @ F.normalize(bank.float(), dim=1).T
        return 1 - sims.topk(min(k, bank.shape[0]), 1).values.mean(1)

    @torch.no_grad()
    def read(self, image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        colour = float((rgb.max(2) - rgb.min(2)).mean())        # 0 for a true greyscale image
        grey = to_uint8(np.asarray(image.convert("L")))
        blank = np.asarray(image.convert("L")).std() < 5
        r = self.model(eval_batch(torch.from_numpy(grey.copy())[None].to(self.dev)))
        prob = (r["logits"][0].float() / self.s["temperature"]).softmax(0).cpu().numpy()
        strange = float(self.unusualness(r["pooled"], self.bank)[0])
        mask = (r["mask"][0, 0] > 0).cpu().numpy()
        if blank or colour > 12 or strange > self.s["max_unusualness"]: status = "unusual"
        elif prob.max() < self.s["min_confidence"]: status = "refer"
        else: status = "ok"
        return {"status": status, "label": CLASSES[int(prob.argmax())], "confidence": float(prob.max()),
                "probs": {c: float(p) for c, p in zip(CLASSES, prob)}, "unusualness": strange,
                "grey": grey, "mask": mask}


if __name__ == "__main__":
    train(json.loads(sys.argv[1]))
