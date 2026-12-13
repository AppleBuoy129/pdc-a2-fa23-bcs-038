"""
FA23-BCS-038 | PDC Assignment 2 | Food-101 fine-tuning on Kaggle (GPU T4 x2).

One script, two modes (decided automatically):

  FIRST RUN  - the checkpoint dataset has no model.pt yet.
               ImageNet-pretrained ResNet-50, trained on ALL of train.txt for EPOCHS_FIRST epochs
               (15-20 allowed). Also times one epoch on 1 GPU and one on 2 GPUs.
  RETRAIN    - the checkpoint dataset already holds model.pt.
               Load it, train 5 more epochs on the rows of the new batch csv plus 30,000 random
               images from train.txt, then evaluate on test.txt.

Outputs (in /kaggle/working):  model.pt, metrics.json, train_log.json

Accuracy = top-1 accuracy on test.txt. test.txt is NEVER used for training. The reserved 10% is
never touched (the split is recomputed here with the SAME function as split.py).

Speed trick: JPEG decoding on the 4 Kaggle CPU cores would starve two T4s, so every image is
decoded ONCE (short side -> 224, centre crop 224x224, uint8) into RAM. Augmentation
(random-resized-crop + flip) then runs on the GPU. Epochs become GPU-bound, so the 1-GPU vs
2-GPU (nn.DataParallel) timing really measures GPU scaling.
"""
import os, sys, csv, json, math, time, random, queue, threading
from pathlib import Path
from multiprocessing import Pool

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# ----------------------------------------------------------------------------- config
STUDENT_ID = "FA23-BCS-038"
SEED = 1503401874
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20

BATCH_DS = os.environ.get("BATCH_DS", "pdc-a2-fa23-bcs-038-batch")   # Kaggle dataset slugs (private)
CKPT_DS = os.environ.get("CKPT_DS", "pdc-a2-fa23-bcs-038-ckpt")

IMG = 224
GLOBAL_BS = 128                       # same global batch on 1 GPU and on 2 GPUs
EPOCHS_FIRST = int(os.environ.get("EPOCHS_FIRST", 20))      # assignment: 15-20
EPOCHS_RETRAIN = int(os.environ.get("EPOCHS_RETRAIN", 5))   # assignment: 5
EXTRA_TRAIN = int(os.environ.get("EXTRA_TRAIN", 30000))     # assignment: 30,000
LIMIT_TRAIN = int(os.environ.get("LIMIT_TRAIN", 0))         # >0 only for local smoke tests
LIMIT_TEST = int(os.environ.get("LIMIT_TEST", 0))

IN = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))

CHANNELS_LAST = False   # set in main(): only on Volta/Turing/Ampere (T4 = 7.5); slower on some newer GPUs/builds

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- split (identical to split.py)
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):        # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)  # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ----------------------------------------------------------------------------- locating inputs
def find_food():
    """Find the folder holding meta/classes.txt (Kaggle mounts it e.g. at
    /kaggle/input/datasets/dansbecker/food-101/food-101/food-101)."""
    if os.environ.get("FOOD_DIR"):
        return Path(os.environ["FOOD_DIR"])
    stack = [(IN, 0)]
    while stack:
        d, depth = stack.pop()
        if (d / "meta" / "classes.txt").exists():
            return d
        if depth < 6:
            for c in sorted(d.iterdir()):
                if c.is_dir() and c.name != "images":     # never list the 101k images
                    stack.append((c, depth + 1))
    raise SystemExit(f"Food-101 (meta/classes.txt) not found under {IN}. Is dansbecker/food-101 in dataset_sources?")


def find_dataset(slug):
    """Directory of an attached Kaggle dataset (works for both old and new mount layouts)."""
    for pat in (slug, f"*/{slug}", f"*/*/{slug}"):
        for d in sorted(IN.glob(pat)):
            if d.is_dir():
                return d
    return None


def image_path(food, image_id):
    return str(Path(food) / "images" / (image_id + ".jpg"))


# ----------------------------------------------------------------------------- image cache
def preprocess(im):
    """PIL RGB image -> uint8 HxWx3 (224x224). MUST match app/main.py."""
    w, h = im.size
    s = IMG / min(w, h)
    nw, nh = max(IMG, round(w * s)), max(IMG, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR, reducing_gap=2.0)
    l, t = (nw - IMG) // 2, (nh - IMG) // 2
    im = im.crop((l, t, l + IMG, t + IMG))
    return np.asarray(im, dtype=np.uint8)


def _load(path):
    try:
        with Image.open(path) as im:
            return preprocess(im.convert("RGB"))
    except Exception as e:  # corrupt / missing file -> skipped
        return None


def build_cache(paths, labels, name):
    t0 = time.time()
    n = len(paths)
    X = np.zeros((n, IMG, IMG, 3), np.uint8)
    keep = np.ones(n, bool)
    with Pool(min(os.cpu_count() or 2, 8)) as pool:
        for i, r in enumerate(pool.imap(_load, paths, chunksize=64)):
            if r is None:
                keep[i] = False
            else:
                X[i] = r
            if (i + 1) % 10000 == 0:
                log(f"  [{name}] decoded {i + 1}/{n}  ({time.time() - t0:.0f}s)")
    if not keep.all():
        log(f"  [{name}] skipped {int((~keep).sum())} unreadable images")
        X, labels = X[keep], [l for l, k in zip(labels, keep) if k]
    log(f"  [{name}] cached {len(X)} images in {time.time() - t0:.0f}s  ({X.nbytes / 1e9:.1f} GB)")
    return X, np.asarray(labels, dtype=np.int64)


# ----------------------------------------------------------------------------- GPU data path
def batch_iter(X, y, order, bs, drop_last, prefetch=3):
    """Background thread slices the RAM cache into pinned uint8 batches."""
    q = queue.Queue(maxsize=prefetch)
    n = len(order)
    stop = n - (n % bs) if drop_last else n

    def work():
        try:
            for i in range(0, stop, bs):
                ib = np.sort(order[i:i + bs])
                xb = torch.from_numpy(X[ib])
                if torch.cuda.is_available():
                    xb = xb.pin_memory()
                q.put((xb, torch.from_numpy(y[ib])))
            q.put(None)
        except Exception as e:  # pragma: no cover
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        if isinstance(item, Exception):
            raise item
        yield item


def gpu_prepare(xb, dev, train):
    x = xb.to(dev, non_blocking=True).permute(0, 3, 1, 2).float()
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1) * 255
    x = (x - mean) / std
    if train:
        B = x.shape[0]
        area = torch.empty(B, device=dev).uniform_(0.40, 1.0)
        r = torch.exp(torch.empty(B, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)))
        w = torch.sqrt(area * r).clamp(max=1.0)
        h = torch.sqrt(area / r).clamp(max=1.0)
        cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)
        cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
        flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
        theta = torch.zeros(B, 2, 3, device=dev)
        theta[:, 0, 0] = w * flip
        theta[:, 0, 2] = cx
        theta[:, 1, 1] = h
        theta[:, 1, 2] = cy
        grid = F.affine_grid(theta, (B, 3, IMG, IMG), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    return x.contiguous(memory_format=torch.channels_last) if CHANNELS_LAST else x


# ----------------------------------------------------------------------------- model
class AMP(nn.Module):
    """autocast must live inside forward(): nn.DataParallel runs replicas in worker threads."""

    def __init__(self, m, enabled):
        super().__init__()
        self.m, self.enabled = m, enabled

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.enabled):
            return self.m(x)


def make_model(num_classes, pretrained):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


@torch.no_grad()
def evaluate(net, dev, X, y, bs=256):
    net.eval()
    correct = 0
    for xb, yb in batch_iter(X, y, np.arange(len(y)), bs, drop_last=False):
        out = net(gpu_prepare(xb, dev, train=False))
        correct += int((out.argmax(1).cpu() == yb).sum())
    return correct / len(y)


def train_epochs(base, dev, X, y, epochs, peak_lr, plan, tag):
    """plan(epoch)-> number of GPUs to use in that epoch. Returns list of per-epoch stats."""
    ngpu = torch.cuda.device_count()
    use_amp = dev.type == "cuda"
    single = AMP(base, use_amp)
    multi = nn.DataParallel(single, device_ids=list(range(ngpu))) if ngpu > 1 else single

    head = list(base.fc.parameters())
    head_ids = {id(p) for p in head}
    rest = [p for p in base.parameters() if id(p) not in head_ids]
    opt = torch.optim.SGD(
        [{"params": rest, "lr": peak_lr, "base": peak_lr},
         {"params": head, "lr": peak_lr * 5, "base": peak_lr * 5}],
        momentum=0.9, nesterov=True, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    steps_per_epoch = len(y) // GLOBAL_BS
    total, warm = epochs * steps_per_epoch, min(300, steps_per_epoch)
    step, stats = 0, []
    rng = np.random.default_rng(SEED)
    for ep in range(epochs):
        g = plan(ep)
        net = multi if g > 1 else single
        base.train()
        order = rng.permutation(len(y))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        loss_acc, nsteps = torch.zeros((), device=dev), 0
        for xb, yb in batch_iter(X, y, order, GLOBAL_BS, drop_last=True):
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for grp in opt.param_groups:
                grp["lr"] = grp["base"] * max(f, 0.01)
            x = gpu_prepare(xb, dev, train=True)
            t = yb.to(dev, non_blocking=True)
            out = net(x)
            loss = crit(out.float(), t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            nsteps += 1
            loss_acc += loss.detach()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        sec = time.time() - t0
        ips = steps_per_epoch * GLOBAL_BS / sec
        stats.append({"epoch": ep + 1, "gpus": g, "seconds": round(sec, 1), "img_per_sec": round(ips, 1)})
        log(f"[{tag}] epoch {ep + 1}/{epochs}  gpus={g}  time={sec:.1f}s  {ips:.0f} img/s  "
            f"loss={float(loss_acc) / max(nsteps, 1):.3f}")
    return stats, multi


# ----------------------------------------------------------------------------- batch csv
def read_batch(batch_dir, classes):
    """Rows of every csv in the batch dataset: (image_id, class_idx). Class comes from the label column."""
    cidx = {c: i for i, c in enumerate(classes)}
    rows, names = [], []
    for f in sorted(Path(batch_dir).glob("*.csv")):
        n0 = len(rows)
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                iid, lab = (r.get("image_id") or "").strip(), (r.get("label") or "").strip()
                if iid and lab in cidx:
                    rows.append((iid, cidx[lab]))
                elif iid:
                    log(f"  ignoring row with unknown label {lab!r}: {iid}")
        if len(rows) > n0:
            names.append(f.stem)
    return rows, (names[-1] if names else None)


# ----------------------------------------------------------------------------- main
def main():
    t_script = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    ngpu = torch.cuda.device_count()
    dev = torch.device("cuda:0" if ngpu else "cpu")
    log(f"GPU count: {ngpu}")
    for i in range(ngpu):
        log(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    torch.backends.cudnn.benchmark = True
    global CHANNELS_LAST
    CHANNELS_LAST = bool(ngpu) and torch.cuda.get_device_capability(0)[0] in (7, 8)
    log(f"channels_last={CHANNELS_LAST}")

    food = find_food()
    log(f"Food-101 at {food}")
    train_ids, test_ids, _reserved = split(SEED, food, TRAIN_FRAC, TEST_FRAC)  # reserved 10% is never used
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    log(f"classes={len(classes)} train={len(train_ids)} test={len(test_ids)}")
    assert len(set(train_ids) & set(test_ids)) == 0

    ckpt_dir = find_dataset(CKPT_DS)
    ckpt_file = ckpt_dir / "model.pt" if ckpt_dir else None
    retrain = bool(ckpt_file and ckpt_file.exists())
    log(f"checkpoint dataset: {ckpt_dir}  ->  mode = {'RETRAIN' if retrain else 'FIRST RUN'}")

    if LIMIT_TEST:
        test_ids = random.Random(1).sample(test_ids, min(LIMIT_TEST, len(test_ids)))
    t_start = time.time()   # train_minutes starts here (data caching is part of the run)

    if retrain:
        ck = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        assert ck["classes"] == classes, "class list of checkpoint differs from Food-101"
        batch_dir = find_dataset(BATCH_DS)
        rows, batch_name = read_batch(batch_dir, classes) if batch_dir else ([], None)
        if not rows:
            raise SystemExit("RETRAIN needs a batch csv with rows (image_id,label) in the batch dataset")
        log(f"new batch '{batch_name}': {len(rows)} rows")
        rnd = random.Random(time.time_ns())
        extra = rnd.sample(train_ids, min(EXTRA_TRAIN, len(train_ids)))
        tr_paths = [image_path(food, i) for i, _ in rows] + [image_path(food, i) for i in extra]
        tr_lab = [c for _, c in rows] + [cidx[i.split("/")[0]] for i in extra]
        epochs, peak_lr = EPOCHS_RETRAIN, 0.004
        first = ck["first_run"]
    else:
        batch_name = "none"
        sub = train_ids
        if LIMIT_TRAIN:
            sub = random.Random(2).sample(train_ids, min(LIMIT_TRAIN, len(train_ids)))
        tr_paths = [image_path(food, i) for i in sub]
        tr_lab = [cidx[i.split("/")[0]] for i in sub]
        epochs, peak_lr = EPOCHS_FIRST, 0.01
        first = None

    log("building RAM caches (decode once) ...")
    Xtr, ytr = build_cache(tr_paths, tr_lab, "train")
    Xte, yte = build_cache([image_path(food, i) for i in test_ids], [cidx[i.split("/")[0]] for i in test_ids], "test")

    base = make_model(len(classes), pretrained=not retrain)
    if retrain:
        base.load_state_dict(ck["state_dict"])
    base = base.to(dev)
    if CHANNELS_LAST:
        base = base.to(memory_format=torch.channels_last)

    if not retrain and ngpu >= 2:
        # epoch 1: 2 GPUs (cuDNN warm-up), epoch 2: 1 GPU (timed), epoch 3: 2 GPUs (timed), rest: 2 GPUs
        plan = lambda ep: 1 if ep == 1 else ngpu
    else:
        plan = lambda ep: ngpu

    stats, net = train_epochs(base, dev, Xtr, ytr, epochs, peak_lr, plan, "retrain" if retrain else "first")
    acc = evaluate(net, dev, Xte, yte)
    log(f"TEST top-1 accuracy = {acc:.4f}  ({len(yte)} images)")
    run_minutes = (time.time() - t_start) / 60

    if first is None:   # first run defines gpus + train_minutes for the whole project
        first = {"gpus": ngpu, "train_minutes": round(run_minutes, 1)}
    metrics = {
        "accuracy": round(acc, 6),
        "model_version": "build-0",          # Jenkins rewrites this to build-$BUILD_NUMBER on deploy
        "trained_on_batch": batch_name,
        "gpus": int(first["gpus"]),
        "train_minutes": float(first["train_minutes"]),
        "student_id": STUDENT_ID,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in base.state_dict().items()},
                "classes": classes, "arch": "resnet50", "img_size": IMG, "first_run": first},
               OUT / "model.pt")

    speed = {}
    one = [s for s in stats if s["gpus"] == 1 and len(stats) > 2]
    two = [s for s in stats[2:] if s["gpus"] == 2] if len(stats) > 2 else []
    if one and two:
        speed = {"epoch_seconds_1gpu": one[0]["seconds"], "epoch_seconds_2gpu": two[0]["seconds"],
                 "speedup": round(one[0]["seconds"] / two[0]["seconds"], 2)}
        log(f"SPEEDUP  1 GPU: {speed['epoch_seconds_1gpu']}s/epoch   2 GPUs: {speed['epoch_seconds_2gpu']}s/epoch   "
            f"-> x{speed['speedup']}")
    (OUT / "train_log.json").write_text(json.dumps(
        {"mode": "retrain" if retrain else "first", "epochs": stats, "speedup": speed,
         "run_minutes": round(run_minutes, 1), "script_minutes": round((time.time() - t_script) / 60, 1),
         "n_train": int(len(ytr)), "n_test": int(len(yte)), "metrics": metrics}, indent=2))
    log("metrics.json:", json.dumps(metrics))
    log(f"done in {(time.time() - t_script) / 60:.1f} min")


if __name__ == "__main__":
    main()
