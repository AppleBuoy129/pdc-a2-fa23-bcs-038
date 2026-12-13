# PDC Assignment 2 – Food-101 classifier, multi-GPU training, Jenkins retraining pipeline

Student: **FA23-BCS-038** (JAMIL AHMAD) · seed `1503401874` · split 70 / 20 / 10 (`split.py`, config in `config/FA23-BCS-038.json`)

```
GitHub push (data/batch_XX.csv) ──webhook──► Jenkins (EC2)
   │ 1  git diff HEAD~1 HEAD -- data/  →  upload csv as new version of Kaggle dataset  pdc-a2-fa23-bcs-038-batch
   │ 2  kaggle kernels push  (kaggle/train.py, GPU T4 x2)  ── reads Food-101 + batch + checkpoint datasets on Kaggle
   │ 3  poll kaggle kernels status (40 min timeout)
   │ 4  kaggle kernels output  → model.pt + metrics.json
   │ 5  gate: new accuracy > curl $APP_URL/accuracy ?
   ▼ yes                                   ▼ no
 upload model.pt to checkpoint dataset     print "model rejected" (build stays green, nothing changes)
 docker build → push :latest + :build-N
 docker rm -f / docker run -d --restart always -p 8000:8000
 print "model deployed"
```

## Repository layout

| path | what |
|---|---|
| `config/FA23-BCS-038.json` | my config (seed, fractions) |
| `split.py` | instructor's split script, unchanged |
| `data/` | batch csvs (`image_id,label`) – a push of one of these triggers the pipeline |
| `kaggle/train.py`, `kaggle/kernel-metadata.json` | the training notebook (script kernel) and its Kaggle metadata |
| `app/main.py`, `app/requirements.txt` | FastAPI service (`GET /accuracy`, `POST /predict`) |
| `Dockerfile` | CPU image; copies `model.pt` + `metrics.json` into it |
| `jenkins/build.sh` | the whole "Execute shell" step; `jenkins/job-config.xml` = the Freestyle job as XML |
| `scripts/` | `ec2_setup.sh` (Docker + Jenkins on Ubuntu 24.04), `make_test_batch.py`, `first_deploy.sh` |
| `report/` | report generator (`build_report.py`) and screenshots |

## How training works (`kaggle/train.py`)

* **Mode is automatic**: no `model.pt` in the checkpoint dataset → *first run* (ImageNet ResNet-50, all of `train.txt`, 20 epochs, DataParallel on 2 GPUs).
  `model.pt` present → *retrain* (load it, 5 epochs on the new batch rows + 30 000 random `train.txt` images, then evaluate on `test.txt`).
* The split is recomputed inside the kernel with the same function as `split.py`; only `train.txt` ids (and batch rows) are ever trained on, `test.txt` is only evaluated, the reserved 10 % is never read.
* Data path: Kaggle has only 4 CPU cores, which cannot feed two T4s with JPEG decoding every epoch (my first attempt: 2 GPUs were *slower* than 1). So every image is decoded once into a uint8 224×224 RAM cache and augmentation (random-resized-crop + flip) runs on the GPU → epochs are GPU-bound and 2 GPUs really are faster.
* Epoch plan of the first run: epoch 1 on 2 GPUs (warm-up), epoch 2 on **1 GPU** (timed), epoch 3 on **2 GPUs** (timed), then 2 GPUs → gives the 1-GPU vs 2-GPU speedup for the report (`train_log.json`).
* `metrics.json` = `{accuracy, model_version, trained_on_batch, gpus, train_minutes, student_id}`. `gpus` / `train_minutes` of the first run are stored inside `model.pt` and copied unchanged by every retrain; Jenkins rewrites `model_version` to `build-<BUILD_NUMBER>` when it deploys.
* The app uses exactly the same pre-processing as the evaluation (short side 224, centre crop, ImageNet normalisation), so `/predict` accuracy ≈ reported accuracy.

## One-time setup (what only you can do)

1. **GitHub**: create repo `pdc-a2-fa23-bcs-038`, push this folder, add `qasimalik@gmail.com` as collaborator (Settings → Collaborators → *Write*).
2. **Docker Hub**: create public repo `<dockerhub-user>/fa23-bcs-038-food101`, and an access token (Account settings → Security → New access token, *Read & Write*).
3. **Kaggle**: Settings → API → create a token (needed for Jenkins). Datasets `pdc-a2-fa23-bcs-038-batch` and `pdc-a2-fa23-bcs-038-ckpt` already exist (private).
4. **EC2**: Ubuntu **24.04** (the Kaggle CLI needs Python ≥ 3.11), t3.medium (4 GB) or bigger, 30 GB disk, security group: 22, 8080, 8000 open.
   `bash scripts/ec2_setup.sh` installs Docker, Java and Jenkins.
5. **First model on the VM**: copy `model.pt` + `metrics.json` (from the first Kaggle run) into the repo root on the VM and run `bash scripts/first_deploy.sh <dockerhub-user>`. Check `curl http://<ip>:8000/accuracy`.
6. **Jenkins** (http://\<ip\>:8080):
   * install suggested plugins + *GitHub*, *Credentials Binding*;
   * Credentials (global): `kaggle-username` (Secret text), `kaggle-key` (Secret text – the API key/token), `dockerhub` (Username with password – the access token as password);
   * create the job from `jenkins/job-config.xml` (after replacing `__GITHUB_USER__`):
     `curl -u admin:<api-token> -H "Content-Type: application/xml" --data-binary @jenkins/job-config.xml "http://localhost:8080/createItem?name=food101-retrain"`
     (or by hand: Freestyle → Git SCM → *GitHub hook trigger for GITScm polling* → Use secret texts → Execute shell `bash jenkins/build.sh`);
   * Manage Jenkins → Security → Authorization = *Logged-in users can do anything* + **Allow anonymous read access**;
   * GitHub repo → Settings → Webhooks → `http://<jenkins-ip>:8080/github-webhook/` (content type `application/json`, event *push*).
7. **Test the loop** (see below), then keep Jenkins and the container running until grading is over.

## Testing the loop yourself

```bash
python scripts/make_test_batch.py <path-to-food-101> data/batch_test.csv 300 train   # rows sampled from MY train.txt
git add data/batch_test.csv && git commit -m "test batch" && git push
```
Watch Jenkins: build starts → dataset version → kernel → `model deployed` or `model rejected`.
Afterwards the app reports the model that was last deployed; whichever happened is consistent (new accuracy + new image + `deployed`, or nothing changed + `rejected`).
