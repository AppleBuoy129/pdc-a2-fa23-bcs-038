#!/usr/bin/env bash
# =============================================================================================
# FA23-BCS-038  |  Jenkins Freestyle job "food101-retrain"  |  Execute shell:  bash jenkins/build.sh
#
# Credentials (bound by Jenkins, never in git):
#   KAGGLE_USERNAME, KAGGLE_KEY   (or a new-style KGAT_... token in KAGGLE_KEY)
#   DOCKERHUB_USER,  DOCKERHUB_TOKEN
# Optional job environment:  APP_PORT (default 8000), APP_URL (default http://localhost:$APP_PORT)
# =============================================================================================
set -Eeuo pipefail

ROLL=fa23-bcs-038
BATCH_SLUG="${KAGGLE_USERNAME}/pdc-a2-${ROLL}-batch"        # private dataset: the newest batch csv
CKPT_SLUG="${KAGGLE_USERNAME}/pdc-a2-${ROLL}-ckpt"            # private dataset: model.pt of the deployed model
KERNEL_SLUG="${KAGGLE_USERNAME}/pdc-a2-${ROLL}-train"  # must equal "id" in kaggle/kernel-metadata.json
IMAGE="${DOCKERHUB_USER}/${ROLL}-food101"
APP_PORT="${APP_PORT:-8000}"
APP_URL="${APP_URL:-http://localhost:${APP_PORT}}"
BUILD_NUMBER="${BUILD_NUMBER:-0}"
KERNEL_TIMEOUT_MIN=40
WAIT_DS="${WAIT_DS:-20}"; WAIT_NEW_RUN="${WAIT_NEW_RUN:-60}"; WAIT_POLL="${WAIT_POLL:-30}"   # seconds (overridable for dry runs)

case "${KAGGLE_KEY:-}" in KGAT_*) export KAGGLE_API_TOKEN="$KAGGLE_KEY" ;; esac

# ---- Kaggle CLI (>= 2.x, needed for --accelerator) in a private venv, installed once ----------
VENV="${JENKINS_HOME:-$HOME}/kaggle-venv"
if [ ! -x "$VENV/bin/kaggle" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q "kaggle>=2.2"
fi
export PATH="$VENV/bin:$PATH"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || { echo "need Python >= 3.11 (use Ubuntu 24.04)"; exit 1; }
kaggle --version

wait_dataset_ready() {                     # $1 = owner/slug ; waits until kaggle datasets status says ready
  local slug="$1" st
  sleep "$WAIT_DS"
  for _ in $(seq 1 60); do
    st="$(kaggle datasets status "$slug" 2>&1 || true)"
    echo "  dataset $slug: $st"
    if echo "$st" | grep -qi "ready"; then return 0; fi
    if echo "$st" | grep -qiE "error|fail"; then echo "dataset processing failed"; return 1; fi
    sleep "$WAIT_DS"
  done
  echo "timeout waiting for dataset $slug"; return 1
}

# ---- (1) which batch file did the latest commit add or change? --------------------------------
echo "=== (1) look for a batch file in the latest commit"
if git rev-parse -q --verify HEAD~1 >/dev/null; then BASE=HEAD~1; else BASE="$(git hash-object -t tree /dev/null)"; fi
CHANGED="$(git diff --name-only --diff-filter=AM "$BASE" HEAD -- data/ | grep -E '^data/.+\.csv$' || true)"
if [ -z "$CHANGED" ]; then
  echo "No batch file added or changed in the latest commit - nothing to do."
  exit 0
fi
echo "batch file(s): $CHANGED"
BATCH_NAME="$(basename "$(echo "$CHANGED" | sort | tail -n 1)" .csv)"

rm -rf stage out ckpt_stage && mkdir -p stage out ckpt_stage
for f in $CHANGED; do cp "$f" stage/; done
cat > stage/dataset-metadata.json <<JSON
{"title": "pdc-a2-${ROLL}-batch", "id": "${BATCH_SLUG}", "licenses": [{"name": "CC0-1.0"}]}
JSON
echo "=== uploading $BATCH_NAME to Kaggle dataset $BATCH_SLUG"
kaggle datasets version -p stage -m "build ${BUILD_NUMBER}: ${BATCH_NAME}" --dir-mode skip
wait_dataset_ready "$BATCH_SLUG"

# ---- (2) retrain on Kaggle GPU T4 x2 ------------------------------------------------------------
echo "=== (2) start training kernel $KERNEL_SLUG on T4 x2"
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# ---- (3) poll until the run finishes (40 min timeout) -------------------------------------------
echo "=== (3) waiting for the kernel (max ${KERNEL_TIMEOUT_MIN} min)"
sleep "$WAIT_NEW_RUN"                      # let the new version register before reading its status
DEADLINE=$(( $(date +%s) + KERNEL_TIMEOUT_MIN * 60 ))
while :; do
  ST="$(kaggle kernels status "$KERNEL_SLUG" 2>&1 || true)"
  echo "$(date +%H:%M:%S)  $ST"
  LOW="$(echo "$ST" | tr 'A-Z' 'a-z')"
  case "$LOW" in
    *complete*) break ;;
    *error*|*cancel*|*fail*) echo "Kaggle kernel did not finish successfully"; exit 1 ;;
  esac
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then echo "Kaggle kernel timed out after ${KERNEL_TIMEOUT_MIN} min"; exit 1; fi
  sleep "$WAIT_POLL"
done

# ---- (4) download model.pt + metrics.json ---------------------------------------------------------
echo "=== (4) download kernel output"
kaggle kernels output "$KERNEL_SLUG" -p out
ls -l out
[ -s out/model.pt ] && [ -s out/metrics.json ] || { echo "model.pt / metrics.json missing in kernel output"; exit 1; }
cat out/metrics.json; echo
[ -s out/train_log.json ] && python3 -c "
import json
t = json.load(open('out/train_log.json'))
print('TRAIN SUMMARY: mode=%s  kaggle_run_minutes=%s  epochs=%d  gpus_used=%s' % (t['mode'], t['run_minutes'], len(t['epochs']), sorted({e['gpus'] for e in t['epochs']})))
" || true
GOT_BATCH="$(python3 -c "import json;print(json.load(open('out/metrics.json'))['trained_on_batch'])")"
[ "$GOT_BATCH" = "$BATCH_NAME" ] || { echo "kernel output is for batch '$GOT_BATCH', expected '$BATCH_NAME' (stale run?)"; exit 1; }
NEW_ACC="$(python3 -c "import json;print(json.load(open('out/metrics.json'))['accuracy'])")"

# ---- gate: compare with the accuracy of the running app ----------------------------------------
echo "=== gate: new accuracy vs. running app ($APP_URL/accuracy)"
OLD_ACC="$(curl -sf --max-time 15 "$APP_URL/accuracy" | python3 -c "import sys,json;print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)"
case "$OLD_ACC" in ''|*[!0-9.eE+-]*) OLD_ACC=0 ;; esac
echo "running app accuracy: $OLD_ACC    new model accuracy: $NEW_ACC"

if ! python3 -c "import sys; sys.exit(0 if float('$NEW_ACC') > float('$OLD_ACC') else 1)"; then
  echo "model rejected"
  exit 0
fi

# ---- better: publish checkpoint, build + push image, replace container -----------------------------
echo "=== new model is better: publishing"
python3 - "$BUILD_NUMBER" <<'PY'
import json, sys
m = json.load(open("out/metrics.json"))
m["model_version"] = f"build-{sys.argv[1]}"
json.dump(m, open("out/metrics.json", "w"), indent=2)
PY
cp out/model.pt out/metrics.json .          # build context for the Dockerfile

cp out/model.pt ckpt_stage/
cat > ckpt_stage/dataset-metadata.json <<JSON
{"title": "pdc-a2-${ROLL}-ckpt", "id": "${CKPT_SLUG}", "licenses": [{"name": "CC0-1.0"}]}
JSON
echo "=== upload model.pt as new version of $CKPT_SLUG"
kaggle datasets version -p ckpt_stage -m "build ${BUILD_NUMBER}: ${BATCH_NAME} acc ${NEW_ACC}" --dir-mode skip
wait_dataset_ready "$CKPT_SLUG"

echo "=== docker build / push $IMAGE"
docker build -t "$IMAGE:latest" -t "$IMAGE:build-${BUILD_NUMBER}" .
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push "$IMAGE:latest"
docker push "$IMAGE:build-${BUILD_NUMBER}"
docker logout >/dev/null 2>&1 || true

echo "=== replace the running container"
docker rm -f food101 >/dev/null 2>&1 || true
docker run -d --name food101 --restart always -p "${APP_PORT}:8000" "$IMAGE:latest"
for _ in $(seq 1 60); do
  if curl -sf --max-time 5 "$APP_URL/accuracy" >/dev/null; then OK=1; break; fi
  sleep 5
done
[ "${OK:-0}" = 1 ] || { echo "new container did not come up"; docker logs food101 | tail -n 30; exit 1; }
curl -s "$APP_URL/accuracy"; echo
docker image prune -f >/dev/null 2>&1 || true
echo "model deployed"
