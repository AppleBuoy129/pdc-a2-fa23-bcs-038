"""Build the submission report  FA23-BCS-038.pdf  (<= 6 pages) from real files.

Inputs (put them in report/):
  screenshots/*.png          your screenshots; the file-name prefix decides the section:
                               arch_*  -> Architecture      jenkins_* -> Jenkins     docker_* -> Dockerfile
                               console_* -> Console log     speedup_* -> Speedup
  console.log                the Jenkins "Console Output" of ONE complete build (copy/paste it into this file)
  first_run_train_log.json   train_log.json of the first Kaggle run   (kaggle kernels output ...)
  retrain_train_log.json     train_log.json of a retrain run  (optional - else taken from console.log)
Run:   python report/build_report.py            ->  report/FA23-BCS-038.pdf
"""
import json, os, re, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
REP = Path(os.environ.get("REPORT_DIR", ROOT / "report"))
SHOTS = REP / "screenshots"
OUT = REP / "FA23-BCS-038.pdf"
ROLL, NAME = "FA23-BCS-038", "JAMIL AHMAD"

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=13, spaceBefore=6, spaceAfter=3)
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.2, leading=10)
CAP = ParagraphStyle("C", parent=BODY, fontSize=6.8, leading=8, textColor=colors.HexColor("#444444"))
CODE = ParagraphStyle("code", fontName="Courier", fontSize=5.3, leading=6.1)


def code(path_or_text, max_lines=None, title=None):
    t = path_or_text.read_text(encoding="utf8") if isinstance(path_or_text, Path) else path_or_text
    lines = t.rstrip().splitlines()
    if max_lines and len(lines) > max_lines:
        lines = lines[: max_lines // 2] + ["  [ ... lines omitted ... ]"] + lines[-(max_lines // 2):]
    out = []
    if title:
        out.append(Paragraph(f"<b>{title}</b>", BODY))
    out.append(Preformatted("\n".join(l[:190] for l in lines), CODE))
    return out


def architecture_png(path):
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 43); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.2)

    def arrow(x1, y1, x2, y2, label=None, dy=1.2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#222"))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", fontsize=6.4, color="#a00")

    box(1, 31, 15, 9, "Grader / me\ngit push\ndata/batch_01.csv", "#fde9c9")
    box(22, 31, 14, 9, "GitHub repo\npdc-a2-fa23-bcs-038", "#e3e3e3")
    box(42, 28, 27, 14, "Jenkins (EC2, Freestyle job)\nbuild.sh: 1 git diff data/\n2 kaggle datasets version\n3 kernels push / status / output\n4 gate  5 docker build+push+run", "#cfe8ff")
    box(76, 33, 22, 8, "Kaggle datasets (private)\nbatch  |  checkpoint (model.pt)", "#dff5d8")
    box(76, 19, 22, 11, "Kaggle kernel train.py\nGPU T4 x 2\nreads Food-101 (public)\nretrain 5 ep -> model.pt,\nmetrics.json", "#dff5d8")
    box(42, 8, 27, 11, "Gate: new accuracy >\ncurl $APP_URL/accuracy ?\nyes -> deploy\nno  -> \"model rejected\"", "#fff2b3")
    box(76, 3, 22, 8, "Docker Hub (public)\nfa23-bcs-038-food101\n:latest  :build-N", "#e6dcf7")
    box(42, -3.5, 27, 8, "EC2 container  food101\nFastAPI :8000\n/accuracy  /predict", "#ffd9d9")
    box(1, 8, 22, 11, "Part I (once): Kaggle T4x2\nfirst training 20 ep,\n1-GPU vs 2-GPU epoch\n-> first model.pt", "#dff5d8")
    arrow(16, 35.5, 22, 35.5); arrow(36, 35.5, 42, 35.5, "webhook")
    arrow(69, 38, 76, 38, "upload csv"); arrow(69, 31, 76, 26, "push kernel")
    arrow(87, 19, 87, 30, None); arrow(76, 21, 69, 15, "model.pt")
    arrow(69, 12, 76, 8, "yes: push"); arrow(55.5, 8, 55.5, 4.5, "yes: run")
    arrow(23, 13.5, 42, 13.5, "first model\ndeployed once", dy=1.0)
    ax.set_ylim(-5, 43)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def clean_console(text, limit=92):
    out, last = [], None
    for l in text.splitlines():
        l = l.rstrip()
        if "%|" in l or not l.strip():
            continue
        key = re.sub(r"\d\d:\d\d:\d\d", "", l)
        if "KernelWorkerStatus" in l and key == last:
            continue
        last = key
        out.append(l)
    if len(out) > limit:
        out = out[: limit // 2] + ["[ ... console output shortened ... ]"] + out[-(limit // 2):]
    return "\n".join(out)


def fig_grid(paths, width=8.7 * cm, height=5.0 * cm):
    cells = []
    for p in paths:
        from PIL import Image as PI
        w, h = PI.open(p).size
        k = min(width / w, height / h)
        cap = re.sub(r"^\w+?_\d*_?", "", p.stem).replace("_", " ")
        cells.append([Image(str(p), w * k, h * k), Paragraph(f"Fig: {cap}", CAP)])
    rows = []
    for i in range(0, len(cells), 2):
        pair = cells[i:i + 2]
        rows.append([c[0] for c in pair] + [""] * (2 - len(pair)))
        rows.append([c[1] for c in pair] + [""] * (2 - len(pair)))
    t = Table(rows, colWidths=[9.0 * cm, 9.0 * cm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1), ("TOPPADDING", (0, 0), (-1, -1), 1)]))
    return t


def main():
    shots = sorted(SHOTS.glob("*.png"))
    by = lambda pre: [p for p in shots if p.name.startswith(pre)]
    used = set()

    def take(*pres):
        r = [p for pre in pres for p in by(pre)]
        used.update(r)
        return r

    story = [Paragraph(f"<b>PDC Assignment 2 – Food-101 multi-GPU training and Jenkins retraining</b> &nbsp; {ROLL} · {NAME}", BODY),
             Paragraph("Model: ImageNet ResNet-50 fine-tuned on Kaggle (T4 x2, PyTorch DataParallel); served with FastAPI in Docker on AWS EC2; "
                       "Jenkins Freestyle job retrains on Kaggle whenever <font face='Courier'>data/batch_XX.csv</font> is pushed.", BODY)]

    # ---- Architecture
    story.append(Paragraph("Architecture", H1))
    png = REP / "architecture.png"
    architecture_png(png)
    story.append(Image(str(png), 18 * cm, 18 * cm * 0.50))
    story.append(Paragraph(
        "A push that adds/changes <font face='Courier'>data/*.csv</font> triggers Jenkins through the GitHub webhook. Jenkins uploads the csv as a new version of a private Kaggle "
        "dataset, starts <font face='Courier'>kaggle/train.py</font> on a T4 x2 kernel, polls it, downloads <font face='Courier'>model.pt</font> + <font face='Courier'>metrics.json</font> "
        "and compares the new accuracy with <font face='Courier'>/accuracy</font> of the running container. Only a better model is stored as a new checkpoint version, "
        "built into the image (<font face='Courier'>:latest</font> and <font face='Courier'>:build-N</font>), pushed to Docker Hub and started with "
        "<font face='Courier'>--restart always</font>; otherwise nothing changes and the log says 'model rejected'.", BODY))
    arch_shots = take("arch_")
    if arch_shots:
        story.append(fig_grid(arch_shots))

    # ---- Jenkins
    story.append(Paragraph("Jenkins", H1))
    story.append(Paragraph("Freestyle project: SCM = GitHub repo, trigger = <i>GitHub hook trigger for GITScm polling</i> (webhook "
                           "<font face='Courier'>http://&lt;jenkins-ip&gt;:8080/github-webhook/</font>), Kaggle and Docker Hub secrets in Jenkins Credentials "
                           "(bound as environment variables), one <i>Execute shell</i> step: <font face='Courier'>bash jenkins/build.sh</font>. "
                           "Anonymous read access is enabled.", BODY))
    js = take("jenkins_")
    if js:
        story.append(fig_grid(js))
    story += code(ROOT / "jenkins/build.sh", title="Execute shell script (jenkins/build.sh)")

    # ---- Dockerfile
    story.append(Paragraph("Dockerfile", H1))
    story += code(ROOT / "Dockerfile", title="Dockerfile")
    story += code(ROOT / "kaggle/kernel-metadata.json", title="kaggle/kernel-metadata.json (run with: kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4)")
    ds = take("docker_")
    if ds:
        story.append(fig_grid(ds))

    # ---- Console log
    story.append(Paragraph("Console log", H1))
    console = REP / "console.log"
    ctext = console.read_text(encoding="utf8", errors="replace") if console.exists() else "(put the Jenkins console output of one complete build into report/console.log)"
    story += code(clean_console(ctext), title="Console output of one complete build (progress bars removed, repeated status lines collapsed)")
    cs = take("console_")
    if cs:
        story.append(fig_grid(cs))

    # ---- Speedup
    story.append(Paragraph("Speedup", H1))
    rows = [["Measurement", "Value"]]
    first = REP / "first_run_train_log.json"
    re_t = REP / "retrain_train_log.json"
    f = json.loads(first.read_text()) if first.exists() else None
    r = json.loads(re_t.read_text()) if re_t.exists() else None
    if f:
        sp = f.get("speedup", {})
        rows += [["First training on Kaggle (T4 x2, 20 epochs, all 70,700 train images, incl. data caching + test eval)", f"{f['run_minutes']} min  (metrics: train_minutes={f['metrics']['train_minutes']})"],
                 ["Top-1 accuracy of the first model on test.txt (20,200 images)", f"{f['metrics']['accuracy']:.4f}"],
                 ["Epoch time on 1 T4 (batch 128)", f"{sp.get('epoch_seconds_1gpu', '?')} s"],
                 ["Epoch time on 2 T4 (DataParallel, batch 128)", f"{sp.get('epoch_seconds_2gpu', '?')} s"],
                 ["Speedup 2 GPUs vs 1 GPU", f"x{sp.get('speedup', '?')}"]]
    m = None
    if r:
        rows += [["Retrain on Kaggle (new batch + 30,000 train images, 5 epochs, incl. test evaluation)", f"{r['run_minutes']} min"],
                 ["Accuracy after retrain", f"{r['metrics']['accuracy']:.4f}"]]
    else:
        m = re.search(r"kaggle_run_minutes=([\d.]+)", ctext)
        if m:
            rows.append(["Retrain on Kaggle (from the Jenkins console, 5 epochs, incl. test evaluation)", f"{m.group(1)} min"])
    if len(rows) == 1:
        rows.append(["(add report/first_run_train_log.json and retrain_train_log.json)", ""])
    t = Table([[Paragraph(str(a), BODY), Paragraph(str(b), BODY)] for a, b in rows], colWidths=[13 * cm, 5 * cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8"))]))
    story.append(t)
    story.append(Paragraph("Why 2 GPUs scale: every image is decoded once into a uint8 RAM cache and the augmentation runs on the GPU, so epochs are GPU-bound "
                           "(a first attempt with CPU data loading was CPU-bound and 2 GPUs were slower than 1).", BODY))
    sp_shots = take("speedup_")
    if sp_shots:
        story.append(fig_grid(sp_shots))
    rest = [p for p in shots if p not in used]
    if rest:
        story.append(fig_grid(rest))

    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.2 * cm, bottomMargin=1.2 * cm,
                      title=f"{ROLL} PDC Assignment 2", author=NAME).build(story)
    from pypdf import PdfReader
    n = len(PdfReader(str(OUT)).pages)
    print(f"wrote {OUT}  pages={n}  screenshots={len(shots)}")
    if n > 6:
        print("WARNING: more than 6 pages - shorten console.log or use fewer/smaller screenshots")
    if len(shots) < 8:
        print(f"WARNING: only {len(shots)} screenshots, the assignment needs at least 8")


if __name__ == "__main__":
    main()
