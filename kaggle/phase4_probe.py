# Phase 4 PROBE: paste this whole file into ONE cell of a new Kaggle notebook and run it.
# Settings: Accelerator = None (CPU only, uses no GPU quota), Internet = ON.
# Read-only: streams ~200 MB per URL into memory for the speed test (discarded); writes only /tmp/probe.
#
# Prints: NEMAR nm000232 manifest.json schema; exact paths/sizes for sub-01 and sub-02; the file types under
# sub-01/ses-01/eeg/; download speed (HTTPS and S3); the image's Python/torch/CUDA/numpy/scipy/pandas versions;
# and the torch_geometric/mne versions pip would resolve (dry run, nothing installed).
# The NEMAR URLs below are unverified; the probe reports which ones work.
import json, os, re, subprocess, sys, time, platform, urllib.request, urllib.parse
from collections import Counter
from importlib import metadata

BASE = "https://data.nemar.org/nm000232/v1.1.1"
S3 = "https://nemar.s3.amazonaws.com"; S3_PREFIX = "nm000232/"
SUBS = ["sub-01", "sub-02"]
NEEDED = re.compile(r"(^|/)(sub-\d+)/ses-\d+/eeg/[^/]*_task-(train|test)[^/]*_(events\.tsv|eeg\.bdf)$")
SPEED_BYTES = 200 * 2**20
os.makedirs("/tmp/probe", exist_ok=True)

def hdr(t): print(f"\n{'=' * 25} {t} {'=' * 25}")
def get(url, rng=None, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "phase4-probe"})
    if rng: req.add_header("Range", rng)
    return urllib.request.urlopen(req, timeout=timeout)

# ---------------------------------------------------------------- environment
hdr("environment")
print("python", sys.version.split()[0], "|", platform.platform(), "| CPUs", os.cpu_count())
print("KAGGLE_KERNEL_RUN_TYPE =", os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
for p in ["torch", "numpy", "scipy", "pandas", "PyYAML", "mne", "torch_geometric", "boto3", "awscli"]:
    try: print(f"  {p:16s} {metadata.version(p)}")
    except metadata.PackageNotFoundError: print(f"  {p:16s} NOT INSTALLED")
try:
    import torch
    print(f"  torch.version.cuda={torch.version.cuda} cudnn={torch.backends.cudnn.version()} "
          f"cuda_available={torch.cuda.is_available()} (False expected on a CPU session)")
except Exception as e: print("  torch import failed:", e)
subprocess.run("free -g; df -h / /tmp /kaggle/working 2>/dev/null", shell=True)

# ---------------------------------------------------------------- manifest
hdr("NEMAR manifest.json")
man = None
try:
    t0 = time.time(); raw = get(f"{BASE}/manifest.json", timeout=600).read()
    print(f"{BASE}/manifest.json: {len(raw) / 2**20:.2f} MB in {time.time() - t0:.1f}s")
    man = json.loads(raw)
except Exception as e: print("manifest.json NOT reachable:", repr(e))

def schema(x, d=0):
    pad = "  " * d
    if isinstance(x, dict):
        print(f"{pad}dict[{len(x)}] keys={list(x)[:15]}")
        if d < 6:
            for k in list(x)[:2]:
                print(f"{pad}  [{k!r}]:"); schema(x[k], d + 2)
    elif isinstance(x, list):
        print(f"{pad}list[{len(x)}]")
        if x and d < 6: schema(x[0], d + 1)
    else: print(f"{pad}{type(x).__name__}: {str(x)[:120]!r}")

PK = ("path", "key", "name", "file", "filename", "relpath", "relative_path", "url")
SK = ("size", "bytes", "length", "filesize", "size_bytes", "content_length")
def walk(x, out):
    """Collect {path: (size, record)} from any nesting (records with path+size keys, or {path: size|record})."""
    if isinstance(x, dict):
        p = next((x[k] for k in PK if isinstance(x.get(k), str)), None)
        s = next((x[k] for k in SK if isinstance(x.get(k), (int, float))), None)
        if p and "/" in p: out.setdefault(p, (s, x))
        for k, v in x.items():
            if "/" in str(k) and isinstance(v, (int, float)): out.setdefault(k, (v, {}))
            elif "/" in str(k) and isinstance(v, dict):
                out.setdefault(k, (next((v[kk] for kk in SK if isinstance(v.get(kk), (int, float))), None), v))
            elif isinstance(v, (dict, list)): walk(v, out)
    elif isinstance(x, list):
        for v in x: walk(v, out)

files = {}
if man is not None:
    schema(man); walk(man, files)
    print(f"\n{len(files)} file entries parsed from manifest")
    if files:
        k0 = next(iter(files)); print("example record:", json.dumps(files[k0][1], default=str)[:600])

# ---------------------------------------------------------------- S3 fallback listing
if not files:
    hdr("fallback: anonymous S3 listing")
    for sub in SUBS + ["stimuli/stimuli.tsv"]:
        prefix, token = S3_PREFIX + sub, None
        while True:
            url = f"{S3}/?list-type=2&prefix={urllib.parse.quote(prefix)}" + \
                  (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
            try: xml = get(url).read().decode()
            except Exception as e: print("S3 listing failed:", url, repr(e)); break
            for key, size in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", xml, re.S):
                files[key] = (int(size), {"source": "s3"})
            m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", xml)
            if not m: break
            token = m.group(1)
    print(f"{len(files)} keys listed from S3")

# ---------------------------------------------------------------- paths and sizes
hdr("paths and sizes for sub-01 / sub-02 (* = needed by build_epochs)")
gb = lambda b: f"{(b or 0) / 2**30:8.3f} GB"
for sub in SUBS:
    rows = sorted((p, s) for p, (s, _) in files.items() if f"{sub}/" in p)
    need = [(p, s) for p, s in rows if NEEDED.search(p)]
    print(f"\n--- {sub}: {len(rows)} files, total {gb(sum(s or 0 for _, s in rows))}; "
          f"needed {len(need)} files, {gb(sum(s or 0 for _, s in need))}")
    for p, s in rows:
        if NEEDED.search(p) or p.endswith((".json", ".tsv")): print(f"  {'*' if NEEDED.search(p) else ' '} {gb(s)}  {p}")
stim = [(p, s) for p, (s, _) in files.items() if p.endswith("stimuli/stimuli.tsv")]
print("\nstimuli.tsv:", stim or "NOT FOUND")

hdr("file types under sub-01/ses-01/eeg/")
eeg_files = [p for p in files if "sub-01/ses-01/eeg/" in p]
ext = Counter(re.search(r"(\.[^./]+)$", p).group(1) if re.search(r"(\.[^./]+)$", p) else "(none)" for p in eeg_files)
bids_suffix = Counter(re.search(r"_([^_/]+)$", p).group(1) if re.search(r"_([^_/]+)$", p) else p.rsplit("/", 1)[-1]
                      for p in eeg_files)
print(f"{len(eeg_files)} files")
print("  extensions:      ", dict(sorted(ext.items())))
print("  BIDS suffixes:   ", dict(sorted(bids_suffix.items())))

# ---------------------------------------------------------------- download speed
hdr("download speed (first 200 MB of the largest needed sub-01 BDF, discarded)")
def candidate_urls(p):
    if p.startswith("http"): return [p]
    m = re.search(r"((?:sourcedata/)?sub-\d+/.*)$", p)
    rel = m.group(1) if m else p.lstrip("/")
    return [f"{BASE}/{rel}", f"{S3}/{S3_PREFIX}{rel}"]

bdfs = sorted(((s or 0, p) for p, (s, _) in files.items() if "sub-01/" in p and p.endswith("_eeg.bdf")), reverse=True)
if bdfs:
    for url in candidate_urls(bdfs[0][1]):
        try:
            t0 = time.time(); r = get(url, rng=f"bytes=0-{SPEED_BYTES - 1}"); n = 0
            while chunk := r.read(8 << 20): n += len(chunk)
            dt = time.time() - t0
            print(f"  {url}\n    HTTP {r.status}, Accept-Ranges={r.headers.get('Accept-Ranges')}, "
                  f"{n / 2**20:.0f} MB in {dt:.1f}s = {n / 2**20 / dt:.1f} MB/s "
                  f"-> ~{24 * 1024 / (n / 2**20 / dt) / 60:.1f} min for 24 GB")
        except Exception as e: print(f"  {url}: FAILED {e!r}")
else: print("no sub-01 BDF found in the listing")

# ---------------------------------------------------------------- pip resolution
hdr("pip resolution (dry run, nothing installed)")
r = subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--quiet", "--report", "/tmp/probe/pip_report.json",
                    "torch_geometric", "mne"], capture_output=True, text=True)
print("pip exit code", r.returncode, r.stderr[-1500:])
try:
    rep = json.load(open("/tmp/probe/pip_report.json"))
    inst = {i["metadata"]["name"].lower(): i["metadata"]["version"] for i in rep.get("install", [])}
    print("would install:", inst or "nothing")
    for p in ("torch_geometric", "mne"):
        v = inst.get(p) or inst.get(p.replace("_", "-"))
        if v: print(f"  {p}: {v}")
        else:
            try: print(f"  {p}: already satisfied by {metadata.version(p)}")
            except metadata.PackageNotFoundError: print(f"  {p}: NOT resolved")
    for p in ("torch", "numpy", "scipy", "pandas"):
        if p in inst: print(f"  WARNING: resolving would change preinstalled {p} -> {inst[p]}")
except Exception as e: print("could not read pip report:", e)
subprocess.run([sys.executable, "-m", "pip", "index", "versions", "torch_geometric"])
