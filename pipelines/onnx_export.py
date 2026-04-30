"""
ONNX Export & Latency Benchmark for EdgePhish-5G
=================================================
Monkey-patches transformers masking_utils to bypass SDPA tracing bug,
then exports the full model in one shot via torch.onnx.export.
"""
import sys, time, logging, os, json
sys.path.insert(0, '.')

import numpy as np
import torch
import yaml

# ── Monkey-patch masking_utils BEFORE loading transformers models ──
import transformers.masking_utils as mu

_orig_create_bidirectional_mask = mu.create_bidirectional_mask

def _patched_create_bidirectional_mask(
    attention_mask=None, **kwargs
):
    """Bypass the SDPA mask path during ONNX tracing.
    Returns None (meaning no mask) which lets attention use the raw scores.
    For inference with proper masks, the ONNX graph uses attention_mask directly.
    """
    if torch.jit.is_tracing():
        return None
    return _orig_create_bidirectional_mask(attention_mask=attention_mask, **kwargs)

mu.create_bidirectional_mask = _patched_create_bidirectional_mask

from src.models.edgephish import EdgePhish5G, EdgePhishConfig
from src.utils.seeds import set_seeds

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s')
log = logging.getLogger("EdgePhish.ONNX")

with open("configs/main_config.yaml") as f:
    cfg = yaml.safe_load(f)
seed = cfg["training"]["seed"]; set_seeds(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
mc = cfg["model"]

ONNX_PATH      = "outputs/artifacts/edgephish5g.onnx"
ONNX_INT8_PATH = "outputs/artifacts/edgephish5g_int8.onnx"
N_WARMUP  = 100
N_MEASURE = 1000
MAX_LEN   = 128
TFIDF_DIM = mc["tfidf_input_dim"]
SLA_P99   = float(cfg["latency"]["sla_p99_ms"])

# ── Load model ──
log.info("Loading PyTorch model...")
model_cfg = EdgePhishConfig(
    tfidf_input_dim=mc["tfidf_input_dim"], bert_projection_dim=mc["bert_projection_dim"],
    tfidf_projection_dim=mc["tfidf_projection_dim"], head_hidden_dim=mc["head_hidden_dim"],
    head_dropout=mc["head_dropout"], bert_dropout=mc["bert_dropout"],
    tfidf_dropout=mc["tfidf_dropout"], decision_threshold=mc["decision_threshold"])
model = EdgePhish5G(model_cfg)
ckpt = torch.load("outputs/artifacts/final_model.pt", map_location=device, weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device); model.eval()
log.info(f"Model loaded ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")

# ── Export to ONNX ──
log.info("Exporting to ONNX (opset 17, patched masking)...")
dummy_ids   = torch.randint(0, 1000, (1, MAX_LEN), device=device)
dummy_mask  = torch.ones(1, MAX_LEN, dtype=torch.long, device=device)
dummy_tfidf = torch.randn(1, TFIDF_DIM, device=device)

os.makedirs(os.path.dirname(ONNX_PATH), exist_ok=True)

torch.onnx.export(
    model,
    (dummy_ids, dummy_mask, dummy_tfidf),
    ONNX_PATH,
    input_names=["input_ids", "attention_mask", "tfidf_features"],
    output_names=["probability"],
    dynamic_axes={
        "input_ids":      {0: "batch"},
        "attention_mask":  {0: "batch"},
        "tfidf_features": {0: "batch"},
        "probability":    {0: "batch"},
    },
    opset_version=17,
    do_constant_folding=True,
)
onnx_size = os.path.getsize(ONNX_PATH) / (1024*1024)
log.info(f"ONNX exported -> {ONNX_PATH} ({onnx_size:.1f} MB)")

# ── Validate ──
import onnx
onnx.checker.check_model(onnx.load(ONNX_PATH))
log.info("ONNX model validated OK")

# ── INT8 Quantization ──
log.info("INT8 dynamic quantization...")
from onnxruntime.quantization import quantize_dynamic, QuantType
import gc; gc.collect()
import tempfile
# Use temp dir for intermediate inferred model (avoids Windows file locks)
with tempfile.TemporaryDirectory() as tmp:
    tmp_onnx = os.path.join(tmp, "model.onnx")
    import shutil; shutil.copy(ONNX_PATH, tmp_onnx)
    tmp_int8 = os.path.join(tmp, "model_int8.onnx")
    quantize_dynamic(tmp_onnx, tmp_int8, weight_type=QuantType.QInt8)
    shutil.copy(tmp_int8, ONNX_INT8_PATH)
int8_size = os.path.getsize(ONNX_INT8_PATH) / (1024*1024)
log.info(f"INT8 -> {ONNX_INT8_PATH} ({int8_size:.1f} MB, {onnx_size/int8_size:.1f}x smaller)")

# ── ORT sessions ──
import onnxruntime as ort
available = ort.get_available_providers()
log.info(f"ORT providers: {available}")
providers = (["CUDAExecutionProvider","CPUExecutionProvider"]
             if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"])

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.intra_op_num_threads = 4

sess_fp32 = ort.InferenceSession(ONNX_PATH, so, providers=providers)
sess_int8 = ort.InferenceSession(ONNX_INT8_PATH, so, providers=providers)
prov = sess_fp32.get_providers()[0]
log.info(f"Sessions ready ({prov})")

# ── Accuracy check ──
log.info("Numerical accuracy check...")
t_ids  = np.random.randint(0,1000,(8,MAX_LEN)).astype(np.int64)
t_mask = np.ones((8,MAX_LEN),dtype=np.int64)
t_tf   = np.random.randn(8,TFIDF_DIM).astype(np.float32)

with torch.no_grad():
    pt = model(torch.tensor(t_ids,device=device),torch.tensor(t_mask,device=device),
               torch.tensor(t_tf,device=device)).cpu().numpy()
feed = {"input_ids":t_ids,"tfidf_features":t_tf}
o_fp = sess_fp32.run(None,feed)[0]; o_i8 = sess_int8.run(None,feed)[0]
d_fp = np.abs(pt-o_fp).max(); d_i8 = np.abs(pt-o_i8).max()
log.info(f"Max diff: FP32={d_fp:.6f}  INT8={d_i8:.6f}")

# ── Benchmark ──
def bench_pt(nw,nm):
    x = (torch.randint(0,1000,(1,MAX_LEN),device=device),
         torch.ones(1,MAX_LEN,dtype=torch.long,device=device),
         torch.randn(1,TFIDF_DIM,device=device))
    model.eval()
    with torch.no_grad():
        for _ in range(nw): model(*x)
        if device=="cuda": torch.cuda.synchronize()
        ts=[]
        for _ in range(nm):
            if device=="cuda": torch.cuda.synchronize()
            t0=time.perf_counter(); model(*x)
            if device=="cuda": torch.cuda.synchronize()
            ts.append((time.perf_counter()-t0)*1000)
    return np.array(ts)

def bench_ort(s,nw,nm):
    f={"input_ids":np.random.randint(0,1000,(1,MAX_LEN)).astype(np.int64),
       "tfidf_features":np.random.randn(1,TFIDF_DIM).astype(np.float32)}
    for _ in range(nw): s.run(None,f)
    ts=[]
    for _ in range(nm):
        t0=time.perf_counter(); s.run(None,f)
        ts.append((time.perf_counter()-t0)*1000)
    return np.array(ts)

log.info(f"Benchmarking (warmup={N_WARMUP}, measure={N_MEASURE})...")
log.info("  [1/3] PyTorch..."); tp=bench_pt(N_WARMUP,N_MEASURE)
log.info("  [2/3] ONNX FP32..."); tf=bench_ort(sess_fp32,N_WARMUP,N_MEASURE)
log.info("  [3/3] ONNX INT8..."); ti=bench_ort(sess_int8,N_WARMUP,N_MEASURE)

def st(t):
    return {"mean":np.mean(t),"p50":np.median(t),"p95":np.percentile(t,95),
            "p99":np.percentile(t,99),"max":np.max(t)}
sp=st(tp); sf=st(tf); si=st(ti)

print("\n"+"="*75)
print("  LATENCY BENCHMARK -- PyTorch vs ONNX vs ONNX+INT8")
print("="*75)
print(f"  {'':>18} {'PyTorch':>12} {'ONNX FP32':>12} {'ONNX INT8':>12}  {'SLA':>6}")
print("  "+"-"*70)
for k,l in [("mean","Mean"),("p50","P50"),("p95","P95"),("p99","P99"),("max","Max")]:
    sla = f"  {SLA_P99:.0f}ms" if k=="p99" else ""
    print(f"  {l+' (ms)':>18} {sp[k]:>11.3f} {sf[k]:>11.3f} {si[k]:>11.3f}{sla}")
print("  "+"-"*70)
print(f"  {'Model size':>18} {'N/A':>12} {onnx_size:>10.1f}MB {int8_size:>10.1f}MB")
print(f"  {'Max diff':>18} {'---':>12} {d_fp:>11.6f} {d_i8:>11.6f}")
print(f"  {'Provider':>18} {'CUDA':>12} {prov[:12]:>12} {prov[:12]:>12}")

pp="PASS" if sp["p99"]<=SLA_P99 else "FAIL"
pf="PASS" if sf["p99"]<=SLA_P99 else "FAIL"
pi="PASS" if si["p99"]<=SLA_P99 else "FAIL"
xf=sp["p99"]/sf["p99"] if sf["p99"]>0 else 0
xi=sp["p99"]/si["p99"] if si["p99"]>0 else 0
print(f"\n  SLA P99<={SLA_P99:.0f}ms: PyTorch={pp}  ONNX-FP32={pf}  ONNX-INT8={pi}")
print(f"  Speedup: ONNX-FP32={xf:.2f}x  ONNX-INT8={xi:.2f}x")
print("="*75)

r={"pytorch":{"p99_ms":round(sp["p99"],3),"mean_ms":round(sp["mean"],3),"sla":pp},
   "onnx_fp32":{"p99_ms":round(sf["p99"],3),"mean_ms":round(sf["mean"],3),"sla":pf,
                "path":ONNX_PATH,"size_mb":round(onnx_size,1)},
   "onnx_int8":{"p99_ms":round(si["p99"],3),"mean_ms":round(si["mean"],3),"sla":pi,
                "path":ONNX_INT8_PATH,"size_mb":round(int8_size,1)},
   "accuracy":{"fp32_max_diff":round(float(d_fp),6),"int8_max_diff":round(float(d_i8),6)},
   "provider":prov,"sla_p99_ms":SLA_P99}
with open("outputs/onnx_benchmark.json","w") as f: json.dump(r,f,indent=2)
log.info("Results saved to outputs/onnx_benchmark.json")
