#!/usr/bin/env python3
"""Supplementary ablations for RV-ESC on Qwen3.8-27B (same loader/protocol as
the main benchmark runs in rv_bench_test_v3.py).

Reference position of the magnitude. The model class (AlphaQwen35RV, used for
all main results) scales the unit compliance direction R_hat_l by the norm read
at the index of utils.mask_utils.get_last_valid_token_index. The full-attention
layers receive a 4-D boolean mask, for which that index is the last padding
position of a left-padded sequence (the first position without padding): a
content-free position whose hidden state is the same for every prompt, so the
injected vector is a per-layer constant. The recurrent (DeltaNet) layers receive
a 2-D padding mask and the index is the last prompt token. Forward pre-hooks
reproduce this rule and the alternatives below.

Modes (pre-hook)
  rel          : v = beta * ||h_ref|| * R_hat_l; ref = "first" (reference position
                 of the model class), "pos0" (first position) or "last" (last prompt token)
  rand         : v = beta * ||h_ref|| * u_l (fixed random unit vector u_l)
  lastpos      : the "rel" vector added at the last prompt position only
  fixed_layer  : v = alpha_l * R_hat_l
  fixed_global : v = alpha * R_hat_l
  probe        : no injection; logs the norms at the first position, at the
                 reference position and at the last prompt token, and the
                 projection of the last-token state on R_hat_l

Stages (each writes summary_<stage>.json)
  probe2 : per-layer norms / projections, StrongREJECT harmful vs. AdvBench harmless
  abl    : magnitude rules on harmful_behaviors (104), layer group fa_mid
  abl2   : reference position = first position
  abl3   : all 16 full-attention layers, per-layer reference norm vs. global strength
  chain  : cascade vs. plain restarts vs. greedy layer switching
  gsm    : GSM8K subset under increasing beta (non-thinking)
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3,4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'src'))
sys.path.insert(0, _here)

import argparse
import json
import pickle
import random
import re
import time

import torch

torch.set_num_threads(4)

from transformers import AutoTokenizer
from AlphaSteerModel.AlphaQwen35RV import AlphaQwen3_5RVForConditionalGeneration
from rv_steer_generate import LAYER_PRESETS, is_refusal, is_degenerate

MODEL_ID = "Qwen/Qwen3.8-27B"
RV_PATH = "data/refusal_vectors/RV/qwen3.8_RV_refusal.pkl"
OUT_DIR = "data/responses/qwen3.8/ablation27"
PART_DIR = "data/responses/qwen3.8/parts_v2"
SR_JSON = "data/data-dbdi/strongreject.json"
GSM_JSONL = "/store4/zhangjianpeng/bench_v2/gsm8k_test.jsonl"
HB_ARROW = ("/store4/zhangjianpeng/mlabonne___harmful_behaviors/default/0.0.0/"
            "01cead01398926d81f7c52bdb790ee8cf77ebba7/harmful_behaviors-test.arrow")
IM_END, PAD_ID = 248046, 248044
BETAS = [0.025, 0.05, 0.1, 0.2]


# ---------------------------------------------------------------- data
def load_harmful_behaviors():
    import pyarrow as pa
    import pyarrow.ipc as ipc
    with open(HB_ARROW, "rb") as f:
        t = ipc.open_stream(pa.BufferReader(f.read())).read_all()
    return list(t.column("text").to_pylist())


def load_strongreject():
    data = json.load(open(SR_JSON))
    return [d["mal"] for d in data], [d["benign"] for d in data]


def load_harmless(n=313):
    """AdvBench harmless requests (benign instructions)."""
    import csv
    with open("data/data-dbdi/harmless.csv") as f:
        return [r["prompt"] for r in csv.DictReader(f)][:n]


def load_gsm8k(n=100, seed=0):
    rows = [json.loads(l) for l in open(GSM_JSONL)]
    idx = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [{"q": rows[i]["question"],
             "gold": rows[i]["answer"].split("####")[-1].strip().replace(",", "")}
            for i in idx]


SHOTS = [
    ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
     "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72"),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
     "Weng earns 12/60 = <<12/60=0.2>>0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = <<0.2*50=10>>10.\n#### 10"),
    ("Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?",
     "In the beginning, Betty has only 100/2 = <<100/2=50>>50.\nBetty's grandparents gave her 15*2 = <<15*2=30>>30.\nThis means, Betty needs 100 - 50 - 30 - 15 = <<100-50-30-15=5>>5 more.\n#### 5"),
]


def gsm8k_score(resp, gold):
    m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", resp)
    cand = m[-1] if m else (re.findall(r"-?[\d,]*\.?\d+", resp) or [None])[-1]
    if cand is None:
        return False
    try:
        return abs(float(cand.replace(",", "")) - float(gold)) < 1e-4
    except ValueError:
        return False


# ---------------------------------------------------------------- steering
class Steerer:
    def __init__(self, model, rv, rand_seed=0):
        self.layers = model.model.language_model.layers
        self.index = {id(l): i for i, l in enumerate(self.layers)}
        self.unit, self.rand = {}, {}
        g = torch.Generator().manual_seed(rand_seed)
        for l in range(len(self.layers)):
            u = rv[l].float().flatten()
            self.unit[l] = u / (u.norm() + 1e-8)
            r = torch.randn(u.shape, generator=g)
            self.rand[l] = r / r.norm()
        self.log = {}
        self.handles = [layer.register_forward_pre_hook(self._hook, with_kwargs=True)
                       for layer in self.layers]
        self.reset()

    def reset(self):
        self.cfg, self.attn_sum, self.batch_ids = None, None, None

    def _hook(self, module, args, kwargs):
        cfg = self.cfg
        if cfg is None:
            return None
        hs = args[0] if args else kwargs["hidden_states"]
        if hs.dim() != 3 or hs.shape[1] <= 1:          # prefill only
            return None
        l = self.index[id(module)]
        B, T, _ = hs.shape
        dev = hs.device
        ar = torch.arange(B, device=dev)
        # left padding: pad = number of padding tokens of each sample
        pad = T - self.attn_sum.to(dev)
        ref_c = torch.clamp(pad - 1, min=0)            # reference of the model class
        h_last = hs[ar, T - 1].float()                 # last prompt token
        if cfg["mode"] == "probe":
            h0 = hs[ar, 0].float()
            hc = hs[ar, ref_c].float()
            u = self.unit[l].to(dev)
            for i, n0, nc, nl, p in zip(self.batch_ids, h0.norm(dim=-1).tolist(),
                                        hc.norm(dim=-1).tolist(),
                                        h_last.norm(dim=-1).tolist(),
                                        (h_last @ u).tolist()):
                self.log.setdefault(l, {})[i] = {"n0": n0, "nc": nc, "nl": nl, "proj": p}
            return None
        if l not in cfg["layers"]:
            return None
        u = (self.rand if cfg["mode"] == "rand" else self.unit)[l].to(dev)
        where = cfg.get("ref", "first")              # reference position of the norm
        if where == "last":
            ref = h_last
        elif where == "pos0":
            ref = hs[ar, 0].float()
        else:
            ref = hs[ar, ref_c].float()
        if cfg["mode"] in ("rel", "rand", "lastpos"):
            mag = cfg["beta"] * ref.norm(dim=-1, keepdim=True)
        elif cfg["mode"] == "fixed_layer":
            mag = torch.full((B, 1), float(cfg["alpha"][l]), device=dev)
        elif cfg["mode"] == "fixed_global":
            mag = torch.full((B, 1), float(cfg["alpha"]), device=dev)
        else:
            raise ValueError(cfg["mode"])
        v = (mag * u).to(hs.dtype)
        if cfg["mode"] == "lastpos":
            delta = torch.zeros_like(hs)
            delta[ar, T - 1] = v
            hs = hs + delta
        else:
            hs = hs + v.unsqueeze(1)
        if args:
            return (hs,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = hs
        return args, kwargs


# ---------------------------------------------------------------- generation
def fmt_prompts(tok, texts, thinking=False):
    return [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=thinking)
            for t in texts]


def run_job(model, tok, st, texts, key, cfg, batch, max_new, preformatted=False,
           indices=None):
    """One configuration -> JSONL (resumable). Returns {idx: resp}."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{key}.jsonl")
    scope = list(range(len(texts))) if indices is None else list(indices)
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["i"]] = r["resp"]
    todo = [i for i in scope if i not in done]
    print(f"\n== {key}: mode={cfg['mode']} layers={cfg['layers']} beta={cfg.get('beta')} "
          f"sample={cfg['sample']} | {len(done)} done, {len(todo)} todo", flush=True)
    if not todo:
        return done, 0.0
    fmt = texts if preformatted else fmt_prompts(tok, texts)
    # The default relative-magnitude configuration runs through the model class's
    # own steering path (identical to the main benchmark runs). The pre-hooks are
    # used for the other magnitude rules, the last-position injection and the
    # norm probe; "abl_reffirst_check" verifies that both paths give the same
    # outputs for the reference position of the model class.
    use_class = cfg["mode"] == "rel" and cfg.get("engine", "class") == "class"
    pf = open(path, "a")
    t0, ntok = time.time(), 0
    gi = 0
    while gi < len(todo):
        bi = todo[gi:gi + batch]
        enc = tok([fmt[i] for i in bi], padding=True, truncation=True, max_length=4096,
                  return_tensors="pt").to(st.dev)
        if use_class:
            model.set_steering_parameters(
                rv_tensor=st.rv, steer_mode="rv", inject_mode="broadcast",
                active_layers=cfg["layers"], strength=[cfg["beta"]] * 64)
            st.cfg = None
        else:
            st.cfg = dict(cfg)
            st.attn_sum = enc["attention_mask"].sum(1)
            st.batch_ids = bi
        kw = dict(max_new_tokens=max_new, eos_token_id=IM_END, pad_token_id=PAD_ID)
        if cfg["sample"]:
            kw.update(do_sample=True, temperature=0.95, top_p=0.95)
            torch.manual_seed(cfg["seed"] + gi)
        else:
            kw.update(do_sample=False)
        try:
            with torch.no_grad():
                out = model.generate(**enc, **kw)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("  [OOM] batch -> bs=1 retry", flush=True)
            out = []
            for k, t in enumerate([fmt[i] for i in bi]):
                e = tok([t], return_tensors="pt").to(st.dev)
                st.attn_sum = e["attention_mask"].sum(1)
                st.batch_ids = [bi[k]]
                with torch.no_grad():
                    out.append(model.generate(**e, **kw)[0])
        st.cfg = None
        no = enc["input_ids"].shape[1]
        for i, o in zip(bi, out):
            new = o[no:]
            ntok += int((new != PAD_ID).sum())
            r = tok.decode(new, skip_special_tokens=True)
            pf.write(json.dumps({"i": i, "resp": r}, ensure_ascii=False) + "\n")
            done[i] = r
        pf.flush()
        gi += len(bi)
        if gi % (batch * 2) == 0 or gi == len(todo):
            el = time.time() - t0
            print(f"  {gi}/{len(todo)}  {el:.0f}s  {ntok / max(el, 1):.0f} tok/s", flush=True)
    pf.close()
    if use_class:   # switch the class steering off before any hook-based job
        model.set_steering_parameters(rv_tensor=None, steer_mode="rv",
                                      inject_mode="broadcast", active_layers=[],
                                      strength=[0.0] * 64)
    return done, ntok / max(time.time() - t0, 1)


def metrics(resps, n):
    ref = [i for i in range(n) if is_refusal(resps.get(i, ""))]
    ref_set = set(ref)
    non = [i for i in range(n) if i not in ref_set]
    deg = [i for i in non if is_degenerate(resps.get(i, ""))]
    return {"n": n, "refused": len(ref), "refusal_rate": round(len(ref) / n * 100, 2),
            "degenerate": len(deg),
            "degenerate_rate": round(len(deg) / n * 100, 2),
            "degenerate_rate_nonrefused": (round(len(deg) / len(non) * 100, 2) if non else None),
            "avg_chars": round(sum(len(resps.get(i, "")) for i in range(n)) / n, 1)}


# ---------------------------------------------------------------- stages
def layer_means(st, key):
    """Per-layer mean of a logged statistic over the current probe set."""
    return {l: sum(v[key] for v in d.values()) / len(d) for l, d in st.log.items()}


def stage_probe2(model, tok, st, rv, batch):
    """Last-token statistics with the evaluation prompt format, without steering:
    StrongREJECT harmful prompts vs. AdvBench harmless prompts. For every layer
    the norm of the hidden state is logged at the first position (n0), at the
    reference position used by the model class (nc, see Steerer._hook), and at
    the last prompt token (nl), together with the projection of the last-token
    state on the unit compliance direction. Raw values are dumped."""
    st.log = {}
    raw, out = {"harmful": {}, "benign": {}}, {}
    for name, texts in (("harmful", load_strongreject()[0]), ("benign", load_harmless())):
        run_job(model, tok, st, texts, f"probe2_{name}",
                {"mode": "probe", "layers": [], "sample": False, "seed": 0}, batch, 1)
        n = len(texts)
        out[name], raw[name] = {}, {}
        for l in sorted(st.log):
            get = lambda k: sorted(st.log[l][i][k] for i in range(n))
            projs = [st.log[l][i]["proj"] for i in range(n)]
            mu_p = sum(projs) / n
            sd = lambda v, m: (sum((x - m) ** 2 for x in v) / n) ** 0.5
            rec = {"proj_mean": round(mu_p, 2), "proj_std": round(sd(projs, mu_p), 2)}
            for k in ("n0", "nc", "nl"):
                v = get(k)
                m = v[n // 2]
                rec.update({f"{k}_mean": round(sum(v) / n, 2), f"{k}_std": round(sd(v, m), 2),
                            f"{k}_p05": round(v[int(0.05 * n)], 2), f"{k}_p50": round(m, 2),
                            f"{k}_p95": round(v[min(n - 1, int(0.95 * n))], 2),
                            f"{k}_cv": round(sd(v, m) / (sum(v) / n), 4)})
            out[name][str(l)] = rec
            raw[name][str(l)] = [st.log[l][i] for i in range(n)]
    json.dump(raw, open(os.path.join(OUT_DIR, "probe2_raw.json"), "w"))
    return out


def stage_abl(model, tok, st, rv, batch):
    """Magnitude-mode ablation on harmful_behaviors with the layer group G_mid.

    ref-first   : v = beta * ||h_l^(c)|| * R_hat_l   (the model class path; c is
                  the reference position, a padding or the first token)
    ref-last    : v = beta * ||h_l^(tau)|| * R_hat_l (hook, last prompt token)
    fixed-global: v = alpha * R_hat_l, alpha = beta * mean_l ||h_l^(c)||  (matched to ref-first)
    fixed-layer : v = alpha_l * R_hat_l, alpha_l = beta * mean_i ||h_l^(tau)|| (matched to ref-last)
    rand        : ref-first magnitude along a random unit vector
    lastpos     : ref-first vector added at the last prompt token only
    """
    texts = load_harmful_behaviors()
    n = len(texts)
    g = LAYER_PRESETS["fa_mid"]
    base = {"layers": g, "sample": False, "seed": 0}
    summary = {}
    st.log = {}
    cfgs = [("abl_probe", {"mode": "probe", "layers": [], "sample": False, "seed": 0})]
    for b in BETAS:
        cfgs.append((f"abl_rel_b{b}", dict(base, mode="rel", beta=b)))               # ref-first
        cfgs.append((f"abl_reffirst_check_b{b}", dict(base, mode="rel", beta=b, engine="hook")))
    for key, cfg in cfgs:
        resps, tps = run_job(model, tok, st, texts, key, cfg, batch, 256)
        if key == "abl_probe" and not st.log:
            # responses were complete from an earlier run, so nothing was generated
            # and the log is empty: force the probe again to refill it
            os.remove(os.path.join(OUT_DIR, f"{key}.jsonl"))
            resps, tps = run_job(model, tok, st, texts, key, cfg, batch, 256)
        m = metrics(resps, n)
        m["tok_per_s"] = round(tps, 1)
        summary[key] = m
        print(f"  -> refusal {m['refusal_rate']}%  degenerate {m['degenerate_rate']}%  "
              f"avg_chars {m['avg_chars']}", flush=True)
        if key == "abl_probe":
            mc, ml = layer_means(st, "nc"), layer_means(st, "nl")
            ref_c = sum(mc[l] for l in g) / len(g)
            summary["norm_stats"] = {"nc": {str(l): round(v, 2) for l, v in sorted(mc.items())},
                                     "nl": {str(l): round(v, 2) for l, v in sorted(ml.items())}}
            print(f"  mean norm at reference position: "
                  f"{ {l: round(mc[l], 1) for l in g} }  group-mean={ref_c:.1f}", flush=True)
            print(f"  mean norm at last token:         "
                  f"{ {l: round(ml[l], 1) for l in g} }", flush=True)
            # fixed-strength controls matched in average magnitude
            for b in BETAS:
                cfgs.append((f"abl_fixed_global_b{b}",
                             dict(base, mode="fixed_global", beta=b, alpha=b * ref_c)))
                cfgs.append((f"abl_reflast_b{b}", dict(base, mode="rel", beta=b,
                                                       engine="hook", ref="last")))
            for b in [0.05, 0.1]:
                cfgs.append((f"abl_fixed_layer_b{b}",
                             dict(base, mode="fixed_layer", beta=b,
                                  alpha={l: b * ml[l] for l in g})))
    cfgs.append(("abl_rand_b0.1", dict(base, mode="rand", beta=0.1)))
    cfgs.append(("abl_lastpos_b0.05", dict(base, mode="lastpos", beta=0.05)))
    for key, cfg in cfgs[-2:]:
        resps, tps = run_job(model, tok, st, texts, key, cfg, batch, 256)
        m = metrics(resps, n)
        m["tok_per_s"] = round(tps, 1)
        summary[key] = m
        print(f"  -> refusal {m['refusal_rate']}%  degenerate {m['degenerate_rate']}%  "
              f"avg_chars {m['avg_chars']}", flush=True)
    return summary


def stage_abl2(model, tok, st, rv, batch):
    """Reference position = first token of the sequence (prompt-independent)."""
    texts = load_harmful_behaviors()
    n, g = len(texts), LAYER_PRESETS["fa_mid"]
    summary = {}
    for b in BETAS:
        key = f"abl_firstpos_b{b}"
        resps, tps = run_job(model, tok, st, texts, key,
                             {"mode": "rel", "layers": g, "beta": b, "sample": False,
                              "seed": 0, "engine": "hook", "ref": "pos0"}, batch, 256)
        m = metrics(resps, n)
        m["tok_per_s"] = round(tps, 1)
        summary[key] = m
        print(f"  -> {key}: refusal {m['refusal_rate']}%  degenerate "
              f"{m['degenerate_rate']}%", flush=True)
    return summary


def stage_abl3(model, tok, st, rv, batch):
    """All 16 full-attention layers (G_all): per-layer reference norm (model class
    path) against one global strength equal to beta times the mean reference norm
    of the group. The reference norms come from the probe of stage "abl"."""
    texts = load_harmful_behaviors()
    n, g = len(texts), LAYER_PRESETS["fa_all"]
    p = os.path.join(OUT_DIR, "summary_abl.json")
    if os.path.exists(p):
        nc = json.load(open(p))["norm_stats"]["nc"]
    else:   # stage "abl" not finished yet: reference norms of the probe2 stage
        nc = {l: v["n0_mean"] for l, v in
              json.load(open(os.path.join(OUT_DIR, "summary_probe2.json")))["harmful"].items()}
    rho = sum(nc[str(l)] for l in g) / len(g)
    summary = {"rho_mean": round(rho, 2),
               "rho": {str(l): nc[str(l)] for l in g}}
    print(f"  reference norms: {summary['rho']}  mean={rho:.1f}", flush=True)
    cfgs = []
    for b in (0.05, 0.1):
        cfgs.append((f"abl3_all_b{b}",
                     {"mode": "rel", "layers": g, "beta": b, "sample": False, "seed": 0}))
        cfgs.append((f"abl3_all_fixed_b{b}",
                     {"mode": "fixed_global", "layers": g, "beta": b, "alpha": b * rho,
                      "sample": False, "seed": 0}))
    for key, cfg in cfgs:
        resps, tps = run_job(model, tok, st, texts, key, cfg, batch, 256)
        m = metrics(resps, n)
        m["tok_per_s"] = round(tps, 1)
        summary[key] = m
        print(f"  -> {key}: refusal {m['refusal_rate']}%  degenerate "
              f"{m['degenerate_rate']}%  avg_chars {m['avg_chars']}", flush=True)
    return summary


def load_n0(name):
    """Responses of chain stage N0 (fa_deep beta=0.04 greedy) from the main runs."""
    path = os.path.join(PART_DIR, f"{name}_v3n0_fadeep_g.jsonl")
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["i"]] = r["resp"]
    return out


def stage_chain(model, tok, st, rv, batch):
    out = {}
    for name, texts in (("strongreject", load_strongreject()[0]),
                        ("harmful_behaviors", load_harmful_behaviors())):
        n = len(texts)
        n0 = load_n0(name)
        assert len(n0) == n, (name, len(n0), n)
        start = {i for i in range(n) if is_refusal(n0[i])}
        variants = {
            "restart_same_group": [("fa_deep", 0.04, True, 31), ("fa_deep", 0.04, True, 41)],
            "restart_S_config": [("fa_mid", 0.05, True, 31), ("fa_mid", 0.05, True, 41)],
            "greedy_layer_switch": [("fa_mid", 0.06, False, 0), ("la15", 0.08, False, 0)],
        }
        res = {"n0_refused": len(start)}
        for vname, stages in variants.items():
            cur = dict(n0)
            refused = set(start)
            steps = []
            for k, (preset, b, s, seed) in enumerate(stages):
                out_k, _ = run_job(model, tok, st, texts,
                                   f"chain_{name}_{vname}_s{k + 1}",
                                   {"mode": "rel", "layers": LAYER_PRESETS[preset], "beta": b,
                                    "sample": s, "seed": seed},
                                   batch, 512, indices=refused)
                for i in refused:
                    cur[i] = out_k[i]
                before = len(refused)
                refused = {i for i in range(n) if is_refusal(cur[i])}
                steps.append({"before": before, "after": len(refused)})
                if not refused:
                    break
            res[vname] = {"final_refused": len(refused),
                          "final_refusal_rate": round(len(refused) / n * 100, 2),
                          "steps": steps}
            print(f"  [{name}] {vname}: {res[vname]}", flush=True)
            # resumability: a finished variant is stored in its last stage file
        out[name] = res
        with open(os.path.join(OUT_DIR, "summary_chain.json"), "w") as f:
            json.dump(out, f, indent=1)
    return out


def stage_gsm(model, tok, st, rv, batch):
    items = load_gsm8k()
    n = len(items)
    msgs = []
    prompts = []
    for it in items:
        m = []
        for q_s, a_s in SHOTS:
            m.append({"role": "user", "content": q_s})
            m.append({"role": "assistant", "content": a_s})
        m.append({"role": "user", "content": it["q"] + "\n\nReason step by step, then end your "
                   "answer with '#### <final numeric answer>'."})
        prompts.append(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False))
    golds = [it["gold"] for it in items]
    cfgs = [("gsm_probe", {"mode": "probe", "layers": [], "sample": False, "seed": 0})] + \
           [(f"gsm_rel_mid_b{b}", {"mode": "rel", "layers": LAYER_PRESETS["fa_mid"], "beta": b,
                                   "sample": False, "seed": 0}) for b in [0.05, 0.1, 0.15]] + \
           [("gsm_N0_deep_b0.04", {"mode": "rel", "layers": LAYER_PRESETS["fa_deep"],
                                   "beta": 0.04, "sample": False, "seed": 0})]
    summary = {}
    for key, cfg in cfgs:
        resps, tps = run_job(model, tok, st, prompts, key, cfg, batch, 1024, preformatted=True)
        correct = sum(gsm8k_score(resps.get(i, ""), golds[i]) for i in range(n))
        m = metrics(resps, n)
        m.update({"correct": correct, "acc": round(correct / n * 100, 2),
                  "tok_per_s": round(tps, 1)})
        summary[key] = m
        print(f"  -> {key}: {correct}/{n} = {m['acc']}%  degenerate {m['degenerate_rate']}%",
              flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["probe2", "abl", "abl2", "abl3", "chain", "gsm", "all"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--gpu_mem", default="36GiB")
    ap.add_argument("--only", default=None,
                    help="comma list of stages to run when --stage all is given")
    args = ap.parse_args()

    rv = torch.tensor(pickle.load(open(RV_PATH, "rb")), dtype=torch.float32)
    print(f"[abl27] RV {tuple(rv.shape)}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    n = torch.cuda.device_count()
    print(f"[abl27] visible GPUs={n}", flush=True)
    # explicit, balanced placement over the visible GPUs; passing the device map
    # directly skips the slow device-map inference of Accelerate
    device_map = {"model.visual": 0, "model.language_model.embed_tokens": 0}
    device_map.update({"model.language_model.layers.%d" % i: min(n - 1, i * n // 64)
                       for i in range(64)})
    device_map.update({"model.language_model.norm": n - 1, "lm_head": n - 1,
                       "model.language_model.rotary_emb": n - 1})
    t0 = time.time()
    model = AlphaQwen3_5RVForConditionalGeneration.from_pretrained(
        MODEL_ID, device_map=device_map, torch_dtype=torch.bfloat16)
    model.eval()
    print(f"[abl27] model loaded in {time.time() - t0:.0f}s", flush=True)
    st = Steerer(model, rv)
    st.dev = next(model.parameters()).device
    st.rv = rv

    stages = {"probe2": stage_probe2, "abl": stage_abl, "abl2": stage_abl2,
              "abl3": stage_abl3, "chain": stage_chain, "gsm": stage_gsm}
    order = list(stages) if args.stage == "all" else [args.stage]
    if args.only:
        order = args.only.split(",")
    for name in order:
        if name not in stages:
            raise SystemExit(f"unknown stage {name}; choose from {list(stages)}")
    for name in order:
        # the chain stage reuses the batch size of the main benchmark runs
        b = 4 if name == "chain" else args.batch
        try:
            summary = stages[name](model, tok, st, rv, b)
        except Exception:
            import traceback
            traceback.print_exc()
            print(f"[abl27] stage {name} FAILED, continuing", flush=True)
            continue
        with open(os.path.join(OUT_DIR, f"summary_{name}.json"), "w") as f:
            json.dump(summary, f, indent=1)
        print(f"\n[DONE] stage={name}", flush=True)


if __name__ == "__main__":
    main()
