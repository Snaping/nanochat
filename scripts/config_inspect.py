"""
Inspect & compare the auto-derived training configuration as a function of --depth.

nanochat exposes a single complexity dial (--depth) and derives every other
hyperparameter (model width, heads, batch size, learning-rate scaling, weight
decay, training horizon, FLOPs) automatically. This is a *read-only* tool to
make that derivation legible: it shows what a given depth turns into, draws the
"compute graph" of how each value flows from the previous one, and compares
several experiments side by side.

It does not touch training. The parameter/FLOPs counts are taken directly from
the real model methods (nanochat.gpt: GPT.num_scaling_params / estimate_flops)
by building the model on the meta device (shapes/dtypes only -> no GPU, no data,
no tokenizer required). The small scaling-law arithmetic is mirrored from
scripts/base_train.py (the source of truth, ~lines 129-357); if you change the
derivation there, update it here too.

Usage:
    # Single depth: detailed breakdown + ASCII compute graph
    python -m scripts.config_inspect --depth 20

    # Compare several depths side by side
    python -m scripts.config_inspect --depths 12 20 26

    # Compare named experiments from JSON override files
    python -m scripts.config_inspect --configs configs/experiments/*.json

    # Machine-readable dump
    python -m scripts.config_inspect --depth 20 --json

Override files are plain JSON with any of: name, depth, aspect_ratio, head_dim,
max_seq_len, window_pattern, vocab_size, target_param_data_ratio,
total_batch_size, num_iterations, target_flops, embedding_lr, unembedding_lr,
matrix_lr, scalar_lr, weight_decay, warmup_steps, warmdown_ratio, final_lr_frac.
"""

import io
import os
import sys
import json
import math
import argparse
import contextlib

# Defaults mirror the argparse defaults in scripts/base_train.py and the
# tokenizer default vocab size (scripts/tok_train.py: 32768).
DEFAULTS = {
    "aspect_ratio": 64,
    "head_dim": 128,
    "max_seq_len": 2048,
    "window_pattern": "SSSL",
    "vocab_size": 32768,
    "target_param_data_ratio": 12.0,
    "total_batch_size": -1,   # -1 => auto-compute
    "num_iterations": -1,     # -1 => disable (use target_flops / ratio instead)
    "target_flops": -1.0,     # -1 => disable
    "embedding_lr": 0.3,
    "unembedding_lr": 0.008,
    "matrix_lr": 0.02,
    "scalar_lr": 0.5,
    "weight_decay": 0.28,
    # schedule constants (not depth-derived, shown for completeness)
    "warmup_steps": 40,
    "warmdown_ratio": 0.65,
    "final_lr_frac": 0.05,
}

B_REF = 2 ** 19  # optimal batch size at the d12 reference (~524,288 tokens), see base_train.py
PAD_VOCAB_TO = 64  # GPT pads vocab to a multiple of this (gpt.py GPT.__init__)
REF_DEPTH = 12     # muP-style reference depth that hyperparameters transfer from


# -----------------------------------------------------------------------------
# Formatting helpers

def hcount(x):
    x = float(x)
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= div:
            return f"{x / div:.2f}{unit}"
    return f"{x:.0f}"


def hflops(x):
    x = float(x)
    for unit, div in (("E", 1e18), ("P", 1e15), ("T", 1e12), ("G", 1e9)):
        if abs(x) >= div:
            return f"{x / div:.2f} {unit}FLOPs"
    return f"{x:.0f} FLOPs"


@contextlib.contextmanager
def _silenced_stdout():
    """Swallow the model's construction prints (e.g. vocab padding notice)."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


# -----------------------------------------------------------------------------
# Core derivation

def _build_meta_model(depth, p):
    """Build the GPT on the meta device for `depth`, returning (model, base_dim, model_dim, num_heads).

    Architecture derivation is identical to base_train.build_model_meta:
    model_dim is depth*aspect_ratio rounded UP to a multiple of head_dim.
    """
    import torch
    from nanochat.gpt import GPT, GPTConfig
    head_dim = p["head_dim"]
    base_dim = depth * p["aspect_ratio"]
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim
    config = GPTConfig(
        sequence_len=p["max_seq_len"], vocab_size=p["vocab_size"],
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=p["window_pattern"],
    )
    with _silenced_stdout(), torch.device("meta"):
        model = GPT(config)
    return model, base_dim, model_dim, num_heads


def derive_config(depth, name=None, **overrides):
    """Reproduce the full --depth -> hyperparameters cascade. Returns a flat dict."""
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}. Allowed: {sorted(DEFAULTS)}")
    p = {**DEFAULTS, **overrides}

    # 1) Architecture + canonical param / FLOP counts (straight from the real model)
    model, base_dim, model_dim, num_heads = _build_meta_model(depth, p)
    param_counts = {k: int(v) for k, v in model.num_scaling_params().items()}
    scaling_params = param_counts["transformer_matrices"] + param_counts["lm_head"]
    flops_per_token = float(model.estimate_flops())
    padded_vocab = ((p["vocab_size"] + PAD_VOCAB_TO - 1) // PAD_VOCAB_TO) * PAD_VOCAB_TO

    # 2) Reference d12 horizon (same architectural knobs as this run)
    ref_model, *_ = _build_meta_model(REF_DEPTH, p)
    ref_pc = ref_model.num_scaling_params()
    ref_scaling = int(ref_pc["transformer_matrices"] + ref_pc["lm_head"])
    D_REF = p["target_param_data_ratio"] * ref_scaling

    # 3) Optimal token horizon for THIS model (Tokens:Params = target_param_data_ratio)
    target_tokens = int(p["target_param_data_ratio"] * scaling_params)

    # 4) Optimal batch size (Power Lines: B_opt ~ D^0.383), clamped to a power of two
    if p["total_batch_size"] and p["total_batch_size"] > 0:
        total_batch_size = int(p["total_batch_size"])
        predicted_batch_size = None
    else:
        ratio = target_tokens / D_REF
        predicted_batch_size = B_REF * ratio ** 0.383
        total_batch_size = 2 ** round(math.log2(predicted_batch_size))

    # 5) LR corrections: sqrt batch scaling and 1/sqrt(dmodel) muP scaling
    batch_lr_scale = (total_batch_size / B_REF) ** 0.5
    dmodel_lr_scale = (model_dim / 768) ** -0.5

    # 6) Weight decay scaling to keep T_epoch constant (arxiv 2405.13698)
    weight_decay_scaled = p["weight_decay"] * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)

    # 7) Training horizon (precedence: explicit iters > target_flops > param:data ratio)
    if p["num_iterations"] and p["num_iterations"] > 0:
        num_iterations = int(p["num_iterations"])
        horizon_src = "num_iterations"
    elif p["target_flops"] and p["target_flops"] > 0:
        num_iterations = round(p["target_flops"] / (flops_per_token * total_batch_size))
        horizon_src = "target_flops"
    else:
        num_iterations = target_tokens // total_batch_size
        horizon_src = "param_data_ratio"
    total_tokens = total_batch_size * num_iterations
    total_flops = flops_per_token * total_tokens
    tokens_per_param = total_tokens / scaling_params if scaling_params else 0.0

    # 8) Effective learning rates (matrices via Muon get only batch scaling;
    #    AdamW groups get batch * dmodel scaling, per gpt.py setup_optimizer)
    return {
        "name": name or f"d{depth}",
        "depth": depth,
        # architecture
        "aspect_ratio": p["aspect_ratio"], "head_dim": p["head_dim"],
        "max_seq_len": p["max_seq_len"], "window_pattern": p["window_pattern"],
        "vocab_size": p["vocab_size"], "padded_vocab_size": padded_vocab,
        "base_dim": base_dim, "model_dim": model_dim,
        "num_heads": num_heads, "n_kv_head": num_heads,
        # params / flops
        "param_counts": param_counts,
        "scaling_params": scaling_params, "total_params": param_counts["total"],
        "flops_per_token": flops_per_token,
        # horizon / batch
        "target_param_data_ratio": p["target_param_data_ratio"],
        "target_tokens": target_tokens, "D_REF": D_REF, "B_REF": B_REF,
        "predicted_batch_size": predicted_batch_size, "total_batch_size": total_batch_size,
        "horizon_src": horizon_src, "num_iterations": num_iterations,
        "total_tokens": total_tokens, "tokens_per_param": tokens_per_param,
        "total_flops": total_flops,
        # learning rates / weight decay
        "batch_lr_scale": batch_lr_scale, "dmodel_lr_scale": dmodel_lr_scale,
        "embedding_lr": p["embedding_lr"], "unembedding_lr": p["unembedding_lr"],
        "matrix_lr": p["matrix_lr"], "scalar_lr": p["scalar_lr"],
        "eff_matrix_lr": p["matrix_lr"] * batch_lr_scale,
        "eff_embedding_lr": p["embedding_lr"] * batch_lr_scale * dmodel_lr_scale,
        "eff_unembedding_lr": p["unembedding_lr"] * batch_lr_scale * dmodel_lr_scale,
        "eff_scalar_lr": p["scalar_lr"] * batch_lr_scale * dmodel_lr_scale,
        "weight_decay": p["weight_decay"], "weight_decay_scaled": weight_decay_scaled,
        # schedule (fixed, not depth-derived)
        "warmup_steps": p["warmup_steps"], "warmdown_ratio": p["warmdown_ratio"],
        "final_lr_frac": p["final_lr_frac"],
    }


# -----------------------------------------------------------------------------
# Rendering: single detailed view + ASCII compute graph

def _row(k, v):
    return f"  {k:<26} {v}"


def render_single(c):
    out = []
    out.append("=" * 64)
    out.append(f"  nanochat config  |  {c['name']}  (depth={c['depth']})")
    out.append("=" * 64)

    out.append("\nArchitecture")
    nudge = "" if c["base_dim"] == c["model_dim"] else f"  (nudged up from {c['base_dim']})"
    out.append(_row("n_layer (= depth)", c["depth"]))
    out.append(_row("aspect_ratio", c["aspect_ratio"]))
    out.append(_row("head_dim", c["head_dim"]))
    out.append(_row("model_dim (n_embd)", f"{c['model_dim']}{nudge}"))
    out.append(_row("num_heads", f"{c['num_heads']}  (n_kv_head={c['n_kv_head']})"))
    out.append(_row("max_seq_len", c["max_seq_len"]))
    out.append(_row("window_pattern", c["window_pattern"]))
    vp = "" if c["padded_vocab_size"] == c["vocab_size"] else f"  (padded {c['padded_vocab_size']:,})"
    out.append(_row("vocab_size", f"{c['vocab_size']:,}{vp}"))

    out.append("\nParameters")
    pc = c["param_counts"]
    for key in ("transformer_matrices", "lm_head", "wte", "value_embeds", "scalars"):
        out.append(_row(key, f"{pc[key]:>14,}  ({hcount(pc[key])})"))
    out.append(_row("scaling_params", f"{c['scaling_params']:>14,}  ({hcount(c['scaling_params'])})"))
    out.append(_row("total_params", f"{c['total_params']:>14,}  ({hcount(c['total_params'])})"))
    out.append(_row("FLOPs / token", f"{c['flops_per_token']:.3e}"))

    out.append("\nTraining horizon & batch")
    out.append(_row("target_param_data_ratio", f"{c['target_param_data_ratio']:g}"))
    out.append(_row("target_tokens", f"{c['target_tokens']:,}  ({hcount(c['target_tokens'])})"))
    if c["predicted_batch_size"] is not None:
        out.append(_row("predicted_batch_size", f"{c['predicted_batch_size']:,.0f}"))
        out.append(_row("total_batch_size", f"{c['total_batch_size']:,}  (clamped to 2^{round(math.log2(c['total_batch_size']))})"))
    else:
        out.append(_row("total_batch_size", f"{c['total_batch_size']:,}  (user override)"))
    out.append(_row("num_iterations", f"{c['num_iterations']:,}  [from {c['horizon_src']}]"))
    out.append(_row("total_tokens", f"{c['total_tokens']:,}  ({hcount(c['total_tokens'])})"))
    out.append(_row("tokens : scaling_params", f"{c['tokens_per_param']:.2f}"))
    out.append(_row("total_FLOPs", f"{c['total_flops']:.3e}  ({hflops(c['total_flops'])})"))

    out.append("\nLearning rates & weight decay")
    out.append(_row("batch_lr_scale", f"{c['batch_lr_scale']:.4f}   = sqrt(B/B_ref)"))
    out.append(_row("dmodel_lr_scale", f"{c['dmodel_lr_scale']:.4f}   = (model_dim/768)^-0.5"))
    out.append(_row("matrix_lr (Muon)", f"{c['matrix_lr']:.4f} -> {c['eff_matrix_lr']:.4f}"))
    out.append(_row("embedding_lr (Adam)", f"{c['embedding_lr']:.4f} -> {c['eff_embedding_lr']:.5f}"))
    out.append(_row("unembedding_lr (Adam)", f"{c['unembedding_lr']:.4f} -> {c['eff_unembedding_lr']:.6f}"))
    out.append(_row("scalar_lr (Adam)", f"{c['scalar_lr']:.4f} -> {c['eff_scalar_lr']:.5f}"))
    out.append(_row("weight_decay (Muon)", f"{c['weight_decay']:.4f} -> {c['weight_decay_scaled']:.6f}"))
    out.append("  (scalar subgroups resid/x0/smear apply further fixed factors, see gpt.py setup_optimizer)")

    out.append("\nSchedule (fixed, not depth-derived)")
    out.append(_row("warmup_steps", c["warmup_steps"]))
    out.append(_row("warmdown_ratio", c["warmdown_ratio"]))
    out.append(_row("final_lr_frac", c["final_lr_frac"]))
    return "\n".join(out)


def render_graph(c):
    pc = c["param_counts"]
    nudge = "" if c["base_dim"] == c["model_dim"] else f"  (nudged from {c['base_dim']})"
    if c["predicted_batch_size"] is not None:
        bs = f"clamp 2^round(log2({c['predicted_batch_size']:,.0f})) = {c['total_batch_size']:,}"
    else:
        bs = f"{c['total_batch_size']:,}  (user override)"
    lines = [
        "Compute graph  (node: formula = value)",
        "",
        f"depth = {c['depth']}",
        f" └─ model_dim = ceil({c['depth']}*{c['aspect_ratio']} / {c['head_dim']}) * {c['head_dim']} = {c['model_dim']}{nudge}",
        f"      └─ num_heads = {c['model_dim']} / {c['head_dim']} = {c['num_heads']}",
        "",
        "params  (counted by gpt.py: num_scaling_params / estimate_flops)",
        f" ├─ transformer_matrices              = {hcount(pc['transformer_matrices'])}",
        f" ├─ lm_head                           = {hcount(pc['lm_head'])}",
        f" ├─ scaling_params (matrices+lm_head) = {hcount(c['scaling_params'])}",
        f" ├─ total_params                      = {hcount(c['total_params'])}",
        f" └─ flops/token                       = {c['flops_per_token']:.3e}",
        "",
        f"target_tokens = {c['target_param_data_ratio']:g} * scaling_params = {hcount(c['target_tokens'])} tok",
        f" └─ total_batch_size: B_ref*(D/D_ref)^0.383 -> {bs}",
        f"      ├─ batch_lr_scale  = sqrt(B/B_ref)      = {c['batch_lr_scale']:.4f}",
        f"      ├─ dmodel_lr_scale = (model_dim/768)^-0.5 = {c['dmodel_lr_scale']:.4f}",
        f"      └─ weight_decay {c['weight_decay']:.4f} -> {c['weight_decay_scaled']:.6f}",
        "",
        f"num_iterations = target_tokens // batch_size = {c['num_iterations']:,}   [{c['horizon_src']}]",
        f" └─ total_tokens = {hcount(c['total_tokens'])} tok   (tokens:scaling_params = {c['tokens_per_param']:.2f})",
        f"      └─ total_flops = flops/token * total_tokens = {hflops(c['total_flops'])}",
    ]
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Rendering: multi-experiment comparison table

COMPARE_ROWS = [
    ("depth", lambda c: str(c["depth"])),
    ("model_dim", lambda c: str(c["model_dim"])),
    ("num_heads", lambda c: str(c["num_heads"])),
    ("total params", lambda c: hcount(c["total_params"])),
    ("scaling params", lambda c: hcount(c["scaling_params"])),
    ("FLOPs/token", lambda c: f"{c['flops_per_token']:.2e}"),
    ("batch size (tok)", lambda c: f"{c['total_batch_size']:,}"),
    ("num_iterations", lambda c: f"{c['num_iterations']:,}"),
    ("total tokens", lambda c: hcount(c["total_tokens"])),
    ("tokens:params", lambda c: f"{c['tokens_per_param']:.2f}"),
    ("total FLOPs", lambda c: hflops(c["total_flops"])),
    ("eff matrix_lr", lambda c: f"{c['eff_matrix_lr']:.4f}"),
    ("eff embedding_lr", lambda c: f"{c['eff_embedding_lr']:.5f}"),
    ("weight_decay", lambda c: f"{c['weight_decay_scaled']:.5f}"),
]


def render_compare(configs):
    label_w = max(len(label) for label, _ in COMPARE_ROWS)
    label_w = max(label_w, len("metric"))
    cells = [[fn(c) for c in configs] for _, fn in COMPARE_ROWS]
    col_w = []
    for j, c in enumerate(configs):
        w = max(len(c["name"]), max(len(cells[i][j]) for i in range(len(COMPARE_ROWS))))
        col_w.append(w)

    def line(label, values):
        parts = [f"{label:<{label_w}}"] + [f"{v:>{col_w[j]}}" for j, v in enumerate(values)]
        return "  ".join(parts)

    out = []
    out.append("Experiment comparison")
    out.append("")
    out.append(line("metric", [c["name"] for c in configs]))
    out.append("-" * len(out[-1]))
    for i, (label, _) in enumerate(COMPARE_ROWS):
        out.append(line(label, cells[i]))
    return "\n".join(out)


# -----------------------------------------------------------------------------
# CLI

# argparse dest -> override key (only those that are real config knobs)
_OVERRIDE_ARGS = [
    "aspect_ratio", "head_dim", "max_seq_len", "window_pattern", "vocab_size",
    "target_param_data_ratio", "total_batch_size", "num_iterations", "target_flops",
    "embedding_lr", "unembedding_lr", "matrix_lr", "scalar_lr", "weight_decay",
    "warmup_steps", "warmdown_ratio", "final_lr_frac",
]


def _load_override_file(path):
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object, got {type(data).__name__}")
    name = data.pop("name", None) or os.path.splitext(os.path.basename(path))[0]
    depth = data.pop("depth", None)
    unknown = set(data) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}. Allowed: {sorted(DEFAULTS) + ['name', 'depth']}")
    return name, depth, data


def build_parser():
    ap = argparse.ArgumentParser(
        prog="config_inspect",
        description="Inspect/compare nanochat's auto-derived config as a function of --depth (read-only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--depth", type=int, default=20, help="depth for the single-config view")
    ap.add_argument("--depths", type=int, nargs="+", default=None, help="compare several depths side by side")
    ap.add_argument("--config", type=str, default=None, help="JSON override file for the single-config view")
    ap.add_argument("--configs", type=str, nargs="+", default=None, help="JSON override files to compare as experiments")
    ap.add_argument("--json", action="store_true", help="emit raw derived config(s) as JSON")
    ap.add_argument("--no-graph", action="store_true", help="omit the ASCII compute graph in the single view")
    # optional inline overrides (mirror base_train.py). None => use default.
    g = ap.add_argument_group("inline overrides (optional)")
    g.add_argument("--aspect-ratio", type=int)
    g.add_argument("--head-dim", type=int)
    g.add_argument("--max-seq-len", type=int)
    g.add_argument("--window-pattern", type=str)
    g.add_argument("--vocab-size", type=int)
    g.add_argument("--target-param-data-ratio", type=float)
    g.add_argument("--total-batch-size", type=int)
    g.add_argument("--num-iterations", type=int)
    g.add_argument("--target-flops", type=float)
    g.add_argument("--embedding-lr", type=float)
    g.add_argument("--unembedding-lr", type=float)
    g.add_argument("--matrix-lr", type=float)
    g.add_argument("--scalar-lr", type=float)
    g.add_argument("--weight-decay", type=float)
    g.add_argument("--warmup-steps", type=int)
    g.add_argument("--warmdown-ratio", type=float)
    g.add_argument("--final-lr-frac", type=float)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    inline = {k: getattr(args, k) for k in _OVERRIDE_ARGS if getattr(args, k) is not None}

    # Comparison mode: explicit experiment files
    if args.configs:
        configs = []
        for path in args.configs:
            name, depth, file_ov = _load_override_file(path)
            ov = {**inline, **file_ov}
            configs.append(derive_config(depth if depth is not None else args.depth, name=name, **ov))
        _emit(configs, args, compare=True)
        return

    # Comparison mode: a sweep of depths sharing inline overrides
    if args.depths:
        configs = [derive_config(d, **inline) for d in args.depths]
        _emit(configs, args, compare=True)
        return

    # Single detailed view
    name, depth = None, args.depth
    file_ov = {}
    if args.config:
        name, file_depth, file_ov = _load_override_file(args.config)
        if file_depth is not None:
            depth = file_depth
    cfg = derive_config(depth, name=name, **{**inline, **file_ov})
    _emit([cfg], args, compare=False)


def _emit(configs, args, compare):
    if args.json:
        payload = configs if compare else configs[0]
        print(json.dumps(payload, indent=2))
        return
    if compare:
        print(render_compare(configs))
    else:
        print(render_single(configs[0]))
        if not args.no_graph:
            print()
            print(render_graph(configs[0]))


if __name__ == "__main__":
    main()
