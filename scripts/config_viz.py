"""
Config visualization tool for nanochat.

Visualizes the derived hyperparameters from ConfigFactory for different depth values.
Pure Python text/table output, zero extra dependencies beyond the project itself.

Usage:
    # Single depth detail view
    python -m scripts.config_viz --depth 20

    # Multi-depth comparison table
    python -m scripts.config_viz --depths 4 8 12 16 20 24 32

    # Compare YAML configs
    python -m scripts.config_viz --configs configs/a.yaml configs/b.yaml
"""

import argparse
import sys


# ---- Number formatting --------------------------------------------------------

def fmt_num(n):
    """Format number with commas for integers, reasonable decimals for floats."""
    if isinstance(n, bool):
        return str(n)
    if isinstance(n, int):
        return f"{n:,}"
    if isinstance(n, float):
        if n != n:  # NaN check
            return "NaN"
        if n == int(n) and abs(n) < 1e15:
            return f"{int(n):,}"
        if abs(n) < 0.001:
            return f"{n:.6f}"
        if abs(n) < 1:
            return f"{n:.4f}"
        if abs(n) < 100:
            return f"{n:.2f}"
        return f"{n:,.2f}"
    if n is None:
        return "None"
    return str(n)


def fmt_abbrev(n):
    """Format large numbers with K, M, B abbreviations (base-10)."""
    if isinstance(n, (int, float)):
        abs_n = abs(n)
        if abs_n >= 1e9:
            return f"{n / 1e9:.1f}B"
        if abs_n >= 1e6:
            return f"{n / 1e6:.1f}M"
        if abs_n >= 1e3:
            return f"{int(n / 1e3)}K"
        if isinstance(n, int):
            return str(n)
        return f"{n:.2f}"
    return str(n)


def fmt_millions(n, decimals=1):
    """Format a raw count as millions with specified decimal places."""
    return f"{n / 1e6:.{decimals}f}"


# ---- Table rendering ----------------------------------------------------------

def render_table(title, headers, rows):
    """
    Render a table with Unicode box-drawing characters.

    The first column is left-aligned (parameter names), all other columns are
    right-aligned for data and center-aligned for headers.

    Args:
        title: Table title printed above the table.
        headers: List of column header strings.
        rows: List of lists of cell strings.
    Returns:
        Formatted table as a string.
    """
    num_cols = len(headers)

    # Compute column widths from headers and all data rows
    widths = [len(h) for h in headers]
    for row in rows:
        for i in range(min(len(row), num_cols)):
            widths[i] = max(widths[i], len(str(row[i])))

    # Inner width = content + 1 space padding on each side
    inner_widths = [w + 2 for w in widths]

    def border(left, mid, right):
        return left + mid.join("\u2500" * w for w in inner_widths) + right

    def format_row(cells, first_left=True):
        parts = []
        for i in range(num_cols):
            cell = str(cells[i]) if i < len(cells) else ""
            cw = inner_widths[i] - 2  # content width
            if i == 0 and first_left:
                parts.append(f" {cell:<{cw}} ")
            elif i == 0:
                parts.append(f" {cell:<{cw}} ")
            else:
                parts.append(f" {cell:>{cw}} ")
        return "\u2502" + "\u2502".join(parts) + "\u2502"

    def header_row(cells):
        parts = []
        for i in range(num_cols):
            cell = str(cells[i]) if i < len(cells) else ""
            cw = inner_widths[i] - 2
            if i == 0:
                parts.append(f" {cell:<{cw}} ")
            else:
                parts.append(f" {cell:^{cw}} ")
        return "\u2502" + "\u2502".join(parts) + "\u2502"

    lines = [
        title,
        border("\u250c", "\u252c", "\u2510"),
        header_row(headers),
        border("\u251c", "\u253c", "\u2524"),
    ]
    for row in rows:
        lines.append(format_row(row))
    lines.append(border("\u2514", "\u2534", "\u2518"))

    return "\n".join(lines)


# ---- Config loading with error handling ---------------------------------------

def load_config(depth, vocab_size):
    """Load config for a given depth. Returns (config, error_string)."""
    try:
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_depth(depth, vocab_size=vocab_size)
        return config, None
    except ImportError as e:
        return None, f"Import error: {e}. Make sure torch and nanochat are installed."
    except Exception as e:
        return None, f"Error computing config for depth={depth}: {e}"


def load_yaml_config(path, vocab_size):
    """Load config from YAML. Returns (config, error_string)."""
    try:
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_yaml(path, vocab_size=vocab_size)
        return config, None
    except ImportError as e:
        return None, f"Import error: {e}. Make sure torch, nanochat, and pyyaml are installed."
    except FileNotFoundError:
        return None, f"File not found: {path}"
    except Exception as e:
        return None, f"Error loading {path}: {e}"


# ---- Comparison table row definitions -----------------------------------------

# Each entry: (label, extractor_func, formatter_func)
#   extractor: TrainingConfig -> raw value
#   formatter: raw value -> display string

COMPARISON_ROWS = [
    ("depth",               lambda c: c.depth,                        str),
    ("model_dim",           lambda c: c.derived_model_dim,            str),
    ("num_heads",           lambda c: c.derived_num_heads,            str),
    ("params (M)",          lambda c: c.derived_num_params,           lambda v: fmt_millions(v, 1)),
    ("scaling_params (M)",  lambda c: c.derived_num_scaling_params,   lambda v: fmt_millions(v, 1)),
    ("target_tokens (M)",   lambda c: c.derived_target_tokens,        lambda v: str(round(v / 1e6))),
    ("batch_size (tokens)", lambda c: c.derived_total_batch_size,     fmt_abbrev),
    ("LR scale",            lambda c: c.derived_batch_lr_scale,       lambda v: f"{v:.2f}"),
    ("weight_decay",        lambda c: c.derived_weight_decay_scaled,  lambda v: f"{v:.3f}"),
    ("iterations",          lambda c: c.derived_num_iterations,       str),
    ("total_tokens (M)",    lambda c: c.derived_total_tokens,         lambda v: str(round(v / 1e6))),
    ("FLOPs/token (M)",     lambda c: c.derived_flops_per_token,      lambda v: fmt_millions(v, 1)),
]


# ---- Detail view group definitions --------------------------------------------

DETAIL_GROUPS = [
    ("Model Architecture", [
        "depth", "aspect_ratio", "head_dim", "max_seq_len", "window_pattern",
        "derived_model_dim", "derived_num_heads",
    ]),
    ("Model Statistics", [
        "derived_num_params", "derived_num_scaling_params",
        "derived_flops_per_token", "derived_d_ref_scaling_params",
    ]),
    ("Training Horizon", [
        "num_iterations", "target_flops", "target_param_data_ratio",
        "derived_target_tokens", "derived_total_tokens", "derived_num_iterations",
    ]),
    ("Batch & Schedule", [
        "device_batch_size", "total_batch_size",
        "derived_total_batch_size", "derived_batch_lr_scale",
        "derived_weight_decay_scaled", "derived_grad_accum_steps",
    ]),
    ("Optimization", [
        "embedding_lr", "unembedding_lr", "matrix_lr", "scalar_lr",
        "weight_decay", "warmup_steps", "warmdown_ratio", "final_lr_frac",
    ]),
    ("Runtime", [
        "fp8", "fp8_recipe", "device_type", "run",
        "resume_from_step", "model_tag",
    ]),
    ("Evaluation", [
        "eval_every", "eval_tokens", "core_metric_every",
        "core_metric_max_per_task", "sample_every", "save_every",
    ]),
]


def _nice_name(field_name):
    """Strip derived_ prefix for cleaner display."""
    if field_name.startswith("derived_"):
        return field_name[len("derived_"):]
    return field_name


# ---- View: single depth detail ------------------------------------------------

def show_depth_detail(config, vocab_size):
    """Print all config fields grouped by category."""
    print(f"\nTrainingConfig for depth={config.depth}  (vocab_size={vocab_size:,})")
    print("=" * 60)

    # Determine the max display-name width for alignment
    all_names = []
    for _, field_names in DETAIL_GROUPS:
        for fn in field_names:
            all_names.append(_nice_name(fn))
    max_name_width = max(len(n) for n in all_names)

    config_dict = config.to_dict()

    for group_name, field_names in DETAIL_GROUPS:
        print(f"\n=== {group_name} ===")
        for fn in field_names:
            display = _nice_name(fn)
            value = config_dict.get(fn, "N/A")
            formatted = fmt_num(value)
            print(f"  {display:<{max_name_width}}  {formatted}")

    print()


# ---- View: multi-depth comparison ---------------------------------------------

def show_depths_comparison(depths, vocab_size):
    """Print comparison table across multiple depths."""
    configs = []
    errors = []

    for d in depths:
        config, err = load_config(d, vocab_size)
        if err:
            errors.append((d, err))
        else:
            configs.append((d, config))

    if errors:
        for d, err in errors:
            print(f"Warning: {err}", file=sys.stderr)

    if not configs:
        print("Error: Could not compute any configurations.", file=sys.stderr)
        return

    # Build table data
    headers = ["Parameter"] + [f"d{d}" for d, _ in configs]
    rows = []

    for label, extractor, formatter in COMPARISON_ROWS:
        row = [label]
        for _, config in configs:
            try:
                val = extractor(config)
                row.append(formatter(val))
            except Exception:
                row.append("N/A")
        rows.append(row)

    print()
    print(render_table("Model Configuration Comparison", headers, rows))
    print()


# ---- View: YAML config comparison ---------------------------------------------

def show_configs_comparison(config_paths, vocab_size):
    """Print comparison table across multiple YAML config files."""
    import os

    configs = []
    errors = []

    for path in config_paths:
        config, err = load_yaml_config(path, vocab_size)
        if err:
            errors.append((path, err))
        else:
            label = os.path.basename(path)
            configs.append((label, config))

    if errors:
        for path, err in errors:
            print(f"Warning: {err}", file=sys.stderr)

    if not configs:
        print("Error: Could not load any configurations.", file=sys.stderr)
        return

    # Build table data
    headers = ["Parameter"] + [label for label, _ in configs]
    rows = []

    for label, extractor, formatter in COMPARISON_ROWS:
        row = [label]
        for _, config in configs:
            try:
                val = extractor(config)
                row.append(formatter(val))
            except Exception:
                row.append("N/A")
        rows.append(row)

    print()
    print(render_table("Config Comparison", headers, rows))
    print()


# ---- CLI entry point ----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Visualize nanochat training configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  python -m scripts.config_viz --depth 20
  python -m scripts.config_viz --depths 4 8 12 16 20 24 32
  python -m scripts.config_viz --configs configs/a.yaml configs/b.yaml
  python -m scripts.config_viz --depth 8 --depths 4 8 16 32
""",
    )
    parser.add_argument(
        "--depth", type=int, default=None,
        help="Single depth value for detailed view of all config fields",
    )
    parser.add_argument(
        "--depths", type=int, nargs="+", default=None,
        help="Multiple depth values for side-by-side comparison table",
    )
    parser.add_argument(
        "--configs", type=str, nargs="+", default=None,
        help="Paths to YAML config files to compare",
    )
    parser.add_argument(
        "--vocab-size", type=int, default=32768,
        help="Vocabulary size used for parameter counting (default: 32768)",
    )

    args = parser.parse_args()

    # If nothing specified, show help
    if args.depth is None and args.depths is None and args.configs is None:
        parser.print_help()
        sys.exit(1)

    # Run requested views (multiple can be combined)
    if args.depth is not None:
        config, err = load_config(args.depth, args.vocab_size)
        if err:
            print(f"Error: {err}", file=sys.stderr)
            sys.exit(1)
        show_depth_detail(config, args.vocab_size)

    if args.depths is not None:
        show_depths_comparison(args.depths, args.vocab_size)

    if args.configs is not None:
        show_configs_comparison(args.configs, args.vocab_size)


if __name__ == "__main__":
    main()
