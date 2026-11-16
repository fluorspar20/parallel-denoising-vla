"""Print a short per-kernel summary from an Nsight Compute raw CSV export.

    ncu --import prof/attention_ncu.ncu-rep --page raw --csv --print-units base > raw.csv
    python3 scripts/ncu_summary.py raw.csv

The raw page has one row per profiled kernel launch and one column per metric
(row 1 = metric names, row 2 = units). Metrics missing on this GPU/ncu version
print as "n/a" instead of failing.
"""

import csv
import sys

# (label, metric name, how to show it)
METRICS = [
    ("duration (us)", "gpu__time_duration.sum", "us"),
    ("SM busy (% of peak)", "sm__throughput.avg.pct_of_peak_sustained_elapsed", "pct"),
    ("memory busy (% of peak)", "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", "pct"),
    ("L1/shared busy (% of peak)", "l1tex__throughput.avg.pct_of_peak_sustained_active", "pct"),
    ("issue slots used (%)", "smsp__issue_active.avg.pct_of_peak_sustained_active", "pct"),
    ("achieved occupancy (%)", "sm__warps_active.avg.pct_of_peak_sustained_active", "pct"),
    ("theoretical occupancy (%)", "sm__maximum_warps_per_active_cycle_pct", "pct"),
    ("registers / thread", "launch__registers_per_thread", "int"),
    ("shared mem / block (bytes)", "launch__shared_mem_per_block_dynamic", "int"),
    ("blocks/SM limit: shared mem", "launch__occupancy_limit_shared_mem", "int"),
    ("blocks/SM limit: registers", "launch__occupancy_limit_registers", "int"),
    ("blocks/SM limit: warps", "launch__occupancy_limit_warps", "int"),
    ("shared load wavefronts", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", "int"),
    ("shared load bank conflicts", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", "int"),
    ("shared store bank conflicts", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", "int"),
    ("instructions executed", "smsp__inst_executed.sum", "int"),
]

# What each warp stall reason means, in plain words.
STALLS = {
    "short_scoreboard": "waiting for shared memory or special math (exp, rsqrt)",
    "long_scoreboard": "waiting for global memory / L2",
    "mio_throttle": "shared-memory / shuffle instruction queue full",
    "barrier": "waiting at __syncthreads",
    "wait": "fixed-latency dependency (e.g. back-to-back FMAs)",
    "math_pipe_throttle": "arithmetic unit busy",
    "not_selected": "ready, another warp issued (fine)",
    "selected": "issuing an instruction (fine)",
    "lg_throttle": "global load/store queue full",
    "no_instruction": "instruction fetch",
    "branch_resolving": "branch target",
    "dispatch_stall": "dispatch",
    "membar": "memory barrier",
    "drain": "draining writes at exit",
    "sleeping": "sleeping",
    "tex_throttle": "texture unit busy",
    "imc_miss": "constant cache miss",
}
STALL_PREFIX = "smsp__average_warps_issue_stalled_"
STALL_SUFFIX = "_per_issue_active.ratio"


def num(s):
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def show(v, kind):
    if v is None:
        return "n/a"
    if kind == "us":
        return f"{v / 1000:.2f}"   # base unit is ns
    if kind == "pct":
        return f"{v:.1f}"
    return f"{v:,.0f}"


def main(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 3:
        sys.exit("no kernel rows in " + path)
    head, data = rows[0], rows[2:]          # rows[1] = units
    col = {name: i for i, name in enumerate(head)}

    def get(row, name):
        i = col.get(name)
        return num(row[i]) if i is not None and i < len(row) else None

    stall_cols = [n for n in head if n.startswith(STALL_PREFIX) and n.endswith(STALL_SUFFIX)]
    for row in data:
        name = row[col["Kernel Name"]] if "Kernel Name" in col else "?"
        grid = row[col["Grid Size"]] if "Grid Size" in col else "?"
        block = row[col["Block Size"]] if "Block Size" in col else "?"
        rid = row[col["ID"]] if "ID" in col else "?"
        print(f"\n=== launch {rid}: {name[:70]}  grid {grid}  block {block}")
        for label, metric, kind in METRICS:
            print(f"  {label:30s} {show(get(row, metric), kind)}")
        ld, conf = get(row, METRICS[12][1]), get(row, METRICS[13][1])
        if ld:
            print(f"  {'-> conflict share of loads':30s} {100 * (conf or 0) / ld:.1f}%")
        stalls = []
        for n in stall_cols:
            v = get(row, n)
            if v:
                stalls.append((v, n[len(STALL_PREFIX):-len(STALL_SUFFIX)]))
        stalls.sort(reverse=True)
        total = sum(v for v, _ in stalls) or 1
        print("  top warp stall reasons (cycles per issued instruction, share):")
        for v, reason in stalls[:5]:
            print(f"    {reason:20s} {v:6.2f}  {100 * v / total:4.0f}%  {STALLS.get(reason, '')}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "prof/attention_ncu_raw.csv")
