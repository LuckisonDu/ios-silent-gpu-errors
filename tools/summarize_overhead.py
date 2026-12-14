# summarize_overhead.py -- Klaxon overhead on the Mac (run_bench.sh output) -> summary.json
# Per model: median per-call latency without / with Klaxon (calls pooled over processes), overhead ratio,
# and a hierarchical bootstrap 95% interval (resample processes, then calls within each process);
# whether all outputs are bit-identical within and across the two arms (SHA-256 digest of output bytes);
# buffers per call and the wait after return in the Klaxon arm.
# Note: written with AI assistance (Claude).
# ======== edit here ========
RUN_DIR = "runs"                 # folder with the bench result files
OUT_JSON = "runs/summary.json"
BOOT = 5000
SEED = 0
# ===========================
import glob, json, os, random, statistics as st


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def boot_ratio(off, on, rng):
    """off / on: list of processes, each a list of per-call ms. Returns (median_on/median_off - 1) bootstrap draws."""
    out = []
    for _ in range(BOOT):
        a = [x for p in (rng.choice(off) for _ in off) for x in (rng.choice(p) for _ in p)]
        b = [x for p in (rng.choice(on) for _ in on) for x in (rng.choice(p) for _ in p)]
        out.append(st.median(b) / st.median(a) - 1)
    out.sort()
    return out


def main():
    rng = random.Random(SEED)
    res = {"run_dir": RUN_DIR, "boot": BOOT, "seed": SEED}
    for f in ("sw_vers.txt", "cpu.txt", "start_utc.txt", "end_utc.txt", "wall.txt"):
        p = os.path.join(RUN_DIR, f)
        if os.path.exists(p):
            res[f.split(".")[0]] = open(p).read().strip()
    models = {}
    for d in sorted(glob.glob(os.path.join(RUN_DIR, "*/"))):
        m = os.path.basename(d.rstrip("/"))
        arms = {}
        for h in (0, 1):
            procs = [load(p) for p in sorted(glob.glob(os.path.join(d, f"p*_h{h}.jsonl")))]
            arms[h] = [p for p in procs if p]
        if not arms[0] or not arms[1]:
            continue
        ms = {h: [[c["ms"] for c in p if "threw" not in c and "klaxon" not in c] for p in arms[h]] for h in (0, 1)}
        pooled = {h: [x for p in ms[h] for x in p] for h in (0, 1)}
        med = {h: st.median(pooled[h]) for h in (0, 1)}
        draws = boot_ratio(ms[0], ms[1], rng)
        dig = {h: sorted({c.get("digest") for p in arms[h] for c in p}) for h in (0, 1)}
        on_calls = [c for p in arms[1] for c in p]
        models[m] = {
            "processes": {"off": len(arms[0]), "on": len(arms[1])},
            "calls": {"off": len(pooled[0]), "on": len(pooled[1])},
            "median_ms": {"off": round(med[0], 3), "on": round(med[1], 3)},
            "per_process_median_ms": {"off": [round(st.median(p), 3) for p in ms[0]], "on": [round(st.median(p), 3) for p in ms[1]]},
            "overhead_frac": round(med[1] / med[0] - 1, 5),
            "overhead_ci95": [round(draws[int(0.025 * BOOT)], 5), round(draws[int(0.975 * BOOT) - 1], 5)],
            "digests": {"off": dig[0], "on": dig[1]},
            "bit_identical_all_calls": len(dig[0]) == 1 and dig[0] == dig[1] and dig[0][0] is not None,
            "buffers_per_call": sorted({c.get("buffers") for c in on_calls}),
            "wait_after_return_ms_max": round(max(c.get("wait_ms", 0) for c in on_calls), 4),
            "klaxon_failures": sum("klaxon" in c for c in on_calls),
            "threw": sum("threw" in c for p in arms[0] + arms[1] for c in p),
            "other_thread_buffers_max": max(c.get("other", 0) for c in on_calls),
        }
    res["models"] = models
    json.dump(res, open(OUT_JSON, "w"), indent=1)
    for m, s in models.items():
        print(f"{m:24s} off {s['median_ms']['off']:9.2f} ms  on {s['median_ms']['on']:9.2f} ms  "
              f"overhead {100 * s['overhead_frac']:+.2f}% [{100 * s['overhead_ci95'][0]:+.2f}, {100 * s['overhead_ci95'][1]:+.2f}]  "
              f"procs {s['processes']['off']}/{s['processes']['on']} calls {s['calls']['off']}/{s['calls']['on']}  "
              f"bitident {s['bit_identical_all_calls']}  bufs {s['buffers_per_call']}  fails {s['klaxon_failures']}")
    print("->", OUT_JSON)


if __name__ == "__main__":
    main()
