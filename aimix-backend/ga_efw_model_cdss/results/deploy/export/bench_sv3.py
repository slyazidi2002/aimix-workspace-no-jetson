"""On-device cost of the safety-v3 bundle and of the uncertainty baselines, with the platform stated honestly (same principles as scripts/bench_edge.py).

Reports (one JSON line per run):
  graph   parameters and file size (platform-independent)
  latency median / p90 ms per sweep of the deployed graph (sv3_sweep_*.onnx) and of the heads-only graph (MC-dropout head passes)
  memory  peak resident memory with one model loaded and with five (deep ensemble), after a warm run
  derived per exam (6 and 10 sweeps): ours (sigma_T, 1 pass); MC dropout (1 pass + T_MC head passes); test-time augmentation (T_TTA passes);
          5-model ensemble (5 passes, 5x weights)
A run inside a container limited to the target's cores and memory is a PROXY: it limits cores and memory, not the CPU microarchitecture (an x86
core is much faster than a Cortex-A57 / the A21's cores), so proxy latency is optimistic and must be labelled as such. Real numbers come from the device.
    python bench_sv3.py --onnx sv3_sweep_sv3.0.onnx --heads sv3_heads_only_sv3.0.onnx --threads 4 --label samsung_a21 --out edge_bench_sv3.jsonl
"""
import argparse, json, os, platform, resource, time
import numpy as np
import onnxruntime as ort


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; return r / 1024 if platform.system() != "Darwin" else r / 1024 / 1024


def session(path, threads):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1; o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def time_it(fn, warmup, runs):
    for _ in range(warmup): fn()
    t = []
    for _ in range(runs): t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t)), float(np.percentile(t, 90))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--onnx", required=True); p.add_argument("--heads", required=True); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--label", required=True); p.add_argument("--out", default="edge_bench_sv3.jsonl"); p.add_argument("--runs", type=int, default=30); p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--t-mc", type=int, default=30); p.add_argument("--t-tta", type=int, default=8); p.add_argument("--ensemble", type=int, default=5); a = p.parse_args()
    n_par = 5829886 # hardcoded the n_par to dont use onnx library as we only have onnx_runtime to run onnx files but not onnx to edit them
    rng = np.random.default_rng(0); fr = rng.random((1, 24, 3, 384, 576), dtype=np.float32); mk = np.ones((1, 24), bool); f = rng.standard_normal((1, 24, 960)).astype(np.float32)
    s = session(a.onnx, a.threads); h = session(a.heads, a.threads)
    sweep_ms, sweep_p90 = time_it(lambda: s.run(None, {"frames": fr, "mask": mk}), a.warmup, a.runs)
    head_ms, _ = time_it(lambda: h.run(None, {"features": f, "mask": mk}), a.warmup, a.runs)
    rss1 = peak_rss_mb(); ens = [session(a.onnx, a.threads) for _ in range(a.ensemble - 1)]
    for e in ens: e.run(None, {"frames": fr, "mask": mk})
    rss5 = peak_rss_mb()
    per = lambda n: dict(ours_sigmaT_s=n * sweep_ms / 1000, mc_dropout_s=n * (sweep_ms + a.t_mc * head_ms) / 1000, tta_s=n * a.t_tta * sweep_ms / 1000, ensemble_s=n * a.ensemble * sweep_ms / 1000)
    rec = dict(label=a.label, machine=platform.machine(), system=platform.system(), ort=ort.__version__, threads=a.threads, cpu_count=os.cpu_count(),
               params=n_par, onnx_mb=os.path.getsize(a.onnx) / 1e6, sweep_ms_median=sweep_ms, sweep_ms_p90=sweep_p90, heads_ms_median=head_ms,
               peak_rss_mb_1_model=rss1, peak_rss_mb_5_models=rss5, per_exam_6_sweeps=per(6), per_exam_10_sweeps=per(10), t_mc=a.t_mc, t_tta=a.t_tta, ensemble=a.ensemble)
    open(a.out, "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
