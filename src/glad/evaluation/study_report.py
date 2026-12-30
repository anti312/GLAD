import json
from statistics import mean, stdev

from glad.training.checkpoints import write_history


def compare(rows, references):
    deltas = []
    for row in rows:
        for name, reference in references.items():
            if row["model"] == name:
                continue
            delta = dict(model=row["model"], reference=name)
            for key in ("Recall@20", "NDCG@20"):
                difference = row[key] - reference[key]
                delta[key] = difference
                delta[key + "_pct"] = 100 * difference / reference[key] if reference[key] else None
            deltas.append(delta)
    return deltas


def report(results, logs):
    write_history(logs / "ablation_results.csv", results)
    summary = dict(results=results)
    (logs / "ablation_results.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    references = {row["model"]: row for row in results}
    write_history(logs / "comparisons.csv", compare(results[2:5], references))
    plot(results, logs / "ablation_comparison.png")
    print(f"Results: {logs}", flush=True)


def aggregate(students, references, logs):
    rows = students + [dict(seed=None, **row) for row in references]
    write_history(logs / "all_results.csv", rows)
    groups = {}
    for row in rows:
        groups.setdefault(row["model"], []).append(row)

    summary = []
    for model, group in groups.items():
        stats = dict(model=model, n_runs=len(group))
        for key in group[0]:
            if key in ("seed", "model", "best_epoch"):
                continue
            values = [row[key] for row in group]
            stats[key + "_mean"] = mean(values)
            stats[key + "_std"] = stdev(values) if len(values) > 1 else None
        summary.append(stats)
    write_history(logs / "aggregated_results.csv", summary)
    plot(summary, logs / "aggregated_comparison.png", aggregated=True)
    print(f"Aggregated results: {logs}", flush=True)


def plot(results, path, aggregated=False):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 4), layout="constrained")
    names = [row["model"] for row in results]
    for axis, key in zip(figure.subplots(1, 2), ("Recall@20", "NDCG@20")):
        metric = key + "_mean" if aggregated else key
        errors = [row[key + "_std"] or 0 for row in results] if aggregated else None
        bars = axis.barh(names, [row[metric] for row in results], xerr=errors,
                         color=["#32638b"] * 4 + ["#138565", "#80629b", "#80629b"])
        axis.bar_label(bars, fmt="%.5f", padding=3)
        axis.margins(x=0.25)
        axis.invert_yaxis()
        axis.set_title(f"{key} (mean ± SD)" if aggregated else key)
    figure.savefig(path, dpi=150)
