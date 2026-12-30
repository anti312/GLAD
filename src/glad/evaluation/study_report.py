import json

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
    from matplotlib.figure import Figure

    write_history(logs / "ablation_results.csv", results)
    summary = dict(results=results)
    (logs / "ablation_results.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    references = {row["model"]: row for row in results}
    write_history(logs / "comparisons.csv", compare(results[2:5], references))

    figure = Figure(figsize=(12, 4), layout="constrained")
    names = [row["model"] for row in results]
    for axis, key in zip(figure.subplots(1, 2), ("Recall@20", "NDCG@20")):
        bars = axis.barh(names, [row[key] for row in results],
                         color=["#32638b"] * 4 + ["#138565", "#80629b", "#80629b"])
        axis.bar_label(bars, fmt="%.5f", padding=3)
        axis.margins(x=0.25)
        axis.invert_yaxis()
        axis.set_title(key)
    figure.savefig(logs / "ablation_comparison.png", dpi=150)
    print(f"Results: {logs}", flush=True)
