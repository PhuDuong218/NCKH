"""Vẽ biểu đồ tổng hợp kết quả truy xuất và pilot sinh câu trả lời cho T07."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.common.config import project_root


def plot_retrieval_summary(summary_csv: Path, output_path: Path) -> None:
    df = pd.read_csv(summary_csv)
    if df.empty:
        return
    df[["strategy", "retriever"]] = df["pipeline"].str.split("_", n=1, expand=True)
    target_metrics = ["recall@5", "mrr", "ndcg@5"]
    plot_df = df[df["metric"].isin(target_metrics)].copy()
    if plot_df.empty:
        return

    retriever_order = ["bm25", "dense", "hybrid", "hybrid_rerank"]
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)

    for ax, metric in zip(axes, target_metrics):
        sub = plot_df[plot_df["metric"] == metric]
        sns.barplot(
            data=sub,
            x="retriever",
            y="mean",
            hue="strategy",
            order=[r for r in retriever_order if r in sub["retriever"].unique()],
            ax=ax,
        )
        ax.set_title(metric.upper())
        ax.set_xlabel("Cấu hình truy xuất")
        ax.set_ylabel("Giá trị trung bình" if metric == "recall@5" else "")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes:
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
    )
    fig.suptitle("So sánh hiệu quả truy xuất 2 chiến lược phân đoạn x 4 retriever", y=1.08)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu biểu đồ retrieval tại {output_path}")


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=root / "experiments/results")
    parser.add_argument("--figures-dir", type=Path, default=root / "experiments/figures")
    args = parser.parse_args()

    retrieval_csv = args.results_dir / "retrieval_summary.csv"
    if retrieval_csv.exists():
        plot_retrieval_summary(retrieval_csv, args.figures_dir / "retrieval_comparison.png")
    else:
        print(f"Chưa thấy {retrieval_csv}, bỏ qua vẽ biểu đồ retrieval.")


if __name__ == "__main__":
    main()
