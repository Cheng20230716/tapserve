"""读取 workload.py 导出的 totalTrace.json，绘制两项负载指标。"""
import json
from datetime import datetime, timezone
from pathlib import Path


def plot_total_trace(path="totalTrace.json", output=None, show=True):
    """读取 JSON 绘制请求/秒及每窗口输入、输出 token 总量，返回 Figure。

    output 指定 PNG、SVG 等图片路径；show=False 用于无界面保存。
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    windows = data["windows"]
    if not windows:
        raise ValueError("No trace windows to plot")

    times = [datetime.fromisoformat(row["start"].replace("Z", "+00:00")) for row in windows]
    times.append(datetime.fromisoformat(windows[-1]["end"].replace("Z", "+00:00")))
    metrics = [
        ("request_rate", "Requests / s", "#0072B2"),
        ("total_tokens", "Input + output tokens / window", "#D55E00"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
    for ax, (key, label, color) in zip(axes, metrics):
        values = [row[key] for row in windows]
        ax.step(times, values + [values[-1]], where="post", color=color, linewidth=1.2)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    locator = mdates.AutoDateLocator(tz=timezone.utc)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=timezone.utc))
    axes[-1].set_xlabel("Time (UTC)")
    axes[-1].set_xlim(times[0], times[-1])
    fig.suptitle(f"Trace workload over time ({data['window_seconds']} s windows)")

    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=300)
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    figure = plot_total_trace(
        path=base / "totalTrace.json",
        output=base / "figures" / "total_trace.png",
        show=False,
    )
    print("Saved figures/total_trace.png")
