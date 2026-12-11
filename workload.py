import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from fractions import Fraction
from pathlib import Path
from statistics import median


def instant(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Timestamp needs an explicit UTC offset")
    return dt.astimezone(timezone.utc)


def workload(path, start, seconds, cfg=None):
    groups = {}
    # 设置时间窗口
    start = instant(start)
    end = start + timedelta(seconds=seconds)

    # 读取指定文件
    reader = gzip.open if str(path).endswith(".gz") else open
    with reader(path, "rt", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            # 筛选条件 1: 筛选指定时间窗口
            if not start <= instant(row["TIMESTAMP"]) < end:
                continue

            # 分类属性：图片数量、输入序列长度、输出序列长度
            n, ctx, out = (int(row[k]) for k in ("NumImages", "ContextTokens", "GeneratedTokens"))
            # 过滤不合法样本
            if min(n, ctx, out) < 0 or n > ctx:
                raise ValueError(f"Invalid request: {row}")
            # 分类
            name = ("text", "one_image", "multi_image")[min(n, 2)]
            # n 表示一张图像至少分配一个视觉 token, 3*ctx//4 表示视觉 token 至少为总 token 的 75%, cfg["image_tokens"] * n 表示一张图片最多 cfg["image_tokens"] 个视觉 token
            # total_v = min(max(n, 3*ctx//4), cfg["image_tokens"] * n)            # 见 ./docs/workload.md 文件
            total_v = min(max(n, 3*ctx//4), 576 * n)
            groups.setdefault(name, []).append((n, ctx-total_v, total_v, out))

    count = sum(map(len, groups.values()))
    classes = []
    # 按照类别名称排序, 确保输出顺序固定
    for name, rows in sorted(groups.items()):
        centers = [median(col) for col in zip(*rows)]
        n, txt, v, out = min(rows, key=lambda r: sum(abs(x-y)/max(1,y) for x,y in zip(r,centers)))
        base, extra = divmod(v,n) if n else (0,0)
        images = [base+1]*extra + [base]*(n-extra)
        classes.append(dict(name=name,
                            count=len(rows),
                            rate=Fraction(len(rows), seconds),
                            weight=Fraction(len(rows), count),
                            text=txt,
                            images=images,
                            out=out))
        # classes.append(dict(name=name, count=len(rows), rate=Fraction(len(rows), seconds),
        #                     weight=Fraction(len(rows),count), text=txt, images=images, out=out,
        #                     **cfg["classes"][name]))
    return classes


def total_trace(path, seconds=600, output="totalTrace.json"):
    """读取完整 CSV / CSV.GZ，将窗口负载写入 JSON 并返回统计结果。

    窗口以 Unix epoch (UTC) 为基准对齐，采用左闭右开区间。
    从首条记录所在窗口到末条记录所在窗口连续输出，空窗口补零。
    request_rate = 窗口请求数 / seconds，单位为请求/秒。
    total_tokens = 窗口内所有请求的 ContextTokens + GeneratedTokens 之和。
    ContextTokens 直接使用日志原值，已包含视觉部分。
    首尾也按完整 seconds 秒统计；空文件（有表头）输出空 windows。
    """
    if type(seconds) is not int or seconds <= 0:
        raise ValueError("seconds must be a positive integer")

    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    interval = timedelta(seconds=seconds)
    buckets = defaultdict(lambda: [0, 0, 0])
    reader = gzip.open if str(path).endswith(".gz") else open
    with reader(path, "rt", newline="", encoding="utf-8-sig") as stream:
        records = csv.DictReader(stream)
        required = {"TIMESTAMP", "ContextTokens", "GeneratedTokens"}
        if not required.issubset(records.fieldnames or []):
            raise ValueError(f"Trace must contain columns: {sorted(required)}")
        for row in records:
            try:
                timestamp = instant(row["TIMESTAMP"])
            except ValueError:
                # 兼容 Python 3.10 读取 trace 中 .76Z 等小数秒格式。
                timestamp = datetime.strptime(
                    row["TIMESTAMP"], "%Y-%m-%dT%H:%M:%S.%f%z"
                ).astimezone(timezone.utc)
            ctx, out = (int(row[k]) for k in ("ContextTokens", "GeneratedTokens"))
            if min(ctx, out) < 0:
                raise ValueError(f"Invalid request: {row}")
            start = epoch + ((timestamp - epoch) // interval) * interval
            totals = buckets[start]
            totals[0] += 1
            totals[1] += ctx
            totals[2] += out

    windows = []
    start = min(buckets) if buckets else epoch
    last = max(buckets) if buckets else epoch - interval
    while start <= last:
        count, inputs, outputs = buckets.get(start, [0, 0, 0])
        windows.append(dict(
            start=start.isoformat().replace("+00:00", "Z"),
            end=(start + interval).isoformat().replace("+00:00", "Z"),
            request_count=count,
            request_rate=count / seconds,
            input_tokens=inputs,
            output_tokens=outputs,
            total_tokens=inputs + outputs,
        ))
        start += interval
    result = dict(
        source=str(path),
        window_seconds=seconds,
        timezone="UTC",
        total_requests=sum(row["request_count"] for row in windows),
        total_tokens=sum(row["total_tokens"] for row in windows),
        windows=windows,
    )
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    base = Path(__file__).resolve().parent

    # 1. 分析整个 trace 文件
    # result = total_trace(
    #     path=base / "data" / "AzureLMMInferenceTrace_multimodal.csv",
    #     seconds=600,
    #     output=base / "totalTrace.json",
    # )
    # print(f"Saved {result['total_requests']} requests in {len(result['windows'])} windows to totalTrace.json")

    # 2. 分析不同负载场景
    import os
    low_workload_classes = workload(
        path=os.path.join(base, "data", "AzureLMMInferenceTrace_multimodal.csv"),
        start="2024-10-20T07:10:00Z",
        seconds=600
    )
    print(low_workload_classes)

    media_workload_classes = workload(
        path=os.path.join(base, "data", "AzureLMMInferenceTrace_multimodal.csv"),
        start="2024-10-21T08:00:00Z",
        seconds=600
    )
    print(media_workload_classes)

    high_workload_classes = workload(
        path=os.path.join(base, "data", "AzureLMMInferenceTrace_multimodal.csv"),
        start="2024-10-15T18:30:00Z",
        seconds=600
    )
    print(high_workload_classes)