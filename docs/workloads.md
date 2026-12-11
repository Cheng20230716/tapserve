## workload 执行结果

### Trace 文件分析结果

衡量 workload 的两个指标如下：

- `input tokens + output tokens`
- `request arrival rate`

结果文件：

- `totalTrace.json`
- `./figure/total_trace.png`
- `./figure/total_trace.svg`

筛选后，低、中、高三种负载场景的选取结果如下：

|负载|start_time|请求数|请求到达率（req/s）|输入 + 输出 token 总数|到达率分位/token 总数分位|
|:-----|:-----|:-----|:-----|:-----|:-----|
|低	|2024-10-20T07:10:00Z	|412	|0.687	|1,126,111|10.3% / 10.8%|
|中	|2024-10-21T08:00:00Z	|1,021	|1.702	|2,471,721	|49.8% / 50.4%|
|高	|2024-10-15T18:30:00Z	|1,568	|2.613	|7,248,292	|91.3% / 93.4%|