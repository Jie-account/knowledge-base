# 大模型推理

本目录按内容职责组织大模型推理知识。每篇正文承担一个相对独立的主题，文档之间通过关联链接建立阅读路径，避免重复维护同一段解释。

## 文档索引

| 文档名 | 标题 | 内容概要 |
|---|---|---|
| [Prefill与Decode.md](Prefill与Decode.md) | Prefill 与 Decode | 解释大语言模型推理中 Prefill 与 Decode 的计算特征和硬件瓶颈，结合批处理、Token Budget、调度等待及 KV Cache 显存竞争，说明两个阶段如何相互影响，以及这种干扰如何反映在首字延迟和持续生成速度上。 |
| [KV-Cache与前缀复用.md](KV-Cache与前缀复用.md) | KV Cache 与前缀复用 | 从注意力计算中的 Q、K、V 出发，解释 KV Cache 保存的内容、单请求内部复用与跨请求前缀复用的原理，以及相同前缀、预计复用量与实际命中量之间的区别，并通过数值案例说明缓存命中后仍然存在的历史上下文读取与注意力计算开销。 |
| [PagedAttention与KV-Block管理.md](PagedAttention与KV-Block管理.md) | PagedAttention 与 KV Block 管理 | 从 KV Cache 显存占用和连续分配产生的内外部碎片出发，解释分页管理、逻辑块与物理块映射、块表及前缀共享机制，结合 vLLM V1 的实现和完整算例说明整块匹配、引用计数、空闲队列、LRU 淘汰与显存分配之间的关系。 |
| [Continuous-Batching与请求调度.md](Continuous-Batching与请求调度.md) | Continuous Batching 与请求调度 | 解释推理引擎如何让请求进入等待队列、加入运行批次、持续生成并最终退出，重点说明连续批处理相对静态批处理的变化，以及并发请求数、单步 Token 预算和 KV Cache 显存如何共同限制调度。 |
| [TTFT、TPOT与ITL.md](TTFT、TPOT与ITL.md) | TTFT、TPOT 与 ITL | 用两条平均速度相同的流式请求说明首字等待、平均生成速度与局部停顿的区别，结合多词元数据块解释逐词间隔的测量边界，以及按请求和按间隔统计时分母的差异。 |
| [Chunked-Prefill与Stall-free-Batching.md](Chunked-Prefill与Stall-free-Batching.md) | Chunked Prefill 与 Stall-free Batching | 解释长 Prompt 为什么会阻塞正在 Decode 的请求，以及 Sarathi-Serve 如何利用 Decode 阶段的算力余量，通过分块预填充、Token Budget 和分级调度降低生成停顿，同时分析过度切块带来的显存读取、固定开销和 Tile 对齐代价。 |
| [推理响应中的Usage字段.md](推理响应中的Usage字段.md) | 推理响应中的 Usage 字段 | 解释大模型推理接口中 `usage` 统计对象的核心字段（输入、输出、总计、前缀缓存命中与思考 Token）、流式响应中的返回时机，以及它在逻辑输入与实际计算量区分、事后统计边界和延迟测量中的常见误区。 |

## 维护约定

新增内容先判断所属职责，再补充到对应正文。一个主题需要同时覆盖多个职责时，优先拆成独立文档，并在本页补充索引。

同一段完整解释只保留在一个正文中，其他文档通过链接引用。
