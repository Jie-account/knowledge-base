# 大模型推理

本目录按内容职责组织大模型推理知识。每篇正文承担一个相对独立的主题，文档之间通过关联链接建立阅读路径，避免重复维护同一段解释。

## 文档索引

| 文档名 | 标题 | 内容概要 |
|---|---|---|
| [Prefill与Decode.md](Prefill与Decode.md) | Prefill 与 Decode | 解释一次大语言模型请求如何经历 Prefill 和 Decode 两个阶段，说明两者分别处理什么内容、为什么一个更依赖 GPU 计算能力而另一个更依赖显存带宽，并总结两阶段对首字延迟和持续生成速度的影响。 |
| [Continuous-Batching与请求调度.md](Continuous-Batching与请求调度.md) | Continuous Batching 与请求调度 | 解释推理引擎如何让请求进入等待队列、加入运行批次、持续生成并最终退出，重点说明连续批处理相对静态批处理的变化，以及并发请求数、单步 Token 预算和 KV Cache 显存如何共同限制调度。 |
| [TTFT与TPOT.md](TTFT与TPOT.md) | TTFT 与 TPOT | 解释流式响应中 TTFT、TPOT 和 ITL 的测量对象、起止时间和计算方式，结合具体时间线说明路由、排队、Prefill、Decode 与网络传输如何影响指标，并整理有效 Token 判定和短输出请求统计中的常见口径问题。 |
| [Chunked-Prefill与Stall-free-Batching.md](Chunked-Prefill与Stall-free-Batching.md) | Chunked Prefill 与 Stall-free Batching | 解释长 Prompt 为什么会阻塞正在 Decode 的请求，以及 Sarathi-Serve 如何利用 Decode 阶段的算力余量，通过分块预填充、Token Budget 和分级调度降低生成停顿，同时分析过度切块带来的显存读取、固定开销和 Tile 对齐代价。 |

## 维护约定

新增内容先判断所属职责，再补充到对应正文。一个主题需要同时覆盖多个职责时，优先拆成独立文档，并在本页补充索引。

同一段完整解释只保留在一个正文中，其他文档通过链接引用。`Prefill、Decode与Continuous-Batching.md` 保留为旧链接兼容入口，不纳入主题正文索引。
