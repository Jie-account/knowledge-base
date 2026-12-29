# Prefill 与 Decode

大语言模型（LLM）生成一段文本时，先用 **Prefill（预填充）** 处理输入上下文，生成第一个输出 Token，再用 **Decode（逐词解码）** 逐个生成后续 Token。下面以未分块的常规自回归推理为例，对比两个阶段的计算特征。

---

## 一、推理的两阶段：Prefill 与 Decode

由于 LLM 本身是无状态的，多轮对话或长上下文场景下，即便本轮新问题只有几十个 Token，客户端也会把 `System Prompt + 历史对话 + 上下文片段 + 新问题` 全部拼在一起发给模型。请求进入 GPU 后，推理引擎按两阶段推进：

### 1. Prefill（预填充）= 算首字，计算密集型

- **做什么**：将本次**尚未缓存复用**的全部输入 Token（例如 20,000 个）**一次性并行**送进模型做前向计算，算出这些输入 Token 对应的注意力中间状态（存入 KV Cache），并产出**第 1 个输出 Token**。
- **大白话类比**：像数据库执行一次**大表扫描 + 复杂聚合**。输入量从 1,000 涨到 20,000 时，计算量急剧上升，很容易瞬间把 GPU 算力（FLOPS）打满。
- **性能影响**：Prefill 是**首字延迟（TTFT，Time To First Token）**中的计算环节。用户等到首字的时间还包括排队和网络传输等耗时。

### 2. Decode（逐词解码）= 吐后续字，显存带宽密集型

- **做什么**：进入自回归循环——每次迭代**只输入刚刚生成的 1 个新 Token**，预测下一个 Token，循环往复直到吐出结束符（EOS）或达到最大输出长度。
- **为什么瓶颈在显存带宽而非算力**：每生成区区 1 个 Token，GPU 都要把**整套模型权重（几十到上百 GB）+ 当前请求全部历史 Token 的 KV Cache** 从显存（HBM）搬进计算单元读一遍。算这 1 个 Token 本身几乎用不完算力，GPU 绝大部分时间都在“等数据从显存搬过来”。
- **大白话类比**：像一个后端接口逻辑只算 `a + b`，但每次调用都要把内存里 100GB 大对象完整扫一遍——瓶颈完全卡在内存带宽。
- **关键推论（批处理的物理动机）**：同一模型的多个请求可以在一次批处理中共享模型权重的读取成本。在显存带宽受限且批次规模较小时，一次处理多条请求的线性层耗时可能与处理单条请求接近，因此可以通过批处理摊薄每条请求的权重搬运成本。
  随着批次规模和上下文长度增加，各请求需要访问的历史 KV 数据也会增加，Attention 计算和 KV 读取可能逐渐成为新的瓶颈。
- **性能影响**：决定流式输出的逐字流畅度，即**平均每词生成间隔（TPOT）**与**相邻词元间隔（ITL）**。

---

## 二、速查对照

| 维度 | Prefill（预填充） | Decode（逐词解码） |
|---|---|---|
| **单次处理量** | 全部未复用输入 Token（并行） | 每次仅 1 个新 Token（串行自回归） |
| **硬件瓶颈** | GPU 算力（计算密集） | 显存带宽（搬运权重与 KV Cache） |
| **对应指标** | TTFT（首字延迟） | TPOT / ITL（逐词生成间隔） |

- **一句话口述**：长输入的 Prefill 通常更依赖算力，小批量 Decode 通常更依赖显存带宽。把多条请求放在一起算，可以摊薄每条请求读取模型权重的成本。

---

## 延伸阅读

- [KV Cache 与前缀复用](KV-Cache与前缀复用.md)（历史中间结果的保存、复用条件及注意力读取成本）
- [Continuous Batching 与请求调度](Continuous-Batching与请求调度.md)（多条请求如何在同一批次中推进）
- [TTFT、TPOT 与 ITL](TTFT、TPOT与ITL.md)（首字延迟与后续生成间隔的测量口径）
- [Chunked Prefill 与 Stall-free Batching](Chunked-Prefill与Stall-free-Batching.md)（长输入如何分多轮处理）
- DistServe（OSDI'24）：[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)（剖析同卡 Prefill-Decode 干扰及 PD 分离架构）
