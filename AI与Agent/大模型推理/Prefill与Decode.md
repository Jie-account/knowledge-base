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

## 二、Prefill 与 Decode 为什么会相互影响？

长输入的 Prefill 通常更依赖 GPU 算力，小批量 Decode 通常更依赖显存带宽。两者都需要计算和访存。共享 GPU 时，它们既可能利用彼此闲置的资源，提高整体吞吐量，也可能因资源竞争而相互拖慢。

### 1. Prefill 对 Decode 的影响

长输入的 Prefill 可能包含几千甚至几万个 Token，而正在 Decode 的请求需要持续生成后续 Token。

| 调度方式 | 干扰机制 | 影响 |
|---|---|---|
| 分批串行执行 | Decode 等待正在执行的 Prefill 完成 | 产生生成停顿 |
| 混合批处理 | 大量 Prefill Token 拉长整轮迭代耗时 | 同批 Decode 的生成间隔增大 |
| 分块预填充 | 每轮只加入一部分 Prefill Token | 缓解长时间停顿，但仍可能连续多轮拉长生成间隔 |

例如，某请求正常每隔 20 ms 生成一个 Token。若两次 Decode 之间插入一个耗时 120 ms 的 Prefill，忽略其他开销，下一次生成间隔就会达到 140 ms。

### 2. Decode 对 Prefill 的影响

普通自回归解码中，每条请求每轮只处理一个新 Token。但当 256 条请求同时 Decode 时，一轮就需要处理 256 个 Token。

每个 Token 都需要经过模型各层的计算，并访问所属请求的历史 KV Cache。因此，**Decode 的整体负载同时受到活跃请求数量和已有上下文长度的影响。**

| 干扰机制 | 具体原因 | 对 Prefill 的影响 |
|---|---|---|
| 计算资源竞争 | 混合批次增加计算和访存工作量 | 单轮执行耗时可能增加 |
| Token Budget 竞争 | Decode 占用每轮可调度的 Token 额度 | 完成 Prefill 可能需要更多轮次 |
| 调度等待 | 调度器优先执行已有 Decode | Prefill 开始时间可能推迟 |
| KV Cache 空间竞争 | 已有请求持续占用和申请 KV Block | 新请求可能等待显存释放，显存紧张时还可能发生抢占 |

**Token Budget 如何影响 Prefill 的推进速度？**

假设调度器优先安排 Decode，每轮 Token Budget 为 1,024，新请求需要处理 4,096 个未复用输入 Token。期间活跃 Decode 请求数保持不变，每条 Decode 每轮占用一个 Token 额度，显存充足且没有其他 Prefill 请求。剩余预算全部用于该新请求。

| 活跃 Decode 请求数 | 每轮可用 Prefill 预算 | 完成所需轮次 |
|---:|---:|---:|
| 0 | 1,024 | 4 |
| 128 | 896 | 5 |
| 256 | 768 | 6 |
| 512 | 512 | 8 |
| 768 | 256 | 16 |

设待预填充的 Token 数为 $L_{\text{prefill}}$，每轮总预算为 $B_{\text{token}}$，活跃 Decode 请求数为 $N_{\text{decode}}$。当每轮还有剩余预算时，完成 Prefill 所需的轮次为

$$
N_{\text{rounds}} =
\left\lceil
\frac{L_{\text{prefill}}}{B_{\text{token}}-N_{\text{decode}}}
\right\rceil
$$

即使新请求的输入长度和缓存复用量完全相同，已有 Decode 请求数量的差异也可能显著改变 TTFT。轮次增加多少可以从预算算出，实际多等多久还取决于每轮耗时和调度策略。

### 3. 论文实测中的双向干扰

[DistServe（OSDI ’24）§2.3，图 2(b)](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=5) 比较了纯 Decode 批次与加入一个 Prefill 任务后的混合批次执行时间。以下为论文中 13B 模型、1,024 Token 输入实验的读图近似值。

| 批次组成 | 单轮执行耗时 |
|---|---:|
| 单独 Prefill | 120 ms |
| 约 40 条 Decode | 18 ms |
| 约 40 条 Decode + 1 条 Prefill | 132 ms |
| 约 90 条 Decode + 1 条 Prefill | 143 ms |

- **Prefill 拖慢 Decode**。约 40 条 Decode 的批次加入一个 Prefill 后，耗时由 18 ms 增至 132 ms。
- **Decode 拖慢 Prefill**。单独执行约需 120 ms 的 Prefill，加入约 90 条 Decode 后，混合批次耗时增至 143 ms。

图中测量的是这组实验里一次批次的执行耗时。请求从到达到首字还可能经历排队和多轮计算。

### 4. 执行时间与等待时间的区别

即使 Prefill 和 Decode 分批串行执行，同一 GPU 上的资源竞争仍然存在。

~~~text
混合批处理
GPU  [Decode][ Decode + 长 Prefill ][Decode]
                    单轮执行变慢

分批串行执行
GPU  [Decode][     长 Prefill      ][Decode]
                 下一轮 Decode 等待
~~~

前者的干扰主要体现为批次执行时间增加，后者主要体现为等待时间增加。

[Chunked Prefill 与 Stall-free Batching](Chunked-Prefill与Stall-free-Batching.md) 通过分块与调度控制共享 GPU 上的干扰。DistServe 将 Prefill 和 Decode 分配到不同 GPU，解除两个阶段对同一组 GPU 的直接竞争，同时引入跨设备传输 KV Cache 的开销。

---

## 三、速查对照

| 维度 | Prefill（预填充） | Decode（逐词解码） |
|---|---|---|
| **单次处理量** | 全部未复用输入 Token（并行） | 每次仅 1 个新 Token（串行自回归） |
| **硬件瓶颈** | GPU 算力（计算密集） | 显存带宽（搬运权重与 KV Cache） |
| **对应指标** | TTFT（首字延迟） | TPOT / ITL（逐词生成间隔） |
| **对另一阶段的影响** | 可能拉长 Decode 迭代时间或造成生成停顿 | 可能占用计算资源、Token 预算和 KV 显存，延长首字等待 |

- **一句话口述**：长输入的 Prefill 通常更依赖算力，小批量 Decode 通常更依赖显存带宽。把多条请求放在一起算，可以摊薄每条请求读取模型权重的成本。

---

## 延伸阅读

- [KV Cache 与前缀复用](KV-Cache与前缀复用.md)（历史中间结果的保存、复用条件及注意力读取成本）
- [Continuous Batching 与请求调度](Continuous-Batching与请求调度.md)（多条请求如何在同一批次中推进）
- [TTFT、TPOT 与 ITL](TTFT、TPOT与ITL.md)（首字延迟与后续生成间隔的测量口径）
- [Chunked Prefill 与 Stall-free Batching](Chunked-Prefill与Stall-free-Batching.md)（长输入如何分多轮处理）
- DistServe（OSDI'24）：[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)（剖析同卡 Prefill-Decode 干扰及 PD 分离架构）
