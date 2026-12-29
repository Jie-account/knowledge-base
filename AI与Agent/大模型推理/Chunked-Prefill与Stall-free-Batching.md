# Chunked Prefill 与 Stall-free Batching（Sarathi-Serve 无停顿分块调度）

> 前置基础：[Prefill 与 Decode](Prefill与Decode.md) 介绍推理的两个阶段，[Continuous Batching 与请求调度](Continuous-Batching与请求调度.md) 介绍连续批处理的执行流程，[TTFT、TPOT 与 ITL](TTFT、TPOT与ITL.md) 说明 TTFT、TPOT 和 ITL 的测量口径。

这篇笔记聚焦 **Sarathi-Serve（OSDI'24）** 论文的核心机理：它从 GPU 硬件耗时公式出发，解释为什么传统连续批处理（早期 vLLM、Orca）仍会在高吞吐下把正在生成的请求卡死，以及如何通过 **Chunked-Prefills（分块预填充）+ Stall-free Batching（无停顿批处理）** 打破“吞吐与延迟二选一”的死结。

---

## 一、硬件底层定量直觉：Roofline 模型与“算术强度富余”

在 LLM 推理中，线性层（Linear Layers，即输入与模型权重做矩阵乘法）占据了绝大部分执行时间（即使在较长序列下仍超过 80%）。GPU 执行矩阵乘法核函数时，会通过流水线让“从显存（HBM）搬运数据”与“片上数学计算”高度并发重叠，因此一次算子执行的总耗时可近似表示为：

$$T = \max(T_{\text{math}}, T_{\text{mem}})$$

- **$T_{\text{math}} < T_{\text{mem}}$（Memory-bound，显存带宽受限）**：耗时卡在从 HBM 搬运数据上，GPU 算力单元大量空转，算术强度（FLOPs/Byte）低；
- **$T_{\text{math}} > T_{\text{mem}}$（Compute-bound，计算受限）**：搬运耗时已被计算掩盖，GPU 算力打满，继续增加 Token 数会让总耗时近线性上涨。

### 关键推论：为什么 Decode 批次可以“白嫖”算力？

Decode 阶段每次迭代只处理很少的 Token（每条活跃请求仅 1 个 Token），却必须把整套模型权重从 HBM 读一遍，因此深深处在 **Memory-bound 区间**，存在大量**算术强度富余（Arithmetic Intensity Slack）**。

因为同一批次里的所有 Token **共享同一份模型权重**，只要单轮总 Token 数没有越过临界点，往一个 Decode 批次里顺手塞进一批额外的 Prefill Token 一起算，从 HBM 搬运模型权重的 $T_{\text{mem}}$ 几乎不变，而原本空转的算力刚好被用来消化这部分新增计算，**整轮迭代耗时几乎不会显著增加**。

- **大白话类比**：花 100 ms 从磁盘把一张大表整张扫进内存（$T_{\text{mem}} = 100\text{ ms}$），顺手做 1 次统计要 1 ms，顺手做 100 次统计要 50 ms，总耗时都还是 $\max(50, 100) = 100\text{ ms}$；但若一口气要做 1,000 次统计（$T_{\text{math}} = 500\text{ ms}$），越过临界点后总耗时就会暴涨到 500 ms。
- **论文实测锚点（§3.1, Figure 4 & Figure 6）**：
  - Mistral-7B（单卡 A100）上，**计算 1 个 Decode Token 的线性层耗时几乎等同于计算 128 个 Prefill Token**；
  - LLaMA2-70B（A100 集群）上，单批总 Token 数在 **128～512** 区间内线性层耗时几乎走平，越过临界点（受固定开销影响，实际约 500～600 Token）进入 Compute-bound 后才随 Token 数线性上涨。

---

## 二、为什么已有调度器都会陷入“吞吐 vs 延迟”死结？

论文将传统推理调度器按优先级分为两大阵营，并解剖了它们在面对长输入请求时各自暴露的致命问题（论文 §2.5 & §3.2, Figure 7）：

1. **Decode 优先（请求级批处理，如 FasterTransformer）**
   - 必须等当前批里**所有请求**都完成 Decode 才放新请求进来。
   - **后果**：新请求绝不干扰正在生成的请求（无生成停顿，TBT/ITL 极稳），但早结束的请求白占槽位、Batch 持续萎缩，**系统吞吐极低**且新请求 TTFT 恶化。
2. **Prefill 优先（迭代级连续批处理，如早期 vLLM、Orca）**
   - 只要显存有空就迫不及待先调度新请求的 Prefill，以便尽快把后续 Decode 的 Batch 垫大、推高吞吐。
   - **后果**：一旦出现长 Prompt，必然引发 **Generation Stall（生成停顿）**，拉爆正在吐字请求的尾延迟（TBT/ITL）：
     - **早期 vLLM（纯批次模式）**：单轮迭代只能全跑 Prefill 或全跑 Decode。长 Prefill 进来时，所有正在 Decode 的请求被直接暂停，直到长 Prefill 全部算完才恢复（论文 Figure 1a 实测单次停顿可达数秒）；
     - **Orca（无切块混合批模式）**：虽然支持把 Prefill 和 Decode 塞进同一轮迭代一起跑，但未对长 Prefill 切片，导致这一整轮混合迭代长达数秒，同批里的 Decode 请求照样被硬生生拖慢数秒才吐出下一个字（论文 Figure 9 实测 TBT 最高可暴涨 **28.3×**）。

---

## 三、Sarathi-Serve 核心机制：Chunked-Prefills + Stall-free Batching

为了同时拿到高吞吐与低尾延迟，Sarathi-Serve 提出两项紧耦合机制：

1. **Chunked-Prefills（分块预填充）**：把几千到数万 Token 的长 Prompt 拆成若干等计算量的小块，跨多轮迭代逐步消化；每一块既足够填满 Decode 批次的算术强度富余，又不至于让单轮耗时失控。
2. **Stall-free Batching（无停顿批处理）**：根据业务延迟目标（TBT/ITL SLO）预先标定每轮迭代允许的最大 Token 数——**Token Budget（$\tau$）**，然后每轮严格按**三级优先级**往批次里装 Token。

### 1. 三级优先级排班伪代码（对应论文 Algorithm 3）

```python
# Sarathi-Serve 单轮迭代排班示意（核心：Token Budget 封顶 + 三级优先级）
def schedule_one_iteration(running_batch, waiting_queue, token_budget):
    used_tokens = 0
    next_batch = []

    # 第一优先级：装入全部正在 Decode 的请求（每条仅占 1 Token，保证每轮不断流）
    for req in running_batch:
        if req.is_prefill_complete:
            next_batch.append((req, 1))
            used_tokens += 1

    # 第二优先级：装入切到一半、尚未完成 Prefill 的在途请求（吃剩余预算）
    for req in running_batch:
        if not req.is_prefill_complete and used_tokens < token_budget:
            chunk = min(req.remaining_prefill_tokens, token_budget - used_tokens)
            next_batch.append((req, chunk))
            used_tokens += chunk

    # 第三优先级：仍有剩余预算且显存充足时，从等待队列准入新请求并按余量切块
    while waiting_queue and used_tokens < token_budget and can_allocate_kv(waiting_queue[0]):
        new_req = waiting_queue.pop(0)
        chunk = min(new_req.remaining_prefill_tokens, token_budget - used_tokens)
        next_batch.append((new_req, chunk))
        used_tokens += chunk

    return next_batch
```

### 2. 带因果的排班推演示例

假设实例配置 `Token Budget = 1024`，当前已有 **24 条正在 Decode 的请求**、**1 条半截 Prefill 请求 R1（还剩 2,500 Token 未算）**，此时新到达一条 **请求 R2（需 Prefill 1,000 Token）**（假设 3 轮内 Decode 未结束且显存够用）：

- **第 1 轮**：装入 `24 Decode`（占 24）+ `R1 切片 1000`（R1 剩 1,500）→ 预算打满，**R2 本轮无法上车**；
- **第 2 轮**：装入 `24 Decode` + `R1 切片 1000`（R1 剩 500）→ 预算打满，**R2 仍无法上车**；
- **第 3 轮**：装入 `24 Decode` + `R1 剩余 500`（R1 完成 Prefill 并吐出首字）→ 还剩 `500` 预算，**R2 终于开始算第一块 `500` Token**（第 4 轮算完剩余 `500` 后才吐出首字）。

**工程直觉启示**：
- 一方面，24 条 Decode 每一轮都稳定推进，彻底消除了整段生成停顿；
- 另一方面，即使实例的**等待队列为空、在途请求数相同**，只要实例内挂着大规模“半截 Prefill”，它会在第二优先级连续霸占多轮预算，直接把新请求挡在门外——评估实例负载时，**在途请求的阶段占比（Decode vs Prefill）**与**未完成 Prefill 的剩余 Token 量**远比单纯看“在途请求数”更关键。

---

## 四、Token Budget 的确定与过度切块的三大隐性代价（§4.3）

单从压低 TBT/ITL 看，`Token Budget` 越小每轮迭代越快；但切得过碎会引发三类硬件与系统开销：

1. **GPU 利用率下降与固定开销放大**
   - 分块太小会重新跌回 Memory-bound 区间，算力吃不满；同时切块次数增多，GPU 核函数启动（Kernel Launch）等固定调度开销随之放大。
2. **Attention 阶段反复重读前序分块的 KV Cache（显存读放大）**
   - 计算第 $k$ 块的自注意力时，必须从 HBM 回读第 $1 \dots k-1$ 块刚算好存进显存的 KV Cache。
   - 若将一段长 Prompt 切成 $N$ 块：第 1 块 KV Cache 会被重复读取 $N - 1$ 次，第 2 块被读取 $N - 2$ 次……总数学计算量不变，但 **Attention 阶段的 HBM 显存读取量随切块数呈平方级（$O(N^2)$）增长**。
3. **Tile 量化效应（Tile-quantization）**
   - GPU 执行矩阵乘法时会将矩阵按固定大小的 **Tile（分块）** 分配给不同线程块并行计算。若单轮 Token 数无法整除硬件 Tile 尺寸，尾部线程块会产生大量无效填充计算。
   - 论文实测在部分场景下，将 Chunk 大小设为 **`257`** 相比 **`256`** 会让 Prefill 耗时暴涨 **32%**——这也是生产环境配置 `max_num_batched_tokens` 时通常选用 `256 / 512 / 1024 / 2048` 等规整值的原因。

---

## 五、三个容易混淆的点（回顾必看）

1. **批处理共享模型权重与前缀缓存共享 KV 的区别**
   - **模型权重共享**：同一模型的请求可以通过批处理共同使用模型权重，摊薄权重读取成本。即使请求的输入内容完全不同，也可以获得这种收益。
   - **KV Cache 共享**：当多个请求具有相同前缀且缓存条件满足时，推理引擎可以让它们共同引用相同的物理 KV Block，减少重复计算和重复存储。
   - **注意力计算**：即使多个请求共享了相同的历史 KV，它们的新 Token 仍然需要使用各自的 Q，与历史 K、V 完成对应的注意力计算。

   Sarathi-Serve 中 Decode 与 Prefill 混合批处理所利用的主要是模型权重读取的摊薄和 GPU 算力余量。前缀缓存则通过复用已有 KV，进一步减少重复计算。两种优化可以同时存在。

2. **支持混合批处理（Orca）≠ 消除了生成停顿**
   - 只要不给单轮 Prefill 切片设上限，把完整长 Prompt 与 Decode 混在同一批里照样会把单步迭代拉到数秒；真正消除停顿的关键是 **Chunked-Prefill + Token Budget 封顶**。
3. **开启了 Chunked-Prefill ≠ 长 Prefill 对正在 Decode 的请求完全零影响**
   - 切块只是把“单次卡死数秒的极端 ITL 尖刺”压平到可控的 SLO 红线以内；如果持续涌入大量待重算 Prefill，每轮迭代都会被顶满到 `Token Budget` 上限，正在 Decode 的请求在连续几十轮里都会跑在较慢的单步耗时上，TPOT 仍会明显抬升。

---

## 六、一句话速查对比

| 调度策略 / 代表系统 | 批次构造与优先级 | Generation Stall | 吞吐表现 | 核心权衡 |
|---|---|---|---|---|
| **FasterTransformer** | 请求级批处理，Decode 优先 | 无 | 低 | 保 TBT 流畅度，牺牲并发吞吐 |
| **早期 vLLM** | 迭代级纯批次，Prefill 优先 | 严重（暂停 Decode） | 高 | 长 Prefill 直接卡死在跑 Decode |
| **Orca** | 迭代级混合批，无切块 Prefill 优先 | 严重（单轮混合批极重） | 高 | 混跑但未切块，TBT 可暴涨数十倍 |
| **Sarathi-Serve** | 迭代级混合批，**Chunked-Prefill + Token Budget** | 消除（单步耗时有上界） | 高 | 在 TBT 上界与切块 KV 读放大/Tile 对齐间权衡 $\tau$ |

- **一句话口述**：Sarathi-Serve 利用 Decode 处于 Memory-bound 时的算力富余，通过“Token Budget 封顶 + 三级优先级（Decode → 半截 Prefill → 新请求）”把长 Prefill 切块搭便车塞进 Decode 批次，在消除生成停顿的同时维持高吞吐；但预算切得过碎会触发算力浪费、前序 KV Cache 平方级重读与 Tile 量化惩罚。

---

## 延伸阅读

- 站内关联：[Prefill 与 Decode](Prefill与Decode.md)｜[Continuous Batching 与请求调度](Continuous-Batching与请求调度.md)｜[TTFT、TPOT 与 ITL](TTFT、TPOT与ITL.md)
- [PagedAttention 与 KV Block 管理](PagedAttention与KV-Block管理.md)（物理块共享、缓存回收及 KV Block 与 Prefill Chunk 的区别）
- 原文论文（USENIX OSDI'24）：[Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- 开源实现：[microsoft/sarathi-serve](https://github.com/microsoft/sarathi-serve)
