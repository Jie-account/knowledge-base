# Continuous Batching 与请求调度

连续批处理允许推理引擎在每轮 GPU 迭代前调整批次。已完成的请求可以退出，排队中的请求在资源允许时加入。每条请求先通过 Prefill 处理输入、生成首个 Token，再通过 Decode 逐步生成后续 Token。

---

## 一、Continuous Batching（连续批处理）的执行流程

### 1. 为什么需要连续批处理？

- **早期 Static Batching（静态批处理）**：像凑齐 8 个人才发车的大巴，必须等**输出最长的那条请求**彻底结束，整批才能释放槽位、接下一批。早吐完的请求空占显存，新请求只能在外面干等。
- **现代 Continuous Batching（迭代级连续批处理）**：像**每一站（每生成 1 个 Token 的一次 GPU 迭代）都能随时上下客的地铁**。哪条请求吐出结束符，下一轮迭代立刻释放槽位与显存；等待队列里的新请求无需等整批结束，只要资源有余量，下一轮迭代就能直接加入正在运行的批次（Running Batch）。

### 2. 一条请求的完整生命周期与时间线

```text
t0                  t1                               t2                              t3
|---- 路由/接入 ----|-------- 实例侧首字前等待 --------|---------- 逐词生成 (Decode) ----------|
请求进入系统        到达推理实例                      首个有效 Token                  最后一个有效 Token
                   │                                 │                               │
                   │  1. 进入 Waiting Queue 排队      │  Token 2   Token 3  ... Token K│
                   │     (检查三道准入上限)            │   ├─ITL─┤   ├─ITL─┤          │
                   │  2. 前缀缓存匹配 / 加载           │  留在 Running Batch 持续迭代  │
                   │  3. Prefill 计算(未复用段，       │  *正常情况不再退回等待队列     │
                   │     可能按 Chunk 分多次迭代完成)  │  *极端显存耗尽时可能触发       │
                   │  4. 采样并流式返回第 1 个 Token   │   Preemption 踢回等待队列      │
                   └─────────────────────────────────┘                               │
|<=============== TTFT (首字延迟 = t2 - t0) ===============>|<==== 生成阶段 (t3 - t2) ====>|
```

按时间顺序拆解，推理引擎调度器在**每一次 GPU 迭代（Step）**前都会执行类似的闭环：

1. **接收与准入（Waiting Queue → Running Batch）**：新请求先进入等待队列。调度器检查并发请求数、单步 Token 预算与空闲 KV Cache 显存是否充足；满足条件即放行进入 Running Batch，否则继续排队。
2. **执行 Prefill**：对未命中缓存的输入 Token 做前向计算并写入 KV Cache。若开启 **Chunked Prefill（分块预填充）**，超长输入会被切成多块（例如每块 ~2,000 Token），跨越多次迭代逐步算完，直到最后一个块算完并吐出第 1 个输出 Token。
3. **顺势转入持续 Decode**：吐出第 1 个 Token 时，该请求已在 Running Batch 中并占好 KV Cache，下一次迭代直接携带刚生成的 1 个 Token 继续做 Decode，直至遇到 EOS 或长度上限。
4. **退出或显存抢占**：
   - **正常结束**：释放并发名额与 KV Cache 显存（支持前缀缓存的引擎会将对应 KV Block 标记为可复用的空闲缓存块，按 LRU 等策略淘汰）。
   - **显存耗尽抢占（Preemption）**：若所有正在 Decode 的请求越吐越长导致空闲 KV Block 彻底耗尽，调度器会挑出部分活跃请求（通常按后进先出）踢回等待队列，回收其显存让其余请求先跑完。

### 3. 连续批处理的三道容量上限

以主流推理引擎（如 vLLM）为例，连续批处理并非无上限塞入请求，而是由三道闸门共同约束：

1. **最大并发请求数（如 `max_num_seqs`）**：Running Batch 允许同时活跃的请求条数硬上限（类比后端线程池 `maxPoolSize`）。
2. **单次迭代最大 Token 预算（如 `max_num_batched_tokens`）**：单次 GPU 前向计算中，所有请求加起来最多能塞多少个 Token（开启 Chunked Prefill 时的核心预算参数）。生产配置通常保证 `单步 Token 预算 >= 最大并发请求数`，以确保每条活跃 Decode 请求在每次迭代至少能分到 1 个 Token 额度。
3. **KV Cache 显存容量上限（动态天花板）**：GPU 显存中可供分配的 KV Block 总量。在数万至十万 Token 的长上下文场景下，往往远未触及请求数上限，就会先撞上单步 Token 预算或 KV 显存上限。

---

## 二、常见误区与易混辨析（回顾必看）

### 1. 误区：连续批处理中，Prefill 和 Decode 不能同时进行
- **准确事实**：**可以同时进行，而且这是现代引擎开启 Chunked Prefill 后的常规做法**；不过需要区分两种调度模式：
  - **早期交替模式（未开 Chunked Prefill）**：同一次 GPU 迭代里要么只跑 Prefill、要么只跑 Decode（通常 Prefill 优先）。新来一个 40,000 Token 的长请求时，所有正在 Decode 的请求会被暂停数秒，出现明显的**生成停顿（Generation Stall）**。
  - **现代混合模式（Chunked Prefill，源自 Sarathi-Serve）**：同一次迭代把 Decode 与 Prefill 切片拼成同一个**混合批次（Hybrid Batch）**并行计算。例如单步预算为 `2,048` Token、当前有 `16` 条正在 Decode 的请求，引擎先给它们分 `16` 个 Token，再用剩余的 `2,032` 个额度切出新请求的 1 块 Prefill Token，把这 `16 + 2,032 = 2,048` 个 Token 拼成一个大矩阵送进 GPU。
- **为什么 GPU 能混算？** 对占开销主体的线性层（乘模型权重矩阵）而言，GPU 不区分 Token 来自 Prefill 还是 Decode，全部拼在一起**共享同一次模型权重读取**（业内常称“搭顺风车 / Piggybacking”），顺带吃掉纯 Decode 阶段闲置的算力；仅在 Attention 层再各自查 KV Cache 或做因果自注意力。
- **代价**：混跑把“单次卡死数秒”摊平为“连续多步略微变慢”，并未彻底消除互相干扰——混入大量 Prefill 切片后，每步迭代耗时仍会拉长，正在 Decode 的请求 TPOT/ITL 依然会被推高。

### 2. 误区：做完 Prefill 进入 Running Batch 后，后续 Decode 就再也不用排队了
- **准确事实**：**正常情况下确实一直留在 Running Batch 直到结束，但在 KV Cache 显存耗尽触发抢占（Preemption）时，会真的被踢回等待队列重新排队。**
- **因果机制**：推理开始前不知道每条请求最终会输出多少字。随着 Running Batch 里多条请求越吐越长、不断申请新 KV Block，一旦空闲显存彻底分完，引擎只能像操作系统内存吃紧触发 **Swap Out / 挂起** 一样，将部分正在 Decode 的请求踢回等待队列（通常插在队头优先恢复），先保住其他请求跑完释放显存。
- **恢复方式**：重新出队后，要么 **Recompute（重算，现代引擎更常用）**——把原始输入与已生成片段拼起来重新做一遍 Prefill；要么 **Swap（换出/换回）**——事先把 KV Cache 拷到 CPU 内存再拷回 GPU。两种方式都会造成显著的 ITL 尖刺。
- **顺带辨析**：即便没被抢占回队，正在 Decode 的请求仍可能因为同卡来了长 Prefill 而“单步变慢”或“被暂缓几轮迭代”，这属于算力/批次竞争，不等同于退回等待队列。

### 3. 误区：连续批处理没有并发上限，或达到上限后会把正在 Decode 的任务挤掉
- **准确事实**：**存在前述三道明确上限，且前两道上限主要拦“新请求准入”，不会踢走正在 Decode 的任务；只有撞上第三道 KV 显存上限且仍分不出新块时，才会动到正在 Decode 的任务。**
  - 撞到 `max_num_seqs`：正在 Decode 的照常跑完，新请求在 Waiting Queue 等空位。
  - 撞到 `max_num_batched_tokens`：优先保障 Running 里每条 Decode 拿到 1 个 Token 额度继续推进，被截断或延后到后续迭代的是新请求的 Prefill 切片。
  - 撞到 KV Cache 显存上限：先停止放新请求进 Running Batch；若单靠已有 Decode 增长仍耗尽显存，再触发 Preemption 踢出部分 Decode 请求。

### 4. 误区：有了连续批处理，新请求来了直接插进去算就行、几乎不需要排队
- **准确事实**：只有**请求数未满 + 单步 Token 预算有余 + KV 显存够放新请求**时，新任务才能在下一轮迭代（几十毫秒内）直接搭车进入批处理；**一旦实例忙起来，新任务照样会在 Waiting Queue 长时间排队。**
- **典型排队示例**：某实例单步预算 `2,048` Token，刚进来 2 条各 50,000 Token 的长请求，仅消化这 2 条的 Prefill 就需要约 50 轮迭代（数秒钟）并持续占满每步预算；此时第 3 条新请求虽然处于连续批处理引擎下，依然会被挡在等待队列外干等数秒。同样，即使当前没人做 Prefill，如果显存暂时放不下新请求的上下文 KV，也必须排队等老请求结束释放显存。

---

## 三、连续批处理三道上限触顶行为

| 触顶上限 | 正在 Decode 的请求 | 等待队列里的新请求 |
|---|---|---|
| **最大并发请求数** (`max_num_seqs`) | 照常继续 Decode | 排队等老请求退出腾名额 |
| **单步 Token 预算** (`max_num_batched_tokens`) | 优先拿 1 Token 额度继续（单步变慢） | Prefill 切块分多轮算，或继续排队 |
| **KV Cache 显存容量** | 先停接新请求；若仍耗尽则部分被 Preemption 踢回队列 | 排队等老请求释放显存 |

- **一句话口述**：连续批处理让请求以迭代为粒度动态进出、通过 Chunked Prefill 混跑提高利用率，但受请求数、单步 Token 预算和 KV 显存三道上限约束，忙时新请求仍要排队、极端缺显存时活跃 Decode 也会被抢占重来。

---

## 延伸阅读

- [Prefill 与 Decode](Prefill与Decode.md)（两阶段的计算特征及批处理的动机）
- [TTFT、TPOT 与 ITL](TTFT、TPOT与ITL.md)（排队与生成停顿对流式延迟的影响）
- [Chunked Prefill 与 Stall-free Batching（Sarathi-Serve 无停顿分块调度）](Chunked-Prefill与Stall-free-Batching.md)（深入 Roofline 耗时模型、Algorithm 3 三级排班与 Token Budget 切块代价）
- Orca（OSDI'22）：[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)（首次系统提出迭代级连续批处理调度思想）
- vLLM / PagedAttention（SOSP'23）：[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)（KV Cache 分页显存管理与显存耗尽抢占机制）
- Sarathi-Serve（OSDI'24）：[Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal)（Chunked Prefill 混合批处理消除生成停顿）
