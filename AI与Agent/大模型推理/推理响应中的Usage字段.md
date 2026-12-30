# 推理响应中的 Usage 字段

在大语言模型推理接口（如 OpenAI 兼容 API、vLLM、SGLang 等）中，**`usage` 是响应里用来汇报本次请求 Token 消耗明细的统计对象**，通常包含总输入、总输出、总计以及缓存命中、思考过程等细分字段。

可以把它类比为一次通话结束后的**账单明细**：它记录本次实际发生了多少输入与输出 Token，但只有在请求执行完成后才会生成。

---

## 一、常见字段结构与含义

不同接口协议的字段命名略有差异，工程中最常见的是 **Chat Completions API**（也是绝大多数开源推理引擎默认兼容的格式）与 **Responses API** 两套命名。

### 1. Chat Completions 兼容格式示例

```json
{
  "usage": {
    "prompt_tokens": 100000,
    "completion_tokens": 120,
    "total_tokens": 100120,
    "prompt_tokens_details": {
      "cached_tokens": 64000
    },
    "completion_tokens_details": {
      "reasoning_tokens": 80
    }
  }
}
```

### 2. 核心字段对照

| Chat Completions 字段 | Responses API 对应字段 | 含义 |
|---|---|---|
| `prompt_tokens` | `input_tokens` | 本次请求的**逻辑输入总 Token 数**（含系统提示词、历史对话、工具定义与本轮用户输入，同时包含已复用缓存与未复用的部分） |
| `completion_tokens` | `output_tokens` | 本次请求生成的**输出总 Token 数**（在带思考链的模型中，通常包含推理思考 Token 与最终可见回复 Token） |
| `total_tokens` | `total_tokens` | 总 Token 数，等于输入与输出之和 |
| `prompt_tokens_details.cached_tokens` | `input_tokens_details.cached_tokens` | 本次请求中**实际命中前缀缓存并复用的输入 Token 数**，它是 `prompt_tokens` 的子集 |
| `completion_tokens_details.reasoning_tokens` | `output_tokens_details.reasoning_tokens` | 推理模型在内部思考过程中生成的 Token 数，属于 `completion_tokens` 的子集 |

> 部分自建推理引擎或云厂商还可能附带扩展字段（例如音频 Token、缓存写入 Token 等），具体以对应引擎版本文档为准。

---

## 二、流式输出中的返回时机

在非流式调用中，`usage` 随完整响应一次性返回。在流式调用（SSE）中，它有三个容易忽略的行为特征：

1. **按需开启**：遵循 OpenAI Chat Completions 规范的接口在流式模式下默认可能省略 `usage`，通常需在请求参数中显式传入 `stream_options: {"include_usage": true}` 才会返回。
2. **位于流尾部**：完整用量统计要在所有 Token 生成结束后才能算清，因此通常作为一条**不含正文内容的独立数据帧**（`choices` 为空数组）出现在结束信号 `[DONE]` 之前。
3. **与延迟测量口径区分**：测量端到端内容耗时或计算 TPOT 时，最后有效输出时刻取**最后一个含有效内容的帧**，该纯 `usage` 帧与 `[DONE]` 帧仅表示统计回传与协议结束。

---

## 三、四个易混点与使用边界

1. **`usage` 不等同于“缓存复用量”**
   - `usage` 是整个用量统计对象，只有其中的 `prompt_tokens_details.cached_tokens`（或引擎等价子字段）才表示本次实际复用的前缀缓存 Token 数。
2. **`prompt_tokens` 是逻辑输入量，而非实际 Prefill 计算量**
   - 以上文示例为例，`prompt_tokens = 100,000`、`cached_tokens = 64,000`，说明本次逻辑输入为 100,000 Token，未复用部分为 36,000 Token。
   - 若执行期间发生抢占重算或中途取消，GPU 实际执行的计算量还可能与 `prompt_tokens - cached_tokens` 存在差异。
3. **属于事后结果，不能用于派发前决策**
   - `cached_tokens` 与 `completion_tokens` 均在请求实际执行并结束后产出。在线路由或首字延迟预测只能在决策前使用可观测特征或前向估计，将离线日志中的 `usage` 事后字段直接作为模型输入会导致数据泄漏。
4. **不同工具的分词与计费口径可能存在差异**
   - 客户端本地估算的 Token 数与服务端 `usage` 返回值可能因分词器版本、对话模板特殊 Token（如角色标记、工具调用封装）不同而略有偏差，统计系统吞吐与复用率时应统一以同一侧口径为准。

---

## 四、速查表

| 关注问题 | 对应字段 / 结论 |
|---|---|
| 这次一共传进去了多少输入 Token？ | `usage.prompt_tokens`（或 `input_tokens`） |
| 这次实际复用了多少前缀缓存？ | `usage.prompt_tokens_details.cached_tokens`（或 `input_tokens_details.cached_tokens`） |
| 这次实际生成了多少输出 Token？ | `usage.completion_tokens`（或 `output_tokens`） |
| 流式接口什么时候拿到 `usage`？ | 全部输出结束后、`[DONE]` 之前的独立尾部帧（常需开启 `include_usage`） |
| 能否在路由派发前读取 `cached_tokens`？ | 不能，它属于请求执行后的事后统计，仅用于复盘、指标计算与误差分析 |

---

## 延伸阅读

- [OpenAI Chat Completions API Reference — Chat Completion Object (`usage`)](https://platform.openai.com/docs/api-reference/chat/object)
- [OpenAI Responses API Reference — Response Object (`usage`)](https://platform.openai.com/docs/api-reference/responses/object)
- [vLLM OpenAI-Compatible Server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)
- 站内关联：[KV Cache 与前缀复用](KV-Cache与前缀复用.md)（逻辑输入、预计复用量与实际命中量的区别）、[TTFT、TPOT 与 ITL](TTFT、TPOT与ITL.md)（流式有效帧与控制帧的测量边界）
