# Workflow（确定性工作流）与 Autonomous Agent（自主智能体）

在构建基于大语言模型（LLM）的系统时，业内通常把所有借助 LLM 完成任务的自动化系统统称为 **Agentic Systems（智能体系统）**，再按**“谁来掌控执行路径”**划出一条核心分界线：**Workflow（确定性工作流）** 与 **Autonomous Agent（自主智能体）**。

---

## 一、各自的定义

### 1. Workflow（确定性工作流）= 按固定流水线执行

- **定义**：由开发者通过**预先编写好的代码路径**来编排 LLM 和外部工具的系统。执行几步、按什么顺序执行、在什么条件下走哪条分支，在程序运行前就已经确定。
- **大白话类比**：像按固定菜谱运作的中央厨房流水线——第一步洗菜、第二步切菜、第三步下锅全部固定，LLM 只在其中某个工位（比如做文本分类、摘要提取或格式化）充当“智能零件”，而不能自己决定跳过工序或临时改菜谱。
- **示例与代码示意**：一个“工单自动处理流水线”固定走“提取信息 → 按规则路由 → 生成回复”三步，每一步的先后顺序都由代码写死：
  ```python
  def handle_ticket_workflow(ticket_text: str) -> str:
      # 步骤顺序和分支条件均由代码提前写死，LLM 仅负责局部节点处理
      category = llm_classify(ticket_text)          # 1. 提取分类
      if category == "refund":
          policy = query_refund_policy()            # 2. 固定查询退款规则
          return llm_draft_reply(ticket_text, policy)  # 3. 按规则生成草稿
      return route_to_manual_queue(ticket_text)     # 其余情况走固定人工队列
  ```

### 2. Autonomous Agent（自主智能体）= 按目标自主循环决策

- **定义**：由 **LLM 在运行时自主控制执行流程与工具调用** 的系统。开发者只提供最终目标、可用工具集与约束边界，不写死具体执行步骤；模型根据每一步从外部环境拿到的真实反馈，动态决定下一步做什么、循环多少轮，直到判断任务完成或触发终止条件。
- **大白话类比**：像只拿到“做出一桌合口味的菜”这一目标和一间厨房的主厨——先打开冰箱看有什么食材，缺调料就去买，尝一口淡了再补盐；具体走哪几步，完全取决于每一步看到的真实结果。
- **示例与代码示意**：一个“开放式问题排查 Agent”事先不知道要查哪份日志、调哪个工具，运行路径在循环中动态长出来：
  ```python
  def run_autonomous_agent(goal: str, tools: list, max_steps: int = 10) -> str:
      messages = [{"role": "user", "content": goal}]
      # 只给循环框架与上限，每一步调什么工具、何时结束由 LLM 自主决策
      for _ in range(max_steps):
          decision = llm_decide(messages, tools=tools)
          if decision.is_final_answer:
              return decision.content
          # 执行模型自主选中的工具，并将真实结果反馈给下一轮决策
          observation = execute_tool(decision.tool_name, decision.arguments)
          messages.append({"role": "tool", "content": observation})
      return "达到最大步数上限，任务中止"
  ```

---

## 二、核心区别：谁掌控执行路径？

两者最根本的区别只有一句话：**Workflow 是代码掌控控制流（Code-Driven），Autonomous Agent 是模型掌控控制流（Model-Driven）。** 这一根本差异直接派生出 4 个显著区别：

1. **可控性与稳定性**
   - **Workflow**：运行前就能画出完整的流程图，分支和失败模式可穷举，同一类输入的行为高度一致、易审计。
   - **Autonomous Agent**：执行路径在运行时动态涌现，相同目标下每次调用的工具顺序和步数都可能不同，存在走弯路、陷入无效循环或误调工具的不确定性。
2. **灵活性与适用任务**
   - **Workflow**：适合**步骤清晰、规则明确、流程相对固定**的任务；但遇到未提前写进代码分支的长尾异常时，系统本身无法自行变通。
   - **Autonomous Agent**：适合**路径事先不可预测、需要边查边决定下一步的开放探索型任务**（例如复杂代码调试、开放式资料调研），能根据中途反馈自主调整策略。
3. **成本与响应延迟**
   - **Workflow**：LLM 调用次数和输入规模基本有界，延迟和 Token 成本容易预估。
   - **Autonomous Agent**：可能需要多轮循环、反复读入工具返回结果，延迟更高、Token 消耗波动更大。
4. **风险与排错难度**
   - **Workflow**：出了问题能按固定节点快速定位哪一步报错，也更容易在关键写操作前设置硬性校验。
   - **Autonomous Agent**：决策链条长且动态，排错需要回溯完整轨迹；若赋予写权限且缺少边界约束，模型一次误判就可能放大成线上事故。

---

## 三、两个容易混淆的点（回顾必看）

1. **系统里调用了 LLM，并不等于它就是 Autonomous Agent**
   - 很多产品虽然连续调用了多次大模型（比如“先总结 → 再翻译 → 再检查格式”），但只要调用顺序和分支逻辑是代码写死的，本质上仍属于 **Workflow**，而不是 Autonomous Agent。判断标准不是“用了几个大模型”，而是**“下一步做什么由代码定，还是由模型现场定”**。
2. **两者不是非黑即白的对立关系，而是一条“自主度光谱”**
   - 实际工程里很少只走极端：完全写死太僵化，完全放权太难控。常见做法是在**确定性 Workflow 的骨架内，只把局部需要灵活探索的节点交给 Autonomous Agent**——用 Workflow 守住关键步骤、精确计算和高危变更红线，用 Agent 吸收开放性的长尾需求。

---

## 四、一句话速查对比

| 维度 | Workflow（确定性工作流） | Autonomous Agent（自主智能体） |
|---|---|---|
| **控制权归属** | 开发者代码（预定义路径） | LLM 模型（运行时动态决策） |
| **执行路径** | 运行前可完全确定 | 运行中根据外部反馈动态生成 |
| **核心优势** | 稳定、可预测、成本有界、好排错 | 灵活、适应开放任务与未知分支 |
| **主要短板** | 难覆盖未预设的长尾情况 | 延迟和成本不可控、路径不确定、风险更高 |
| **典型适用** | 规则明确的流水线、高风险审批与确定性任务 | 步骤无法穷举的开放探索与多轮试错任务 |

- **Workflow**：把路提前铺好，让模型在指定工位干活。
- **Autonomous Agent**：只给目标和工具，让模型自己找路并决定何时收工。

---

## 延伸阅读

- Anthropic Engineering：[Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)（系统阐述 Workflows 与 Agents 的核心分界及各自适用边界）
