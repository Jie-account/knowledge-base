# 个人学习知识库

面向个人日常学习与阶段回顾的知识笔记库，采用嵌套目录分类与 Markdown 沉淀（GitHub 公开仓库，仅存放已脱敏的学习型内容）。

## 目录导航

> 按真实学习主题随需生长，新增一级领域或专题后同步登记于此。

- **计算机基础**
  - **通用概念**
    - [有状态、无状态与纯函数](计算机基础/通用概念/有状态、无状态与纯函数.md)：状态、有状态/无状态、纯函数及其易混辨析
- **AI与Agent**
  - **核心概念**
    - [Workflow（确定性工作流）与 Autonomous Agent（自主智能体）](AI与Agent/核心概念/Workflow与Autonomous-Agent.md)：确定性工作流与自主智能体的定义、核心区别与自主度光谱
  - **大模型推理**
    - [Prefill、Decode 与 Continuous Batching](AI与Agent/大模型推理/Prefill、Decode与Continuous-Batching.md)：大模型推理两阶段特征、连续批处理执行流程、容量上限与常见误区辨析
    - [TTFT 与 TPOT（大模型流式推理延迟指标）](AI与Agent/大模型推理/TTFT与TPOT.md)：首字延迟与平均单字生成间隔的起止节点、计算公式与常见口径陷阱
    - [Chunked Prefill 与 Stall-free Batching（Sarathi-Serve 无停顿分块调度）](AI与Agent/大模型推理/Chunked-Prefill与Stall-free-Batching.md)：Roofline 算术强度临界点、生成停顿成因、Stall-free 三级排班算法与 Token Budget 切块代价

## 记法约定

- **单篇粒度**：一篇聚焦一个独立知识点或一组易混概念，目标是在一段时间后 2 分钟内快速唤起直觉。
- **内容重心**：保留大白话类比、带因果说明的具体示例、易混辨析与权威原文入口，避免过度压缩成干瘪术语表，也不堆砌冗长原始数据或对话流水账。
- **目录层级**：按 `领域 / 专题或性质 / 知识点.md` 控制在 2~3 层以内（如 `计算机基础/通用概念/`），单个子目录文档增多后再按需补充局部 `README.md`。
