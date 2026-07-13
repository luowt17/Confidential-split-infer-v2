# Agent Collaboration Transcript

> 本文件记录与 AI Agent（Claude Code / Opus 4.8）协作完成 AI Infra 拆分推理项目的
> 全过程。每完成一个阶段追加一段记录，用于满足题目"Full Agent collaboration
> transcript"的硬性要求。

---

## Session 1: 项目规划与环境搭建 — 2026-07-14

### 用户指令
> 使用中文为我完成 AI Infra test.md 中的任务，先做 plan，并将该任务的硬性规则
> （如 Full Agent collaboration transcript plus a one-page retrospective 等重要信息）
> 规划好，创建项目级 CLAUDE.md，设计持续记录方案。
> 补充约束：新建 conda 环境；先本地创建 git 仓库，上传问题暂不考虑。

### Agent 行为
1. 读取并解析 `AI Infra test.md`，识别 4 个子题（Q1 Landscape / Q2 Build /
   Q3 Optimize / Q4 Projection）和硬性交付物（本地 git 仓库、transcript +
   retrospective、单命令复现）。
2. 探索硬件与软件环境：确认 2× RTX 3090 (24GB)、torch 2.4.1+cu121、
   transformers 4.57.6、driver 570、`tc` 可用但无 sudo、1.2TB 空闲盘。
3. 发现本地 HF 缓存的 Qwen2.5-1.5B 权重不完整（仅 ref），需重新下载。
4. 启动子 Agent 研究 vLLM pipeline parallel 内部机制：
   - 确认 PP send/recv 在 `worker_base.py::LocalOrDistributedWorkerBase.execute_model`
   - 传输格式为 `IntermediateTensors(Dict[str, torch.Tensor])`
   - vLLM 版本-torch 对应：0.6.3→torch2.4.0，0.6.6→torch2.5.1，0.8.0→torch2.6.0
   - **关键发现**：标准 vLLM PP 把 embedding 放首 stage、lm_head 放末 stage，
     不支持本题"embed+lm_head 都在 on-prem"的三段式拆分。
5. 与用户多轮确认关键决策。

### 关键决策
| 决策项 | 选择 |
|--------|------|
| 模型 | Qwen2.5-7B-Instruct（hidden=3584, 28层）|
| 框架 | transformers 拆分 + FastAPI（放弃 vLLM 深度改造）|
| 网络模拟 | 应用层模拟（无 sudo）|
| conda env | 新建 `ai_infra` |
| git | 本地 init |

### Agent 失败点与纠正
- **失败**：Agent 最初倾向建议"改造 vLLM"，用户也一度选择该方向。
- **纠正**：子 Agent 研究后发现标准 vLLM PP 架构不支持目标拆分方式，深度改造 ROI 过低。
  用户提出核心判据——"transformers 能否模拟真实推理框架、结论能否推广到 vLLM"。
  Agent 论证了计算等价性和结论可推广性，最终确定用 transformers 拆分方案。

### 产出
- 项目级 `CLAUDE.md`
- 完整实施计划（plan 文件）
- 项目目录结构 + git 仓库
- 本 transcript 记录方案

---
