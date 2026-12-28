# WenFeng 蜂群（Swarm）下游集成指南

> 适用引擎版本：**WenFeng v1.18.8+**（`v1.20.0` 新增三端 12–20ms 实时 SSE 进度、Unicode 中文角色、强制 `tool_choice` 隔离、租户 `kv_salt` 校验与 RAII 零泄漏扇出）

WenFeng 为多 Agent 协作与蜂群编排提供了**三套渐进式接入方式**：

1. **零配置斜杠指令（最快，像 AGY 一样直接用 `/swarm`）**：在任意 OpenAI / Anthropic / Responses 聊天框（Open WebUI、Cherry Studio、Cursor、OpenCode、Claude Code，或走 LiteLLM 网关）直接输入 `/swarm 你的任务`，引擎自动完成 **1 次 Prefill CoW 共享 → N 路专家并发 → Critical 主控综合**，并在流式思考区实时回传各专家进度。终端可直接运行 `wenfeng swarm "<任务>"`。
2. **零改造增强模式**：沿用标准 `POST /v1/chat/completions`，通过额外参数精细控制 **4 级防饥饿优先级队列**、**角色预设 Profile**、**租户级 Radix 前缀缓存共享**、**驻留 KV 状态挂载** 与 **0-ULP 置信度审计**。
3. **原生蜂群控制面模式**：调用 `POST /v1/swarm/fanout` 直接获取各分支原始 JSON 结果，并配合 `POST /v1/cache/pin`（TTL 驻留前缀）、`GET /v1/events`（SSE 实时遥测）和 `POST /v1/context/distill`（上下文无损蒸馏），最大化多 Agent 共享长上下文时的集群吞吐。

---

## 0. 最快用法：直接输入 `/swarm` 指令（零改造、全下游通用）

引擎在 `POST /v1/chat/completions`、`POST /v1/messages`、`POST /v1/responses` 上原生识别**最后一条纯文本 `user` 消息以 `/swarm ` 开头**（严格 opt-in，普通对话与评测 0 影响；可通过环境变量 `WENFENG_SWARM_SLASH=0` 关闭）。

### 0.1 聊天框语法

- **默认 3 专家（Architect 架构 + Builder 实现 + Verifier 审查）**：
  ```text
  /swarm 帮我全面审查这段代码的安全隐患、性能瓶颈并给出重构方案
  ```
- **自定义专家角色（`--roles=...`，支持 2–6 个角色）**：
  ```text
  /swarm --roles=security,perf,qa 检查这个 HTTP 接口的高并发边界与越权风险
  ```
  内置角色别名：`architect`（`arch`/`planner`/`design`）、`builder`（`impl`/`code`/`dev`）、`verifier`（`review`/`audit`/`critic`）、`security`（`sec`）、`perf`（`opt`）、`qa`（`test`），并支持 **Unicode 自定义角色名**（如 `--roles=安全,性能`）、全角空格 `\u3000`、空格分隔 `--n 4` 与别名自动去重；非法 `--n` 或空 `--roles=` 将 Fail-Closed 返回 HTTP `400`。
- **与 `tools` / `tool_choice` 兼容**：`/swarm` 自动跳过工具 Schema 与强制 `tool_choice` 注入，避免专家或主控被工具调用模板劫持；三端（OpenAI / Anthropic / Responses）的 `usage` 均完整计入专家输出 Token。
- **自定义并行路数（`--n=K` / `-n K`，范围 `2..=6`）**：
  ```text
  /swarm --n=4 设计一套高可用分布式限流方案
  ```

### 0.2 执行流水线与流式体验

1. **Stage 1（1 次 Prefill）**：共享历史上下文 `>= 128 tokens` 时只做 1 次 Prefill，生成 CoW 临时快照（RAII 自动释放，绝不泄漏 KV）。
2. **Stage 2（N 路 CoW 并发）**：所有专家共享 KV 前缀并发解码；`stream=true` 时每个专家完成后立即向 `reasoning_content` 推送实时进度（如 `[WenFeng Swarm] ✓ [Architect] done (412 tok, 2048 cached, 1820ms)`），杜绝 Nginx/LiteLLM 空闲超时。
3. **Stage 3（Critical 主控综合）**：汇总各专家结论、消解冲突、去除重复，流式输出一份干净完整的最终答复到 `content`（支持中英文自动跟随用户语言，0 DSML 泄漏）。

### 0.3 终端一行命令 & 客户端 `/` 补全菜单

- **终端 CLI（零外部依赖，实时流式输出）**：
  ```bash
  wenfeng swarm --url http://127.0.0.1:8199 --roles security,perf,qa --file src/server.rs "排查并发与内存隐患"
  ```
- **Claude Code / OpenCode / Cursor `/` 菜单自动补全**：
  直接将仓库中的 [examples/commands/swarm.md](../examples/commands/swarm.md) 复制到客户端命令目录即可在输入 `/` 时弹出 `/swarm` 提示：
  - Claude Code：`.claude/commands/swarm.md`
  - OpenCode：`.opencode/command/swarm.md`

---

## 1. 能力探测与鉴权

### 1.1 自动探测蜂群能力位

下游工具启动时可先请求 `GET /v1/models`，检查 `data[*].capabilities` 字段确认当前集群已开启的能力：

```json
{
  "capabilities": {
    "tools": true,
    "thinking": true,
    "vision": true,
    "streaming": true,
    "json_mode": true,
    "vision_box_2d": true,
    "swarm_fanout": true,
    "swarm_slash": true,
    "priority_queue": true,
    "prefix_pin_ttl": true,
    "confidence_audit": true,
    "context_intel": true,
    "state_hmac_isolation": true,
    "events_sse": true
  }
}
```

### 1.2 鉴权与管理接口边界

- **推理与蜂群接口**：`/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/v1/swarm/fanout`、`/v1/events`、`/v1/context/*` 使用常规 API Key（若服务端开启 `WENFENG_API_KEY`）。
- **状态与缓存管理接口**：`/v1/state/*`（含 `/v1/state/fanout`）、`/v1/cache/*`、`/v1/plugins/*` 为管理路径，若服务端配置了 `WENFENG_ADMIN_KEY`，需携带对应的管理员鉴权头；如果只使用 `POST /v1/swarm/fanout`，无需管理员权限即可享受自动临时 CoW 快照与释放。

---

## 2. 模式 A：标准 OpenAI 接口零改造增强

在任意 OpenAI 兼容客户端的 `POST /v1/chat/completions` 请求体中（Python SDK 通过 `extra_body={...}`），直接传入以下可选字段：

### 2.1 核心蜂群参数

| 字段 | 类型 | 可选值 / 说明 |
|---|---|---|
| `priority` | `string` | 4 级防饥饿调度优先级（见下表），让 Coordinator / Verifier 永远抢占 Worker 队首，同时按等待时长自动老化提权防止低优任务饿死 |
| `profile` | `string` | 一键角色预设：`fast` / `deep` / `code` / `verify` / `chill`（显式传入的 `temperature` / `reasoning_effort` / `priority` 等字段会覆盖预设） |
| `cache_salt` / `prompt_cache_key` | `string` | 前缀缓存隔离盐值。**同一蜂群任务的所有 Agent 传相同值**可 100% 共享 Radix KV 前缀，不同任务/租户传不同值可物理隔离 |
| `state_id` | `string` | 挂载由 `/v1/cache/pin` 或 `/v1/swarm/fanout`（带 `pin_ttl_secs`）创建的驻留 KV 快照，跳过共享前缀重复 Prefill |
| `confidence_audit` | `bool` | 开启 0-ULP FP32 logprobs 低置信区间审计，返回高不确定片段供 Verifier Agent 重点复核 |

### 2.2 四级优先级（`priority`）与别名

| 优先级 | 数值秩（越小越优先） | 支持的别名 | 适用角色 |
|---|---|---|---|
| `critical` | `0` | `coordinator`、`verifier`、`monitor`、`0` | 主控编排、结果验收、监控告警 |
| `interactive`（默认） | `1` | `high`、`normal`、`1` | 面向用户的实时交互请求 |
| `worker` | `2` | `batch`、`low`、`2` | 并发执行子任务的普通蜂群 Worker |
| `background` | `3` | `idle`、`bulk`、`3` | 离线批处理、摘要归档、后台索引 |

### 2.3 五种角色预设（`profile`）默认参数

| `profile` | 别名 | `temperature` | `thinking` | `reasoning_effort` | `max_thinking_tokens` | 默认 `priority` | `confidence_audit` |
|---|---|---|---|---|---|---|---|
| `fast` | `quick`、`ultra` | `0.0` | `true` | `minimal` | `128` | `interactive` | `false` |
| `deep` | `architect`、`research` | `0.0` | `true` | `high` | 默认上限 | `interactive` | `false` |
| `code` | `build`、`debug` | `0.0` | `true` | `medium` | `2048` | `worker` | `false` |
| `verify` | `verifier`、`audit` | `0.0` | `true` | `medium` | `1536` | `critical` | `true` |
| `chill` | `human`、`chat` | `0.6` | `false` | `low` | 无 | `interactive` | `false` |

### 2.4 Python（OpenAI SDK）调用示例

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8199/v1",
    api_key="your-api-key",
)

# 1. Worker 并行编码：使用 code 预设 + 共享任务缓存盐
worker_resp = client.chat.completions.create(
    model="DeepSeek-V4.1-Flash",
    messages=[
        {"role": "system", "content": "仓库共享上下文（100K tokens）..."},
        {"role": "user", "content": "实现 parser.rs 的边界校验并给出单测。"},
    ],
    extra_body={
        "profile": "code",
        "priority": "worker",
        "cache_salt": "swarm-pr-204",
    },
)

# 2. Verifier 抢占验收：critical 优先级 + 自动开启置信度审计
verify_resp = client.chat.completions.create(
    model="DeepSeek-V4.1-Flash",
    messages=[
        {"role": "system", "content": "仓库共享上下文（100K tokens）..."},
        {"role": "user", "content": f"审查以下补丁是否存在逻辑漏洞：\n{worker_resp.choices[0].message.content}"},
    ],
    extra_body={
        "profile": "verify",
        "priority": "critical",
        "cache_salt": "swarm-pr-204",
        "confidence_audit": True,
    },
)
```

---

## 3. 模式 B：原生蜂群一键分叉 `POST /v1/swarm/fanout`

当多个 Agent 需要**基于同一份长上下文（如完整代码仓库、长日志、需求规格书）并行执行不同任务**时，直接调用 `POST /v1/swarm/fanout`（管理别名 `POST /v1/state/fanout`）。

### 3.1 执行机制

1. **Prefill Once**：当共享前缀达到 `>= 128 tokens`（1 个 Radix Block）时，引擎只执行 **1 次 Prefill**，生成 CoW（写时复制）KV 快照；不足 128 对齐的尾部 token 会自动保留并无缝拼接，**零字节丢失**。
2. **CoW Fork N & 波次流控**：支持 `1..=32` 个并发分支；引擎根据当前 KV Pool 与可用内存水位自动计算安全波次大小（也可通过 `max_wave_concurrency` 手动限流），防止大扇出导致 OOM 或 `429`。
3. **自动生命周期回收**：若未传 `pin_ttl_secs`，临时快照在所有分支完成后立即通过 RAII 自动卸载释放；若传入 `pin_ttl_secs`，快照会继续驻留并返回 `shared_state_id` 供下一轮多 Agent 复用。

### 3.2 请求体字段说明

| 顶层字段 | 必填 | 说明 |
|---|---|---|
| `branches` | 是 | 分支数组，长度 `1..=32` |
| `messages` / `prompt` | 与 `state_id` 二选一 | 共享公共上下文（支持标准 `[{role, content}]` 或纯文本） |
| `state_id` | 与 `messages` 二选一 | 直接复用已驻留的共享上下文快照 ID |
| `model` | 否 | 所有分支的默认模型（如 `DeepSeek-V4.1-Flash`），各分支可单独覆写 |
| `cache_salt` / `prompt_cache_key` | 否 | 蜂群级共享缓存盐，自动继承给所有分支（分支也可单独覆写） |
| `pin_ttl_secs` / `ttl_secs` | 否 | 共享快照保留秒数（范围 `1..=604800`，即最长 7 天）；不传则用完即销毁 |
| `label` | 否 | 搭配 `pin_ttl_secs` 使用的可读标签（会经过密钥脱敏） |
| `max_wave_concurrency` | 否 | 单波最大并发分支数（`1..=32`），最终取与水位建议值的安全较小值 |

**单个 `branches[i]` 分支字段**：

| 分支字段 | 必填 | 说明 |
|---|---|---|
| `id` | 否 | 分支标识，默认 `branch-0`, `branch-1`, ... |
| `role` | 否 | 角色名，默认 `worker`；未显式传 `priority`/`profile` 时自动按 `role` 解析优先级（如 `"verifier"` → `critical`） |
| `suffix_prompt` / `suffix_messages` | 否 | 追加在共享上下文之后的分支专属指令（也兼容 `prompt` / `messages`） |
| `model` | 否 | 分支独立模型（可混用 `DeepSeek-V4.1-Flash` 与 `DeepSeek-V4.1-Flash-uncensored`） |
| `profile` / `priority` | 否 | 分支独立的预设与调度优先级 |
| `reasoning_effort` / `enable_thinking` / `max_tokens` / `temperature` | 否 | 标准采样与思考控制参数 |
| `confidence_audit` | 否 | 为该分支输出置信度审计报告 |
| `response_format` | 否 | 支持 `json_object`、严格 fail-closed `json_schema`（1–64 个平铺属性、支持局部 `$ref`/`$defs`、非法关键字返回 `400 invalid_json_schema`）及 `vision_box_2d` |

### 3.3 cURL 完整示例（含严格 JSON Schema 分支）

```bash
curl -sS -X POST http://127.0.0.1:8199/v1/swarm/fanout \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "cache_salt": "audit-batch-01",
    "pin_ttl_secs": 600,
    "label": "repo-snapshot-v1",
    "max_wave_concurrency": 4,
    "messages": [
      {"role": "system", "content": "以下是完整项目源码与架构说明..."},
      {"role": "user", "content": "请按各自角色并行审查这份代码。"}
    ],
    "branches": [
      {
        "id": "security-audit",
        "role": "verifier",
        "profile": "verify",
        "max_tokens": 1024,
        "suffix_prompt": "检查权限绕过、命令注入与边界溢出风险，按 JSON 输出。",
        "response_format": {
          "type": "json_schema",
          "json_schema": {
            "name": "security_report",
            "strict": true,
            "schema": {
              "type": "object",
              "properties": {
                "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                "summary": {"type": "string"}
              },
              "required": ["risk_level", "summary"],
              "additionalProperties": false
            }
          }
        }
      },
      {
        "id": "perf-audit",
        "role": "worker",
        "profile": "code",
        "max_tokens": 1024,
        "suffix_prompt": "定位热路径拷贝、锁竞争与复杂度退化，给出具体优化建议。"
      },
      {
        "id": "test-plan",
        "role": "worker",
        "profile": "fast",
        "max_tokens": 1024,
        "suffix_prompt": "列出最关键的 5 个回归测试用例。"
      }
    ]
  }'
```

### 3.4 响应体结构示例

```json
{
  "fanout_id": "fanout-wenfeng-1",
  "shared_state_id": "state-...",
  "shared_tokens": 8192,
  "shared_prefill_ms": 485.20,
  "wave_size": 3,
  "waves": 1,
  "total_wall_ms": 1820.45,
  "total_completion_tokens": 1460,
  "aggregate_tok_s": 802.00,
  "branches": [
    {
      "id": "security-audit",
      "role": "verifier",
      "model": "DeepSeek-V4.1-Flash",
      "priority": "critical",
      "content": "{\"risk_level\":\"low\",\"summary\":\"...\"}",
      "reasoning_content": "...",
      "finish_reason": "stop",
      "wall_ms": 1310.22,
      "usage": {
        "prompt_tokens": 8240,
        "cached_tokens": 8192,
        "completion_tokens": 312,
        "reasoning_tokens": 210
      },
      "confidence_audit": { "...": "..." }
    }
  ]
}
```

> **多轮复用技巧**：第二轮汇总或追问时，把上一次返回的 `shared_state_id` 作为下一轮请求的 `"state_id"` 传入（支持 `/v1/swarm/fanout` 与 `/v1/chat/completions`），`shared_prefill_ms` 将接近 `0ms`。

---

## 4. 模式 C：长任务共享前缀驻留（Pin / State 管理）

适合需要跨几十轮对话、由多个独立进程共享同一份大上下文（如知识库、代码库、技能手册）的场景。

### 4.1 固定前缀 `POST /v1/cache/pin`

- 要求输入不少于 **128 tokens**（按 128-token Radix Block 向下对齐）。
- `ttl_secs`（别名 `pin_ttl_secs`）默认 `1800` 秒，范围 `1..=604800` 秒（最长 7 天），到期自动回收；对已有 `state_id` 再次调用可**原地续期 TTL 与更新 `label`**。

```bash
# 创建并固定共享上下文
curl -sS -X POST http://127.0.0.1:8199/v1/cache/pin \
  -H "Content-Type: application/json" \
  -d '{
    "label": "workspace-main-context",
    "ttl_secs": 3600,
    "cache_salt": "team-alpha",
    "messages": [
      {"role": "system", "content": "超长共享上下文（>= 128 tokens）..."}
    ]
  }'
```

返回：
```json
{
  "status": "pinned",
  "state_id": "state-...",
  "label": "workspace-main-context",
  "tokens": 16384,
  "blocks": 128,
  "swa_snap_id": 0,
  "ttl_secs": 3600,
  "expires_at_ts": 1798400000,
  "prefill_ms": 920.50
}
```

### 4.2 查看、续期、卸载与落盘接口一览

| 接口 | 方法 | 作用 |
|---|---|---|
| `/v1/cache/pin` | `POST` | 预热并固定前缀（传 `messages`/`prompt`），或给已有 `state_id` 续期 `ttl_secs` |
| `/v1/cache/pins` | `GET` | 列出当前全部驻留 `state_id`、`label`、`tokens`、`blocks` 及 `ttl_remaining_secs` |
| `/v1/cache/unpin` | `POST` | 立即释放驻留前缀（请求体 `{"state_id": "..."}`） |
| `/v1/state/snapshot` | `POST` | 创建驻留 KV 快照 |
| `/v1/state/fork` | `POST` | 基于已有 `state_id` 执行 CoW 分叉 |
| `/v1/state/{id}/save` | `POST` | 将驻留状态持久化到磁盘快照目录（`WENFENG_STATE_DIR`） |
| `/v1/state/saved` | `GET` | 查询磁盘上已保存的快照列表 |
| `/v1/state/load` | `POST` | 从磁盘恢复已保存的 KV 状态（跨重启零重算） |
| `/v1/state/unload` / `DELETE /v1/state/{id}` | `POST` / `DELETE` | 显式卸载内存中的状态句柄 |

---

## 5. 模式 D：实时 SSE 遥测监控 `GET /v1/events`

下游编排器、前端看板或监控脚本可以订阅 `GET /v1/events` 获取蜂群全生命周期事件流，内置原子游标（`recent_with_cursor`）保证历史快照与实时流衔接**零丢事件**，空闲每 10 秒发送 `: keepalive`。

### 5.1 查询参数

- `?history=32`：建立连接时先回放最近 `N` 条历史事件（默认 `32`，最大 `512`；传 `0` 则只订阅实时增量）。
- `?once=1`：不保持长连接，直接返回一次性 JSON 快照 `{"latest_seq": N, "events": [...]}`。

### 5.2 常见事件类型（`event` / `kind`）

| 事件名 | 触发时机 | 关键载荷字段 |
|---|---|---|
| `slot_start` | 单个请求进入 GPU 槽位 | `slot`、`prompt_tokens`、`cached_tokens`、`priority` |
| `fanout_start` | 蜂群 Fanout 启动 | `fanout_id`、`branches`、`wave_size`、`waves`、`shared_tokens`、`shared_prefill_ms` |
| `fanout_wave` | 新一波次分支开始执行 | `fanout_id`、`wave`、`total_waves`、`size` |
| `fanout_branch_done` | 单个分支解码结束 | `fanout_id`、`id`、`role`、`priority`、`cached_tokens`、`completion_tokens`、`finish_reason`、`wall_ms` |
| `fanout_done` | 全部波次汇总完成 | `fanout_id`、`branches`、`waves`、`total_completion_tokens`、`total_wall_ms`、`aggregate_tok_s` |
| `cache_pin` / `cache_unpin` | 前缀驻留固定或释放 | `state_id`、`label`、`tokens`、`ttl_secs`、`expires_at_ts` |

### 5.3 Python SSE 监听示例

```python
import json
import urllib.request

url = "http://127.0.0.1:8199/v1/events?history=16"
with urllib.request.urlopen(url, timeout=None) as resp:
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if line.startswith("data:"):
            ev = json.loads(line[5:].strip())
            print(f"[#{ev['seq']}] {ev['kind']} -> {ev['data']}")
```

---

## 6. 模式 E：上下文降噪与无损蒸馏（蜂群前置预处理）

当蜂群 Agent 从浏览器、构建日志或检索库抓取了大量含噪声文本时，可在喂入 `/v1/swarm/fanout` 之前先调用零 GPU 消耗的上下文智能接口：

1. **`POST /v1/context/analyze`**（环境噪声分析与剥离）：
   - 请求体：`{"text": "...", "tau_noise_bpb": 5.5, "include_cleaned": true}`
   - 返回：`original_bytes`、`cleaned_bytes`、`removed_bytes`、`noise_shed_ratio`、`structured_ratio`、`noise_spans_removed`、`cleaned_text`。
2. **`POST /v1/context/distill`**（Fail-Closed 符号保真蒸馏）：
   - 请求体：`{"text": "...", "target_bytes": 65536, "query_symbols": ["BatchScheduler", "StreamToolParser"], "include_text": true}`
   - 优先保留与 `query_symbols` 相关的代码/关键段落，在不超过 `target_bytes` 的前提下无损保真。

---

## 7. 完整 Python 蜂群编排最小封装示例

下面是一份可直接复制给下游项目的零依赖 Python 封装（组合了 **前缀固定 + 多角色 Fanout + 汇总验收 + 自动释放**）：

```python
import json
import urllib.request


class WenFengSwarmClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8199", api_key: str = ""):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _post(self, path: str, payload: dict, timeout: int = 300) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def pin_prefix(self, messages: list, label: str, ttl_secs: int = 1800, cache_salt: str = "") -> dict:
        body = {"messages": messages, "label": label, "ttl_secs": ttl_secs}
        if cache_salt:
            body["cache_salt"] = cache_salt
        return self._post("/v1/cache/pin", body)

    def unpin_prefix(self, state_id: str) -> dict:
        return self._post("/v1/cache/unpin", {"state_id": state_id})

    def fanout(
        self,
        branches: list,
        *,
        state_id: str | None = None,
        messages: list | None = None,
        model: str = "DeepSeek-V4.1-Flash",
        cache_salt: str = "",
        pin_ttl_secs: int | None = None,
        max_wave_concurrency: int | None = None,
    ) -> dict:
        body = {"model": model, "branches": branches}
        if state_id:
            body["state_id"] = state_id
        elif messages:
            body["messages"] = messages
        if cache_salt:
            body["cache_salt"] = cache_salt
        if pin_ttl_secs is not None:
            body["pin_ttl_secs"] = pin_ttl_secs
        if max_wave_concurrency is not None:
            body["max_wave_concurrency"] = max_wave_concurrency
        return self._post("/v1/swarm/fanout", body)


if __name__ == "__main__":
    swarm = WenFengSwarmClient("http://127.0.0.1:8199")

    # 1. 一次 Prefill 并并行分叉 3 个角色（自动保留共享快照 10 分钟供第 2 轮复用）
    res = swarm.fanout(
        messages=[
            {"role": "system", "content": "这里放入共享长文档或仓库源码..." * 80},
            {"role": "user", "content": "基于共享上下文完成分角色评审。"},
        ],
        cache_salt="demo-swarm-01",
        pin_ttl_secs=600,
        branches=[
            {"id": "arch", "role": "worker", "profile": "deep", "max_tokens": 1024, "suffix_prompt": "评估模块耦合与架构风险。"},
            {"id": "sec", "role": "verifier", "profile": "verify", "max_tokens": 1024, "suffix_prompt": "检查鉴权与输入校验漏洞。"},
            {"id": "qa", "role": "worker", "profile": "fast", "max_tokens": 1024, "suffix_prompt": "列出 5 条关键回归检查点。"},
        ],
    )

    print(f"shared_tokens={res['shared_tokens']} prefill={res['shared_prefill_ms']}ms agg={res['aggregate_tok_s']} tok/s")
    for b in res["branches"]:
        print(f"--- [{b['id']}] role={b['role']} cached={b['usage']['cached_tokens']} ct={b['usage']['completion_tokens']} ---")
        print(b["content"][:300])

    # 2. 任务结束后主动释放快照（也可省略，等 pin_ttl_secs 到期自动回收）
    if res.get("shared_state_id"):
        swarm.unpin_prefix(res["shared_state_id"])
```

---

## 8. 网关（Nginx / LiteLLM）与生产部署注意事项

1. **走 LiteLLM 等聚合网关时**：
   - **模式 A**（`/v1/chat/completions` 携带 `priority`、`profile`、`cache_salt`、`state_id`、`confidence_audit`）需要在 LiteLLM 中允许透传自定义参数（关闭丢弃未知参数或显式放行），否则网关会过滤掉这些字段；
   - **模式 B / C / D / E**（`/v1/swarm/fanout`、`/v1/cache/*`、`/v1/state/*`、`/v1/events`、`/v1/context/*`）属于 WenFeng 原生端点，LiteLLM 默认不会转发，建议在前置 **Nginx** 中直接透传到 WenFeng 后端：

```nginx
# 透传原生蜂群控制面与实时 SSE 事件流
location ~ ^/v1/(swarm|cache|state|context)/ {
    proxy_pass http://127.0.0.1:8199;
    proxy_http_version 1.1;
    proxy_read_timeout 600s;
    proxy_buffering off;
}

location = /v1/events {
    proxy_pass http://127.0.0.1:8199;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 3600s;
}
```

2. **长上下文蜂群最佳实践**：
   - 共享系统提示与仓库上下文尽量保持**字节级稳定且放在消息列表最前段**，仅把各 Agent 差异化指令放在 `suffix_prompt` / 最后一条 user 消息中，确保 `cached_tokens` 命中率接近 `100%`；
   - 同一任务的多个独立请求务必传相同的 `cache_salt`（或共用 `state_id`）；
   - 高并发大扇出时，不要在客户端手动开 64 条并发去重复 Prefill 同一份 100K 上下文——改用单次 `POST /v1/swarm/fanout`（或先 `POST /v1/cache/pin` 再发并发请求），可把总首字延迟降低一个数量级。
