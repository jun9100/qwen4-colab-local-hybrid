# Qwen4-35B-A3B 自托管部署方案与调优经验指南

[English](deployment-and-tuning-guide.en.md) · **简体中文**

> 本文整理自多 Bot 真实生产环境（`256K` 长上下文、多模态视觉、高频并发与多轮前缀复用）的完整落地与压测经验。
> 不同用户的硬件条件不同——**不是每个人都有 RTX 5060 Ti 16GB 或常开的本地独显**——因此本文按**模块化拓扑**组织，所有涉及真实账号、密钥、内网地址与节点信息的位置均已替换为占位符。

---

## 一、先选拓扑：三类用户的差异化部署路径

整体架构采用 **「统一网关层 + 可插拔算力后端」**：上层业务只对接一个 OpenAI 兼容网关（本文以 `Sub2API` 为例），底层按需挂载 Google Colab L4 账号池、本地独显，或两者混合热切换。

```mermaid
flowchart LR
    C["上层业务 / 多 Bot 客户端<br/>(统一调用 model: qwen4)"] --> G["统一网关 Sub2API<br/>并发准入: 账号 30 / 用户 32"]
    G -. "可选: 方案 A / C" .-> O["编排器 qwen4-orchestrator<br/>(低配 Linux / NAS 常驻)"]
    O -. "热接力双槽 (SSH 隧道)" .-> SA["Colab L4 slot-a (:18001)<br/>Basalt-Ada NVFP4 262K"]
    O -. "热接力双槽 (SSH 隧道)" .-> SB["Colab L4 slot-b (:18002)<br/>Basalt-Ada NVFP4 262K"]
    G -. "可选: 方案 B / C" .-> L["本地独显节点 (&lt;LOCAL_GPU_HOST&gt;)<br/>Basalt NVFP4 262K"]
    L -. "仅桌面/游戏共用机需要" .-> D["显卡让渡守护 llm-ctl<br/>(游戏检测 / 一键让卡)"]
```

### 三种部署方案对比

| 维度 | 方案 A：纯 Colab L4 多账号池 | 方案 B：纯本地独显 | 方案 C：混合调度（Colab + 本地独显） |
| --- | --- | --- | --- |
| **适用人群** | 无本地独显，或不想长期开高功耗台式机 | 已有 16GB / 24GB+ 独显（Linux 专用机或 Windows 台式机） | 白天电脑办公/玩游戏，夜间或空闲时间用本地独显省 CU |
| **所需硬件** | 仅需 1 台低功耗 Linux / NAS（1C1G 即可跑编排器与网关） | RTX 5060 Ti 16GB / 4060 Ti 16GB / 3090 / 4090 等 | 低配 Linux/NAS + 本地独显主机 |
| **算力成本** | 按 Colab CU 消耗（L4 约 `2.73 CU/h`；全天 24h 约需 `65.5 CU/天 ≈ 1,966 CU/月`，建议 ≥10 个 200 CU 账号轮换） | 仅电费（无云端额度压力） | 白天 18h Colab + 夜间 6h 本地（约 `49 CU/天 ≈ 1,474 CU/月`，周末/节假日更高） |
| **日常延迟** | 均值 `~4.9s`，P50 `~2.2s`，P50 TTFT `~0.48s` | RTX 5060 Ti 均值 `~3.4s`，P50 `~1.3s`，P50 TTFT `~0.08s` | 兼顾两档；白天不扰本地、夜间更快更省 CU |
| **主要风险** | 高峰期 `colab new` 可能偶发 `503` 无卡；12h 会话强回收 | 停电/关机/玩游戏会导致断流 | 需要处理双端状态同步、桌面让卡与节假日规则 |

### 阅读导航（按你的方案选读）

- **方案 A（纯 Colab）**：必读 **第二章 → 第三章 → 第六章**；跳过第四章（本地独显）和第五章中的 `llm-ctl`/节假日部分；第七章代理按网络环境选读。
- **方案 B（纯本地独显）**：必读 **第二章 → 第四章 → 第六章**；**若为纯 Linux 算力机，跳过第四章的 `llm-ctl` 游戏让卡小节**；跳过第三章、第五章、第七章。
- **方案 C（混合调度）**：通读 **第二章 → 第三章 → 第四章 → 第五章 → 第六章**；第七章代理按网络环境选读。

---

## 二、推理引擎同卡实测与选型结论

在 **同一张 NVIDIA L4（`23,034 MiB` 显存 / `52 GiB` 内存 / Ubuntu 24.04 / CUDA 13.0）** 上，使用统一基准脚本对 4 种主流组合进行了完整对比（含中文 `low`/`high` 思考、27.2K 冷预填充、多轮热前缀复用、2 路长短并发、跨会话切换与视觉图片）：

| 引擎与核心配置 | 显存 / 内存 | 模型加载 | T1/T2 单路解码 | 27.2K 冷预填充 | T4 热复用 (TTFT) | T5 双路并发总吞吐 | T5c 切换恢复 | 视觉 | 生产结论 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `llama.cpp b13574` (`UD-IQ3_S`, `q4_0 KV`, `2×131K`, `draft-mtp`, `cache-ram 32G`) | `20.7G` / `5.9G` | `28.6s` | `51.7` / `49.0 t/s` | `15.09s` | `99.9%` (`0.35s`, `61.2 t/s`) | `87.8 t/s` | `99.7%` (`0.76s`) | `1.24s` OK | 已被 `b13604` 替代 |
| `llama.cpp b13604`（同上配置） | `20.7G` / `5.9G` | `9.0s` (热) | `64.5` / `62.0 t/s` | `13.88s` | `99.9%` (`0.27s`, `78.5 t/s`) | `111.6 t/s` | `99.7%` (`0.70s`) | `1.04s` OK | **推荐作为一键回退引擎** |
| `seppia v0.8.2` (`UD-IQ4_XS`, `int8 KV`, `131K`, `max-batch=2`) | `21.3G` / `30.8G` | `64s` | `106.5` / `114.4 t/s` | `4.90s` | **`0% (reuse=none)`** | 短请求被阻塞排队 | **`0%`** | `0.39s` OK | **不推荐生产使用**（前缀缓存失效） |
| `Basalt-Ada v0.10.0-ada.2` (`NVFP4`, `kv=nvfp4`, **`262K`**, `max-running=2`, **`drafter=mtp`**) | `21.9G` / `31.5G` | `66s` | `101.2` / `98.2 t/s` | `6.77s` | `99.7%` (`0.18s`, `141.9 t/s`) | `138 t/s` | `99.7%` (`0.51s`, `54.9ms` 恢复) | `1.50s` OK | 稳健备选 |
| **`Basalt-Ada v0.10.0-ada.2` (`NVFP4`, `kv=nvfp4`, `262K`, `max-running=2`, `drafter=dflash2`)** | **`21.9G` / `31.5G`** | `86s` | **`97.8` / `96.5 t/s`** | **`6.50s`** | **`99.7%` (`0.18s`, `130.2 t/s`)** | **`175 t/s`**（`86.3+85.9`） | **`99.7%` (`0.38s`, `49.7ms` 恢复)** | `3.87s` OK | **首选主力引擎** |

### 关键选型经验

1. **一定要保留 `max-context: 262144`（256K）**：在超过 3,000 条真实生产请求统计中，有 **183 条请求超过 `131,072` token（最高 `163,778`）**。如果为了省显存将上下文砍到 `131K`，长会话会直接报 `400` 错误。得益于 `NVFP4` KV 池化，L4（23 GiB）和 RTX 5060 Ti（16 GiB）都能完整开出 **`262144` × `2` 槽**。
2. **原生 `dflash2` 与外部 GGUF `dflash2` 的区别**：在 `llama.cpp` 上外挂针对非动态量化训练的 `dflash2` GGUF 到 Unsloth `UD-IQ3_S` 上容易导致接受率暴跌；而 `Basalt` / `Basalt-Ada` 的 `NVFP4` 包内置了与其对齐的 `dflash2` 投机草稿头，实测双路并发总吞吐比 `mtp` 再高 **`+26.8%`**，比 `llama.cpp b13604` 高 **`+56.8%`**。
3. **保留一键回退开关**：在编排器配置中保留 `COLAB_ENGINE="basalt-ada"` 与 `COLAB_ENGINE="llama.cpp"`（锁定 `b13604`），遇到上游包下载异常或新版本兼容性问题时改一行配置即可回退。
4. **线上真实表现参考**：`Basalt-Ada` 上线 Colab L4 后，全部 `10,240/10,240` 专家常驻显存（`pcie_share=0.0`），67K–104K 长上下文缓存命中后的解码速度达到 **`130–205 tok/s`**，`64.7K` 历史对话恢复仅 **`132 ms`**。

---

## 三、模块 A：Google Colab L4 多账号池部署与热接力实战（方案 A / C 必读）

### 3.1 推荐的 Colab 端 `Basalt-Ada` 配置

- 发行包：`KurrynDev13/Basalt-Ada`（当前主力推荐 **`v0.12.0-ada.2`** Linux x64 `.tar.gz`，MIT 许可；已同步上游 `Basalt 0.12.0` 并完整收编 `#203/#205/#206` 等 `sm_89` 专属优化以及 `#294/#304` 大型工具 Grammar 上限提升，详见 [Basalt 专项调优速查](basalt-tuning-cheatsheet.md)）
- 模型包：官方原版 `jesdga/Qwen4-35B-A3B-Basalt` → `Qwen4-35B-A3B-NVFP4.basalt`，或无审核社区版 `Shockem/Qwen4-35B-A3B-Abliterated-NVFP4-Basalt` → `Qwen4-35B-A3B-Abliterated-NVFP4.basalt`（均约 `34.4 GB`，Colab 下载耗时约 `95–99s`）
- 运行前提：解压后在目录内执行 `uv sync`（耗时 `<1s`），启动时注入 `LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"`（兼容动态探测 `libcublas.so.13*`）。
- 端口避坑：**Colab 虚拟机默认占用了 `127.0.0.1:8080`**，务必将 `Basalt-Ada` 绑定在 **`127.0.0.1:18080`**，本地通过 SSH 隧道映射到 `18001`（`slot-a`）或 `18002`（`slot-b`）。

```json
{
  "version": 2,
  "models": [
    {
      "model": "/content/model-basalt/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "qwen4",
      "gpu": 0,
      "kv": "nvfp4",
      "max-context": 262144,
      "max-running": 2,
      "drafter": "dflash2",
      "ple-io": "ram",
      "vision": "dynamic",
      "expert-profile-save": "/content/qwen4-l4.prof",
      "conversation-cache-mib": 16384,
      "conversation-cache-slots": 24,
      "conversation-cache-min-tokens": 8192,
      "conversation-cache-eviction": "lru",
      "reasoning-budget-tokens": 8192,
      "reasoning-wrap-up": "bare",
      "thinking-max-codeblocks": 8,
      "fit-max-tokens": true
    }
  ],
  "server": { "host": "127.0.0.1", "port": 18080, "force-call-on-reopen": true }
}
```

- **原生防失控护栏与跨班专家热度接力说明**：
  - `Basalt-Ada` 默认 `n_predict = -1`（未传 `max_tokens` 时允许输出至剩余 `262K` 上限）。建议在 `models[0]` 中启用 `reasoning-budget-tokens: 8192`（兜底限制未声明预算的思考长度，请求自身传值优先）、**`reasoning-wrap-up: "bare"`**（触达思考预算或小 `max_tokens` 的 `answer-room auto` 触发收口时直接输出闭合标记 `</think>` 进入正文，省去模型额外生成的过渡句与 3–6s 延迟）、`thinking-max-codeblocks: 8`（思考块连续重写 `≥8` 个代码块时收口转入正文）、`fit-max-tokens: true`（将过大的 `max_tokens` 夹紧到剩余上下文而非报 `400`），并在 **`server` 块**启用 `force-call-on-reopen: true`（工具调用场景下二次重开 `<think>` 且未说话/未调工具时强制触发工具调用；**注意该项属于 `server` 级，放进 `models[0]` 或 `engine` 会被启动校验拒绝**）。
  - **跨班专家热度表自动接力（`expert-profile-save`）**：Colab L4 实测显存可驻留约 `9,680 / 10,240` 个专家（约 `94.5%`，其余 `~560` 个在 RAM 中靠自适应换入补热）。开启 `"expert-profile-save": "/content/qwen4-l4.prof"` 后，引擎每 `10` 分钟在请求间隙及退出时原子落盘 `81,940` 字节的二进制热度表。编排器可在**旧班切出流量并断开隧道后、销毁会话前**，用 25 秒限时 best-effort 拉回并校验二进制头存盘到编排机；下次新班启动时再以 `gzip + base64` 嵌入启动脚本预埋到 `/content/qwen4-l4.prof`，让新 L4 第一条请求即获得上一班 11 小时学好的热专家分布（本地无文件或校验不通过时自动无损回退官方默认表）。

> [!TIP]
> 密钥保护：使用 `umask 077` 写入 `/content/basalt-api-key`（权限 `600`），启动时传 **`--api-key-file /content/basalt-api-key`** 而非 `--api-key <secret>`，避免密钥出现在进程命令行或日志里。

**Colab L4 内存安全红线与上层 128K 摘要阈值联动**

在多并发长对话场景下，扩展有效缓存容量应优先收紧上层客户端的自动摘要阈值，而不是盲目放大 L4 的宿主机内存缓存池。

> [!WARNING]
> **安全红线：Colab L4 上 `conversation-cache-mib` 不得超过 `16384`**
> - Colab L4 虚拟机仅约 **`52.96 GiB` 宿主机内存且无 swap**。在 `Basalt-Ada`（`NVFP4` + `ple-io: "ram"` + `conversation-cache-mib: 16384`）下，连续运行 8 小时缓存打满后实测常驻内存已达 **`47.05 / 52.96 GiB`（`88.8%`）**（其中 `experts: ~13.8 GiB`、`page_cache: ~5.8 GiB`，其余含 PLE 与 `~15.6 GiB` 满载对话缓存），仅余 **`~5.91 GiB`** 可用（且 Basalt 内置 `2.50 GiB` min-free 保护线）。
> - **严禁将 `conversation-cache-mib` 调高到 `24576`**：额外 `+8 GiB` 会击穿剩余内存触发 Linux OOM 强杀。
> - **正确的并发缓存扩容方案**：保持 L4 端 `conversation-cache-mib: 16384` 与 `max-context: 262144` 硬上限不变，将上层客户端（如多 Agent 编排框架）的模型上下文压缩策略与其它主力模型对齐——设为 **`contextMode: "auto"`、`summaryThresholdTokens: 128000`**（软阈值约 `102K` 后台自动摘要）。单条对话 KV 快照体积可缩小约 `35–40%`，同一份 `16 GiB` 缓存可稳态常驻约 **`25–28` 条对话**（此前 `manual` / `192K` 仅能停放约 `17` 条，并发峰值易触发 `200+` 次淘汰与 `100K+` 冷预填充抖动）。
> - **多并发缓存策略**：高并发场景务必使用 **`conversation-cache-eviction: "lru"` + `conversation-cache-min-tokens: 8192` + `conversation-cache-slots: 24`**，避免 `"value"` 策略下高复用旧快照反复踢掉最新 `100K+` 长快照（缓存死亡螺旋），并过滤一次性短审查请求免得污染槽位。

### 3.2 双槽零中断热接力与账号轮换策略

- **双槽交替**：`slot-a`（本地 `18001`）↔ `slot-b`（本地 `18002`）。每次轮换先在空闲槽位拉起新 Colab L4 并等待 `/health` 返回 `loaded: true`，再在 Sub2API **先启用新槽位、后禁用旧槽位**，等待 `DRAIN_SECONDS=30` 秒让在途请求自然结束后再销毁旧会话。
- **选号优先级**：`PRIORITY_ACCOUNT_IDS`（如快到期的订阅号）→ 剩余 CU 最多 → 最久未使用（LRU）；自动跳过 `auth_ok=false`、冷却中或剩余 `< MIN_CU_THRESHOLD`（如 `25 CU`）的账号。
- **防强杀与钟点错峰非对称换班（避开 `16:00–23:00` 拥堵潮）**：
  - 早期按固定时长 `9h + 9h` 切班时，`07:00 + 9h = 16:00` 精准撞上亚太晚高峰 + 欧洲早高峰叠加区，连续多轮触发 `HTTP 503`；单纯把固定班次缩短到 `7h`（`07:00 → 14:00 → 21:00`）仍会在 `21:00` 撞墙。
  - **推荐改用钟点错峰换班**（`COLAB_OFFPEAK_ROTATE_WINDOWS="07:00-08:00,14:30-15:30"`、`COLAB_OFFPEAK_MIN_AGE_HOURS="2"`、`COLAB_SHIFT_HOURS="11"`、`COLAB_URGENT_FALLBACK_HOURS="11.2"`、`MAX_SESSION_HOURS="11.4"`）：
    - **方案 C（18h Colab + 6h 本地）**：`07:00 → 14:30`（`7.5h`）+ `14:30 → 01:00`（`10.5h`，距 Google 12h 强杀留 `1.5h` 余量，整个 `16:00–01:00` 晚高峰零申请；若夜间本地不可用，满 `11.0h` 仍会在凌晨闲时自动轮换）。
    - **方案 A（24h 纯 Colab / 节假日）**：`01:00 → 07:00`（`6h`）+ `07:00 → 14:30`（`7.5h`）+ `14:30 → 01:00`（`10.5h`）——三班全部避开 `16:00–24:00`，全程单卡在途、零额外 CU 消耗。
  - **不建议提前 1–2 小时双开空转囤卡**：每月白耗约 `100–160 CU` 且不增加可用时长；只需把换班钟点前移到 `14:30`（拿到新卡后 30 秒热切即停旧卡），同时用 `age_min > since_win_start_min + 1` 防止宽窗口内重复换班。
  - `ACCOUNT_COOLDOWN_HOURS="2"`（避免偶发失败把健康账号长时间锁死 12 小时）；
  - 每天 `09:00` 与 `21:00` 执行 `audit`，巡检授权状态、CU 余额，并强制清理任何未登记或超时 `> 11.4h` 的僵尸会话（停机后必须二次 `sessions --json` 校验 `assignments == []`）。

### 3.3 七个真实生产大坑与解法

> [!WARNING]
> **坑 1：`Basalt` 加载期间 `/health` 也会返回 HTTP `200`**
> `llama-server` 在加载模型时返回 `503`，而 `Basalt` 默认在加载期间就返回 HTTP `200` 且 body 为 `{"status": "ok", "loaded": false, "loading": true}`。
> **解法**：健康检查必须解析 JSON 并要求 **`loaded is True and not paused`**，同时携带 `Authorization: Bearer <COLAB_API_KEY>`（`/v1/*` 与 `/metrics` 均受密钥保护）。

> [!WARNING]
> **坑 2：`colab exec` 的 Jupyter WebSocket 偶尔永久卡死**
> **解法**：初始化脚本默认改用直连 **`colab ssh -s <session> -- bash -s`** 传入去掉 `%%bash` 头的脚本（保留 `COLAB_BOOTSTRAP_TRANSPORT="exec"` 作为回退开关）。

> [!WARNING]
> **坑 3：`systemd` 默认超时强杀导致状态文件与真实隧道错位**
> 故障转移尝试多账号 + `30s` drain 可能超过 `TimeoutStartSec=900`，强杀后新隧道已上线但状态文件未落盘，下一次 `audit` 会把在线机器当僵尸强杀。
> **解法**：① 将 `qwen4-orchestrator-reconcile.service` 的 `TimeoutStartSec` 提至 **`1800`**（`qwen4-ctl` 异步任务超时同步提至 `1800`）；② 切通 Sub2API 后、**进入 `30s` drain 等待前立刻 `save_state()`**；③ 启动 `ssh` 前校验目标端口未被占用（若被占则切向空闲备用槽位，双槽均占则中止告警），健康轮询时校验本地 SSH 子进程仍存活。

- **坑 4：SSH 隧道早退或代理重启闪断（`HTTP 429 Already-active SSH session`）**：
  - `colab ssh -s <session> -- bash -s` 刚退出、`cmd_switch_to_colab()` 若 `0ms` 紧接着拉起 `colab ssh --proxy-mode`，Colab `/colab/ssh` 网关常因上一会话的僵死 `sshd` 未释放完而回 `HTTP 429` 或短暂 `502`；若此前 `stderr` 被丢弃到 `DEVNULL` 且无重试，会直接误毁已下完 `34.4 GB` 模型的健康 L4。
  - **解法**：① 远端启动服务统一加 **`setsid nohup`** 彻底脱离 `sshd` 会话；② `bash -s` 完成后先等待 **`COLAB_TUNNEL_SETTLE_SEC="3"`**；③ 隧道带 `BatchMode=yes` / `ConnectTimeout=20`，`stderr` 写入 `0600` 日志（`ssh-tunnel-<port>.log`）并在报错日志中自动脱敏邮箱与 `sk-` 密钥；④ 隧道早退时在同一台已就绪 L4 上自动带 **`--force`** 重试最多 `COLAB_TUNNEL_RETRIES="4"` 次（先通过 kernel 清理僵死 `sshd`），不白白销毁实例；⑤ 运行期断线先通过 `try_recover_colab_tunnel()` 原地重连（默认 `COLAB_RECOVER_ATTEMPTS="3"`，第 2/3 次自动带 `--force` 并递增等待 `2s` / `4s`，可在同一分钟巡检周期内抗住「瞬时 OAuth 超时 + 僵死 `sshd` `HTTP 429`」把恢复时间压到 `~15s` 并保留全部显存缓存）。
- **坑 5：`colab new` 晚高峰 `HTTP 503` 告警雪崩、风控与 12h 强杀兜底**：
  - 若 12 个备用号冷却时间交错到期且每次失败都单独发告警，会触发连续刷屏（甚至 `reconcile` 每分钟报 `no_account_available`）。
  - **解法**：① 连续 **2 次 `503` 快速熔断**停手，不再轮询撞完所有账号；② 配套 `COLAB_CAPACITY_COOLDOWN_MIN="20"`、`COLAB_ROTATION_RETRY_MIN="15"`、`COLAB_ALERT_COOLDOWN_MIN="30"` 告警去重；③ 同出口 IP 候选账号切换增加最小间隔 `COLAB_CANDIDATE_INTERVAL_SEC="60"`（`429`/`403` 等秒拒自动补足 60s 防风控，`503` 本身耗时 `~197s` 不额外叠加等待）；④ 班次达 `COLAB_URGENT_FALLBACK_HOURS="11.2"` 且轮换失败时主动切至空闲本地独显，并确保 `reconcile` 在轮换失败后**仍无条件执行**活跃槽位健康监控（避免 `elif` 盲区）。
  - **实测避坑（两个无效手段）**：① `colab new --high-mem` 对 L4 **完全无效**（CLI 明确注明 L4 仅单一规格，参数会被忽略）；② 用 6 个独立出口 IP（横跨 **GCP 与 Oracle 两大独立云商/ASN**、覆盖 `US` / `TW` / `HK` / `JP` / `SG`，其中 5 个出口在线 Colab 设备数均为 `0`）同时并行发起 6 个备用账号 `new --gpu L4` 对照实测，**6 / 6 全部在 `195–198s` 返回 `HTTP 503`**，彻底排除了“同 IP 只能在线 1 台”及单一地区/ASN 限制，确属全局/集群级容量紧张，不必频繁跨国换 IP。
- **坑 6：Colab 日志提示 `mlock locked 0 of ... (hard 8 MiB)`**：这是 Colab 容器 `RLIMIT_MEMLOCK=8 MiB` 的正常限制，可安全忽略。由于 Colab 有 `52 GiB` 可用内存且无 swap，对话缓存仍可在普通分页内存中于 **`50–132 ms`** 内完成 27K–65K token 的恢复。
- **坑 7：入站 Webhook 事件白名单漏配触发 `HTTP 422`**：编排器迭代新增事件类型（如 `qwen4.colab_fallback_local`、`qwen4.local_yield_colab`）后，若服务端 Webhook 保留静态 `eventTypes` 白名单会拒收 `HTTP 422`。**解法**：专属 HMAC-SHA256 Webhook 将 `eventTypes` 留空放行全部事件（或配合源码事件清单正则单测保持同步），客户端在 `HTTPError` 中记录响应体前 200 字符便于秒定位；白天切本地兜底时仅发一条 `qwen4.colab_fallback_local`，避免与 `qwen4.switched_local` 重复通知。

### 3.4 20–30 天全量纯 Colab 连续运行安全方案

当你需要连续 20–30 天外出、关闭本地独显或完全不依赖本地算力时，按以下四项收口即可稳跑全周期：

1. **CU 预算与 `MIN_CU_THRESHOLD` 安全留底**：
   - 按最严实测单价 `2.73 CU/h` 计，全天 `24h` 消耗 **`65.52 CU/天`**（20 天 **`1,310 CU`**、30 天 **`1,966 CU`**）；
   - **`MIN_CU_THRESHOLD` 必须大于单次最长班次消耗**（`11.2h × 2.73 = 30.6 CU` → 建议调至 **`"32"`–`"35"`**），避免账号在 `12:00 → 23:12` 午晚班跑到一半耗尽 CU 被强杀断流；
   - 以 12 个满额 200 CU 账号估算：扣除 `12 × 32 = 384 CU` 安全留底后净可用约 `2,016 CU ≈ 30.8 天`（若中途赶上各账号月度重置则更宽裕）。
2. **24h 三班最佳排班（趁 `12:00` 午休锁卡，罩住白天与晚间黄金期）**：
   ```env
   LOCAL_OVERRIDE_MODE="colab-only"
   LOCAL_OVERRIDE_UNTIL="2027-01-23T07:00"   # 可选：到期自动恢复混合模式
   DAYTIME_LOCAL_FALLBACK="false"
   MIN_CU_THRESHOLD="32"
   COLAB_SHIFT_HOURS="11"
   COLAB_URGENT_FALLBACK_HOURS="11.2"
   MAX_SESSION_HOURS="11.5"
   COLAB_OFFPEAK_ROTATE_WINDOWS="00:30-02:30,07:00-08:00,12:00-14:30"
   COLAB_OFFPEAK_MIN_AGE_HOURS="2"
   COLAB_FALLBACK_GPU=""
   COLAB_FALLBACK_ENGINE="llama.cpp"
   COLAB_FALLBACK_GPU_RECOVER_MIN="60"
   COLAB_OUTAGE_RETRY_MIN="10"
   ```
   - `00:30 → 07:00`（`~6.5h`）+ `07:00 → 12:00`（`5.0h`）+ `12:00 → 23:12`（`11.0–11.2h`，耗约 `30.5 CU < 32 CU` 留底门槛）：趁东亚午休 + 欧洲深睡（`05:00 CET`）赶在 `14:00` 断卡潮前锁死 L4，一口气罩住整个白天与晚间高活跃期；`14:30` 后停探不再空撞 `503`。若 `23:12` 仍未放卡，深夜低流量短缺口（`0–2h`）交由第 5 层应急 API 补位，凌晨放卡即自动回切并关闭应急账号。
3. **高峰抢不到 L4 的四层纵深防护**：
   - **第 1 层（提前锁卡）**：`12:00` 提前热接力（实测首日一枪秒抢 L4、`4m 47s` 零中断交接且交接窗 `0` 报错），一口气覆盖至 `23:05–23:17`，整个 `14:00–23:00` 高峰期零申请；
   - **第 2 层（隧道自愈）**：`setsid` + `3s` settle + `COLAB_TUNNEL_RETRIES="4"`（`--force`）+ 原地快速重连（`COLAB_RECOVER_ATTEMPTS="3"`、`2s`/`4s` 递增 `--force` 退避），绝不因一次 SSH 或代理闪断误毁健康热机；
   - **第 3 层（可选跨卡种应急桥接）**：若无第 5 层应急 API 或预算充裕，可在纯 Colab 模式下配置 `COLAB_FALLBACK_GPU="A100"`（`COLAB_FALLBACK_ENGINE="llama.cpp"`，不污染原 L4 冷却，`60m` 后自动探测切回主力 `L4` + `Basalt-Ada`）。但需注意 **A100 消耗约 `10.5–15 CU/h`（为 L4 `2.73 CU/h` 的 `4–5.5 倍`）**，CU 预算紧张时建议保持 **`COLAB_FALLBACK_GPU=""` 留空禁用**，直接跳过 A100 落入第 5 层按量 API 兜底；
   - **第 4 层（全网宕机节流）**：若 L4 与 `A100` 均不可用，进入 `colab_outage_backoff_until`（`COLAB_OUTAGE_RETRY_MIN="10"` 分钟），配合 `503` 2 次快速熔断与 `60s` 候选间隔防止 1 分钟巡检刷爆 12 个号；
   - **第 5 层（可选自动应急 API 兜底）**：在统一网关（Sub2API）预留一个平时**禁用**、同组（如 `group_ids=[2]`）且低优先级（如 `priority=50`，高于主力数值即低优先级）的公网 API 上游（将目标快模型映射为 `qwen4`，并按需开启 `openai_responses_supported: true`；**若上游在海外，务必绑定到编排器自动校准的本地代理 `proxy_id`**，避免晚高峰跨境直连触发 `http2: client connection lost` / `write tcp timeout` `HTTP 502`），再在编排器配置 `SUB2API_EMERGENCY_FALLBACK_ID="<ACCOUNT_ID>"`、`EMERGENCY_FALLBACK_LABEL="<PROVIDER_LABEL>"`、`EMERGENCY_FALLBACK_RETRY_MIN="30"`。仅当主力 L4 与备选 GPU 均失败时才会自动启用并触发 `qwen4.colab_fallback_api` 告警，并在窗口到期后自动探测回切主力 L4（成功即自动禁用应急账号）；每日 `09:00` / `21:00` `audit` 持续保活刷新 OAuth Token，`PRIORITY_ACCOUNT_IDS` 优先消耗临近到期账号。

---

## 四、模块 B：本地独显部署指南（方案 B / C 差异化选读）

### 4.1 按显存与主机类型的推荐配置

| 本地硬件档位 | 推荐引擎 / 量化 | `kv` | `max-context` | `max-running` | `ple-io` | 内存会话缓存 | 磁盘会话缓存 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **16 GB 显存**（如 RTX 5060 Ti / 4060 Ti 16G） | **`Basalt v0.12.0`** `NVFP4`（Blackwell）或 `Basalt-Ada v0.12.0-ada.2`（Ada） | `nvfp4` | `262144` | `2` | `direct` + `ple-row-cache: 2097152` | `6144 MiB`（`16` 槽、`lru`、`8192` 下限） | `16384 MiB`（NVMe） |
| **24 GB 显存**（如 RTX 3090 / 4090） | `Basalt` / `Basalt-Ada` `NVFP4` | `nvfp4` | `262144` | `2` | `ram`（系统内存 ≥48G）或 `direct` | `12288–16384 MiB` | 按需开启 |
| **低于 16 GB 显存** | 不建议强开 256K 双槽 | 视显存降档 | `65536–131072` | `1` | `direct` | 按空闲内存设置 | 建议开启 |

> [!IMPORTANT]
> **必须打开会话缓存（`conversation-cache-mib`）**：在一次 `3,006` 条真实请求的 `basalt.log` 审计中，关闭缓存（`conversation-cache-mib: 0`）导致 **450 次 ≥10K 冷预填充白白浪费了 `4,014.7s`（67 分钟）**。开启 `6 GiB 内存 + 16 GiB 磁盘` 后，夜间真实流量平均耗时降至 **`3.43s`**、P50 **`1.27s`**、P50 TTFT **`0.08s`**、长上下文输出速度达 **`236 tok/s`**。多并发场景建议设为 **`eviction: "lru"`、`min-tokens: 8192`、`slots: 16`**，使内存层与默认 `8,192` 入盘 / LRU 淘汰的磁盘层语义完全对齐，过滤短审查请求并避免旧快照反复挤掉新长对话。

> [!TIP]
> **虚拟化独显主机必看（CPU 物理核对齐与内存假象）**：
> - **`pool-workers` 对齐物理核**：16 GB 显存跑 `29.9 GiB` `NVFP4` 模型时，约 `13.4 GiB` 热专家常驻显存、`16.5 GiB` 冷专家常驻内存；推理突发时未命中显存的 `3–10%` 专家会由 CPU AVX-2 协同算完。若虚拟机分配的 vCPU 大于宿主机物理核数（例如 6 核 12 线程宿主机分配 `10 vCPU`），`Basalt` 自动开 `pool = vCPU - 1 = 9` 会引发超线程 AVX-2 互抢与 KVM 忙等调度（实测宿主机内核态 `sy` 飙到 **`46%`**）。建议在 `basalt_config.json` 中显式设置 **`"pool-workers": <宿主机物理核数 - 1>`**（6 核设为 `5`）并用 `basalt config check` 校验，可显著减轻宿主机争抢；空闲时 `basalt` CPU 会自动回落至 `0–2%`、功耗 `~6W`。
> - **PVE 直通虚拟机内存显示 `100%` 属于正常现象**：开启 `balloon: 0` + PCIe 显卡直通后，QEMU 会在启动时一次性锁死分配的全部内存用于 DMA，实际内存占用应以客户机操作系统内部读数为准。

> [!TIP]
> **本地 RTX 5060 Ti 16GB 升 `Basalt v0.12.0` + 实测提速三件套**：
> 1. **直接升级至 `jesdga95/basalt v0.12.0`**：在 `v0.11.0`（`ple-io: "direct"` 与 Layer 0 异步重叠、WDDM 单路 DFlash 2 CUDA Graph 复用、Windows 物理内存/Commit 分离守卫、`kv=nvfp4` Tensor Core 直接解码）基础上，进一步融合 DFlash 2 drafter/verify kernel（单卡 Qwen4 解码再提速约 `+7%`）、加入多 Agent 共享系统提示词防踢槽与紧显存 DFlash 2 保留。注意 Windows 升级解压新目录后需将 `cublas64_13.dll` 与 `cublasLt64_13.dll` 拷至新版 `bin\` 目录并执行 `uv sync --frozen --no-dev`。
> 2. **关闭 Windows 显示器熄屏超时（防 WDDM 隐性降频 ~7%）**：社区实测（PR `#4684`）即使启用了高性能电源计划、主机未睡眠，只要显示器超时触发熄屏（Windows 默认 AC 往往为 `900s`），WDDM 会使 decode 与 prefill 全线掉速约 `7%`。务必执行：
>    ```powershell
>    powercfg /change monitor-timeout-ac 0
>    powercfg /change monitor-timeout-dc 0
>    powercfg /change standby-timeout-ac 0
>    powercfg /change standby-timeout-dc 0
>    ```
> 3. **持久化热度表 + 增大 `ple-row-cache` + `bare` 收口**：在 `basalt_config.json` 中加上 `"expert-profile-save": "<DIR>/qwen4-5060ti.prof"`（休眠卸载或退出自动写出 `81,940` 字节热度表，唤醒免重学）、`"ple-row-cache": 2097152`（~180 MiB 内存行缓存，36 GiB+ 内存机器可大幅减少 `direct` 随机读）与 `"reasoning-wrap-up": "bare"`。实测 RTX 5060 Ti 16GB（Proxmox VE Win11 虚拟机，Shockem 无审核版 NVFP4）热加载仅 **`22.7s`**（`6,437/10,240` 专家驻留显存），中文代码生成达 **`253.2 tok/s`**（TTFT `0.28s`，DFlash 2 接受率 `75%`，VRAM 命中率 `94.1% → 97.0%`，`pcie=0.0%`）。
> 4. **为什么不开 `--kv-disk`**：`v0.11.0` 新增的 `--kv-disk` 仅支持 `int8/fp16` KV 且必须单槽（`max-running=1`）并禁用对话缓存；已使用 `kv=nvfp4`（仅 `7.0 KB/tok`）+ `max-running=2` + `conversation-cache` 的方案不要开 `--kv-disk`。

参考配置（`basalt_config.json`，16 GB 独显 + `Basalt v0.12.0` + 6 物理核虚拟化宿主机示例）：

```json
{
  "version": 2,
  "models": [
    {
      "model": "<MODEL_DIR>/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "qwen4",
      "gpu": 0,
      "kv": "nvfp4",
      "max-context": 262144,
      "max-running": 2,
      "drafter": "dflash2",
      "pool-workers": 5,
      "ple-io": "direct",
      "ple-row-cache": 2097152,
      "vision": "dynamic",
      "expert-profile-save": "<DATA_DIR>/qwen4-5060ti.prof",
      "conversation-cache-mib": 6144,
      "conversation-cache-slots": 16,
      "conversation-cache-min-tokens": 8192,
      "conversation-cache-eviction": "lru",
      "conversation-cache-disk-mib": 16384,
      "conversation-cache-dir": "<NVME_DIR>/conv-cache",
      "reasoning-budget-tokens": 8192,
      "reasoning-wrap-up": "bare",
      "thinking-max-codeblocks": 8,
      "fit-max-tokens": true
    }
  ],
  "server": { "host": "0.0.0.0", "port": 8080, "force-call-on-reopen": true }
}
```

> [!NOTE]
> **已落地的 `v0.12.0` / `v0.12.0-ada.2` 关键特性**：
> - **Colab L4（`Basalt-Ada v0.12.0-ada.2`）**：已收编 `#203`（无查表 `__byte_perm` E2M1 解码）、`#205`（等待 CPU 专家时预读下一层进 L4 的 48 MB L2 缓存）、`#206`（`sm_89` NVFP4 MoE prefill 改走 INT8 Tensor Core `m16n8k32`）、`#294/#304`（Grammar 规则去重与 `262,144` 上限，适配大型工具 Schema）、Qwen4/Ada 稳定性修复以及上游 `0.12.0` 全部改动。
> - **双端共用（`Basalt v0.12.0`）**：已正式发布多 Agent 共享系统提示词槽位亲和防踢槽（`#4713`）、紧显存保留 DFlash 2 草稿图（`#5094`）、弹性加权专家缓存与统一 `--adapter` 接口（注意旧 `--control-vector*` 参数已移除）。

### 4.2 可选：桌面 / 游戏共用机 GPU 让渡守护（专用 Linux 算力机请跳过）

如果你的本地独显机同时用于日常办公或玩游戏，建议部署一个轻量 HTTP 守护进程（如 `llm-ctl`，Windows 下作为 `SYSTEM` 计划任务开机自启，监听 `:8081`）：

- **决策优先级**：`运行中游戏 > 桌面手动让卡 (manual.by == "local") > API 覆盖 > 周末免打扰窗口 (game_windows) > 默认运行`
- **双保险游戏检测**：同时匹配常见游戏平台路径（Steam / Epic / WeGame / Riot / 战网等）与**非白名单进程显存占用 `≥ 2048 MiB`**；退出游戏后保留 `10 分钟` 冷却期防止切屏误拉起。
- **一键让卡脚本**：在桌面放一个 `game-mode.ps1`，调用本机 `POST http://127.0.0.1:8081/local/stop`（标记 `by: "local"`），约 10 秒内通过 `Basalt POST /pause {"unload": true}` 卸载显存，空闲功耗降至 `~4W`。
- **与纯算力机的区别**：专用 Linux 服务器不需要 `llm-ctl` 的游戏扫描，只需直接运行 `Basalt` 并暴露 `/health` 给 Sub2API 或监控即可。

---

## 五、模块 C：混合调度与突发场景协同（仅方案 C 需要）

将编排器 `qwen4-orchestrator-reconcile.timer` 设为 **`1 分钟`**（TTFT 告警与看板同步通过 `RECONCILE_AUX_INTERVAL_SEC="300"` 保持 5 分钟节流，兼顾响应速度与低开销）。

### 5.1 全场景协同矩阵

| 场景 | 编排器行为 | 关键配置 |
| --- | --- | --- |
| **正常工作日昼夜交替** | `01:00–07:00` 自动唤醒本地 5060 Ti；`07:00` 热切回 Colab 并停用本地显卡至次日 `01:00`（`by: "api"`） | `LOCAL_START_HOUR="1"`、`LOCAL_END_HOUR="7"`、`PAUSE_LOCAL_DURING_COLAB="true"` |
| **夜间服务途中开游戏 / 点桌面 `game-mode.ps1`** | `reconcile` 在 **1 分钟内** 识别到 `game` 或 `manual.by == "local"`，**立刻主动切往 Colab**，不覆盖桌面手动让卡 | 自动生效（严格区分 `manual.by == "local"` 与编排器自身的 `"api"`） |
| **周末游戏免打扰窗口** | 开启后周五 `17:00` – 周日 `23:00` 夜间也不强拉本地显卡 | `RESPECT_LOCAL_GAME_WINDOW="true"` |
| **法定节假日** | 日期或区间命中 `HOLIDAY_DATES` 时自动全天走 Colab，不打扰在家使用电脑 | `HOLIDAY_DATES="2027-01-01..2027-01-03,..."` |
| **临时外出 / 强制纯云端** | 支持通过 `config.env` 或 `PUT /schedule-override` 临时切换 `colab-only` 或 `local-preferred`，到期自动回退 `auto` | `LOCAL_OVERRIDE_MODE`、`LOCAL_OVERRIDE_UNTIL` |
| **Windows 关机 / 蓝屏 / 断网** | 白天零影响；夜间连续 2 次失败（`~2 min`）切 Colab 兜底，并进入 **30 分钟退避冷却且告警去重**，避免整夜刷屏 | `LOCAL_FAILURE_BACKOFF_MIN="30"` |
| **白天 Colab 池全部无卡/耗尽** | 若本地 5060 Ti 空闲且未在游戏/免打扰窗口，在 `11.2h` 强杀前或持续无卡时自动临时借用本地兜底；Colab 持续 `503` 时平滑顺延 `30m` 再重探 | `DAYTIME_LOCAL_FALLBACK="true"`、`DAYTIME_FALLBACK_RETRY_MIN="30"`、`COLAB_URGENT_FALLBACK_HOURS="11.2"` |
| **夜间本地不可用而 Colab 仍在顶班** | 即使处于本地时段（因游戏/关机/退避），Colab 班次满 `11.0h` 仍会自动轮换，防止撞上 Google 12h 强杀 | `COLAB_SHIFT_HOURS="11"` |
| **代理容器重启导致 IP 漂移 / 隧道断开** | 切换或巡检时自动通过 `docker://<container>:<port>` 重新解析并校准 Sub2API 代理记录；隧道闪断先原地重连 | `LOCAL_PROXY="docker://<SINGBOX_CONTAINER>:2080"` |

### 5.2 2027 年法定节假日 `HOLIDAY_DATES` 示例（按国务院放假安排）

```env
HOLIDAY_DATES="2027-01-01..2027-01-03,2027-02-05..2027-02-13,2027-04-03..2027-04-05,2027-05-01..2027-05-05,2027-06-09,2027-09-15,2027-10-01..2027-10-07"
```

### 5.3 差异化 `config.env` 最小关键项对比

| 配置项 | 方案 A（纯 Colab） | 方案 C（混合调度） |
| --- | --- | --- |
| `LOCAL_OVERRIDE_MODE` | `"colab-only"`（强制全天 Colab） | `"auto"`（按时段+节假日切换） |
| `LOCAL_START_HOUR` / `LOCAL_END_HOUR` | 无需关注 | `"1"` / `"7"` |
| `LLM_CTL_URL` / `BASALT_URL` | 留空即可 | 填入 `<LOCAL_GPU_HOST>` 地址 |
| `PAUSE_LOCAL_DURING_COLAB` | `"false"` | `"true"` |
| `DAYTIME_LOCAL_FALLBACK` | `"false"` | `"true"` |
| `COLAB_ENGINE` | `"basalt-ada"`（可改 `"llama.cpp"` 一键回退） | `"basalt-ada"`（可改 `"llama.cpp"` 一键回退） |
| `COLAB_BOOTSTRAP_TRANSPORT` | `"ssh"`（可改 `"exec"` 回退） | `"ssh"`（可改 `"exec"` 回退） |
| `COLAB_BASALT_KV` / `MAX_CONTEXT` / `DRAFTER` | `"nvfp4"` / `"262144"` / `"dflash2"` | `"nvfp4"` / `"262144"` / `"dflash2"` |
| `ACCOUNT_COOLDOWN_HOURS` | `"2"` | `"2"` |
| `COLAB_SHIFT_HOURS` / `MAX_SESSION_HOURS` | `"11"` / `"11.4"` | `"11"` / `"11.4"` |
| `COLAB_URGENT_FALLBACK_HOURS` | `"11.2"` | `"11.2"` |
| `COLAB_OFFPEAK_ROTATE_WINDOWS` / `MIN_AGE` | `"00:30-02:30,07:00-08:00,12:00-14:30"` / `"2"` | `"07:00-08:00,14:15-15:45"` / `"2"` |
| `COLAB_FALLBACK_GPU` / `FALLBACK_ENGINE` | 默认 `""`（直跳第 5 层省 CU；A100 约 `4–5.5×` L4 耗量，按需填 `"A100"` / `"llama.cpp"`） | 同左（仅本地不可用时按需兜底） |
| `COLAB_OUTAGE_RETRY_MIN` | `"10"` | `"10"` |
| `COLAB_CAPACITY_COOLDOWN_MIN` / `ROTATION_RETRY_MIN` | `"20"` / `"15"` | `"20"` / `"15"` |
| `COLAB_ALERT_COOLDOWN_MIN` / `CANDIDATE_INTERVAL_SEC` | `"30"` / `"60"` | `"30"` / `"60"` |
| `COLAB_TUNNEL_SETTLE_SEC` / `COLAB_TUNNEL_RETRIES` | `"3"` / `"4"` | `"3"` / `"4"` |
| `COLAB_RECOVER_ATTEMPTS` | `"3"`（第 2/3 次自动 `--force`，`2s`/`4s` 退避） | `"3"` |
| `SUB2API_EMERGENCY_FALLBACK_ID` / `RETRY_MIN` | 按需填写低优先级应急账号 ID / `"30"`（平时禁用，海外上游建议绑本地 `proxy_id`） | 同左（可选） |
| `EMERGENCY_FALLBACK_LABEL` | `"<PROVIDER_LABEL>"`（仅用于告警文案） | 同左（可选） |
| `MIN_CU_THRESHOLD` | `"32"`（高于 `11.2h` 班次 `30.6 CU` 耗量） | `"25"`（或同样 `"32"` 更稳） |

> [!TIP]
> **纯本地用户（方案 B）不需要编排器**：直接在网关（Sub2API）或上层应用中配置单个上游指向 `<LOCAL_GPU_HOST>:8080` 即可。

---

## 六、统一网关（Sub2API）与推理并发 / 思考力度调优（所有方案通用）

### 6.1 正确区分「网关准入并发」与「显卡并行槽位」

这是最容易配错并触发 `Concurrency limit exceeded for account` 的地方：

- **显卡端 `max-running=2`**：由显存与带宽决定，控制**真正同时在 GPU 上解码的请求数**。
- **网关端（Sub2API）`concurrency`**：应该**大于等于业务最大突发 Bot 总数**（例如有 20–30 个并发 Agent → 将各上游账号并发调到 **`30`**，对应用户并发调到 **`32`**，并留出少量上限防异常死循环）。
- **工作原理**：超出 2 路的突发请求会顺利通过 Sub2API，进入 `Basalt` 内置的 FIFO 队列（默认 `--max-queue 0`、`--queue-timeout 0` 不拒单）按均值 `3.4–4.9s` 平滑消化，不再报 429/限流错误。

### 6.2 `reasoning_effort` 分级路由（立竿见影的降延迟手段）

由排队论 $L = \lambda W$ 可知，降低单次请求平均耗时 $W$ 能直接等比例压低在途并发 $L$。将日常/通用 Bot 设为 `effort: "low"`，仅对需要复杂推理的少数核心 Bot 保留 `effort: "high"` 后，真实线上收益如下：

| 指标（统一网关实测） | 全量 `high` | 分级（日常 `low` + 核心 `high`） | 变化 |
| --- | :---: | :---: | :---: |
| 平均耗时 | `31.16s` | **`20.49s`**（`low` 仅 `15.18s`） | **`-34.2%`** |
| P50 耗时 | `9.79s` | **`6.23s`**（`low` 仅 `5.60s`） | **`-36.4%`** |
| P50 TTFT | `3.56s` | **`2.07s`** | **`-41.9%`** |
| 叠加 `Basalt` / `Basalt-Ada` 后峰值在途并发 | `6 / 8`（≥4 并发累计 `1,118s`） | **`2–3`**（≥4 并发 **`0s`**） | **彻底告别并发拥堵** |

### 6.3 监控与告警建议

- 仅当 **连续两次** 采样窗口（如 `5m`）内 TTFT 持续超阈值（如 P50 `> 3s` 或 P95 `> 30s` 且样本数 `≥ 3`）时才推送 Webhook 告警，配合 `60m` 冷却与自动恢复通知，避免单次长冷预填充产生噪声。
- 私有状态文件（`config.env`、`orchestrator-state.json`、`ctl-token`）权限一律保持 `0600`，日志输出经过严格密钥/邮箱脱敏。
- **Webhook 配置卫生**：专属 HMAC-SHA256 告警通道建议将服务端 `eventTypes` 留空以放行编排器全部事件（避免后续新增事件报 `HTTP 422`）；客户端捕获 `HTTPError` 并记录响应体摘要，兜底切换合并为单条通知，并配合事件清单单测防漂移。

---

## 七、可选：代理出口（`sing-box`）低延迟与防抖选型实战（方案 A / C 参考）

如果你在需要代理的网络环境下运行 Colab 隧道或公网 AI API，**不要只盯着 `gstatic_204` 或 `colab.research.google.com/` 网页测速**，应当实测真实热点域名。

### 7.1 真实 Colab / AI 热点域名实测启示（3–4 轮中位数，单位 `ms`）

| 真实热点域名 | 作用 | 单跳直连（如 TW） | 二跳中转（如 JP/SG 经 HK） | 美区（经 TW 中转） |
| --- | --- | :---: | :---: | :---: |
| `colab.googleusercontent.com` | **SSH WebSocket 推理数据面隧道** | **`169`** | `318–365` | `472` |
| `colab.pa.googleapis.com` | **Colab 控制面 API** | **`156`** | `193–410` | `368` |
| `oauth2.googleapis.com` | Google OAuth 鉴权刷新 | **`127`** | `171–264` | `397` |
| `api.openai.com` / `api.x.ai` | 公网 AI API | **`345` / `356`** | `355–416` | `469–482` |
| `colab.research.google.com` | 仅余额查询/前端页（非推理热路径） | `1,297` | `756–1,461` | `716` |

- **关键结论 1（出口 IP 一致性）**：不要把 `colab.research.google.com` 单独分流到其他国家，否则同一个账号的 OAuth、控制面和数据面隧道会同时出现两个国家 IP，容易触发 Google 风控。全部 Google / Colab 域名应统一走同一个稳态组。
- **关键结论 2（美区节点加速）**：国内直连美区 VLESS 节点易出现长尾毛刺（实测 `api.openai.com` 最高 **`1,553ms`**）；通过云上亚太节点 `detour` 中转（如 `TW`）可将中位数从 `575ms` 降至 **`397ms`**、最大毛刺压到 **`618ms`**。建议将美区节点作为**高容错备选 / 地域解锁专用**，主力仍留给低延迟无封锁的亚太直连节点。
- **关键结论 3（出口地域、ASN 与“同 IP 限制”均非 Colab L4 `503` 根因）**：在午后至晚高峰用临时隔离 `sing-box` 容器对 **6 个互不相同的海外出口 IP**（横跨 **GCP 与 Oracle 两大独立云商/ASN**、覆盖 `US` / `TW` / `HK` / `JP` / `SG`，其中 5 个出口在线 Colab 设备数均为 `0`）并行绑定 6 个独立备用账号做矩阵对照实测，**6 / 6 全部在 `195–198s` 返回一致的 `HTTP 503 while allocating L4`**。这同时证伪了“同 IP 只能在线 1 台设备”以及“单地区 / 单运营商限流”两个假设，证明 `503` 属 Google Colab 后端集群级 L4 缺货。因此无需为抢卡频繁切换国家出口，保持低延迟 `TW` 稳态组即可，真正有效的手段是前移低峰锁卡窗口与配置按量应急 API 兜底。

### 7.2 `sing-box` `urltest` 防抖四件套（低延迟 + 不频繁切换）

默认 `urltest` 每 3 分钟测速、快 `50ms` 就切节点，极易在网络抖动时反复切 IP 导致隧道闪断。建议业务隔离（**AI/Google 稳态组** vs **通用组**）并显式配置：

```json
{
  "type": "urltest",
  "tag": "AI与谷歌稳态自动",
  "outbounds": [
    "<TW_DIRECT_NODE>",
    "<US_VIA_TW_NODE>",
    "<JP_NODE>",
    "<SG_NODE>"
  ],
  "url": "https://www.gstatic.com/generate_204",
  "interval": "15m",
  "tolerance": 200,
  "idle_timeout": "30m",
  "interrupt_exist_connections": false
}
```

- **`interval: "15m"`**：拉长测速周期，过滤瞬时毛刺。
- **`tolerance: 150~200`**：滞回粘性阈值，只有新节点快出 150–200ms 或当前节点超时才切换。
- **`interrupt_exist_connections: false`**：切换节点时不强杀既有 SSH 隧道与流式对话。
- **排除地区受限/高超时节点**：将 HK 排除出 AI/Google 稳态组，将易超时节点从自动组移至仅手动可选。经低延迟节点二跳的中转节点（如 `<US_VIA_TW_NODE>`）在上游节点故障时无法兜底、正常时又平白增加跨洋 RTT 与偶发丢包，也建议移出自动 `urltest` 组、仅保留在手动选择器中。

> [!WARNING]
> **Docker 单文件挂载修改规范**：当 `config.json` 以单文件形式 bind-mount 进容器（`:ro`）时，先用 `docker exec -i <SINGBOX> sing-box check -c /dev/stdin` 校验语法，再**原位覆盖写入**（保持 inode、属主与 `0600` 权限不变）；若用 `mv` 替换会产生新 inode 导致容器内仍读旧文件。可额外在 `experimental.clash_api` 开启**仅监听 `127.0.0.1:9090` 且带随机 `secret`** 的接口，用于无损查询延迟和当前命中节点。

---

## 八、快速检查清单与常见故障速查表

| 现象 | 常见根因 | 处理方式 |
| --- | --- | --- |
| 报错 `Concurrency limit exceeded for account` | Sub2API 账号/用户并发上限低于突发请求数 | 将上游账号并发调至 ≥ 突发 Bot 数（如 `30` / 用户 `32`），GPU 端维持 `max-running=2` |
| `Basalt` 请求超过 131K 报 `400` | `max-context` 被设为 `131072` | 改为 `262144` 并使用 `kv: "nvfp4"` |
| Colab 切换时模型未就绪就切通 Sub2API | 健康检查只判断 HTTP `200`，未检查 `loaded: true` | 解析 `/health` JSON，要求 `loaded is True and not paused` |
| `colab exec` 启动卡死超时 | Jupyter WebSocket 挂起 | 切换 `COLAB_BOOTSTRAP_TRANSPORT="ssh"`（直连 `bash -s`） |
| `basalt doctor` 提示端口 `8080` 被占用 | Colab VM 默认占用了 `8080` | `Basalt-Ada` 监听 `127.0.0.1:18080` |
| 切换完成后 `audit` 把在线账号误杀为僵尸 | 切换中途超时强杀，未及时落盘新账号状态 | `TimeoutStartSec=1800` + 在 `drain` 前 `save_state()` + 端口占用防护 |
| 重启 `sing-box` 后 Sub2API 连不上本地或隧道断了 | 容器 IP 漂移 / SSH 隧道断线 | 执行 `sync-proxy` 校准代理 IP，并触发 `reconcile` 原地重连热机 |
| 夜间关机后反复收到“唤醒失败”告警 | 未配置本地失败退避 | 配置 `LOCAL_FAILURE_BACKOFF_MIN="30"` 并在退避期内去重告警 |
| `01:00` 编排器强行拉起刚手动让卡的桌面显卡 | 未区分 `manual.by == "local"` 与 `"api"` | 编排器仅跳过 `by == "local"`，并按需开启 `RESPECT_LOCAL_GAME_WINDOW="true"` |
| 长对话首字耗时突然飙高至数十秒 | `conversation-cache-mib` 为 `0` 或过小导致反复冷预填充 | 16G 显卡开启 `6 GiB 内存 + 16 GiB 磁盘` 缓存；L4 开启 `16 GiB` 内存缓存 |
| 多并发长会话缓存频繁淘汰、反复触发 100K+ 冷预填充（单轮耗时飙至 100s+） | 上层客户端对该模型设了 `contextMode: "manual"` 或过高摘要阈值（如 `192K`），绕过全局 `128K` 自动摘要上限，多条 `180K–247K` 超大 KV 挤爆 `16 GiB` 缓存池 | 将上层模型路由改为 `contextMode: "auto"`、`summaryThresholdTokens: 128000`（仍保留 `256K` 硬上限，热重载生效）；**切勿**将 Colab L4 的 `conversation-cache-mib` 提高到 `24576`（会突破 `53 GiB` 内存红线触发 OOM） |
| 多并发下同一条长对话反复回退到固定旧进度冷重算（缓存死亡螺旋） | `conversation-cache-eviction: "value"` 下反复命中的旧快照得分高于新长快照，且 `min-tokens: 2048` / `slots: 10` 受短审查请求挤占 | 改为 `conversation-cache-eviction: "lru"`、`conversation-cache-min-tokens: 8192`、`conversation-cache-slots: 24`（保持 `16384 MiB` 总预算不变） |
| 偶发单轮输出飙至数万 token / 思考块反复重写草稿死循环 | `Basalt-Ada` 默认 `n_predict=-1` 且未设默认思考预算与代码块循环限制 | 在 `models[0]` 启用 `reasoning-budget-tokens: 8192`、`thinking-max-codeblocks: 8`、`fit-max-tokens: true`，并在 `server` 块启用 `force-call-on-reopen: true`（放错块会拒启） |
| Colab 日志打印 `mlock locked 0 of ...` | 容器硬限制 `RLIMIT_MEMLOCK=8 MiB` | 无害提示，可忽略（普通内存仍可毫秒级恢复对话） |
| 晚高峰 Colab `503` 刷屏告警或逼近 12h 强杀 | `9h` 固定换班撞上 `16:00–23:00` 高峰，且缺少熔断与告警去重 | 启用 `07:00/12:00` 错峰锁卡（实测 `12:00` 一次成功罩至 `23:12`）、2 次 `503` 快速熔断、`COLAB_ALERT_COOLDOWN_MIN="30"`、`COLAB_CANDIDATE_INTERVAL_SEC="60"`、`COLAB_URGENT_FALLBACK_HOURS="11.2"` 及第 5 层应急 API 兜底 |
| 入站 Webhook 报错 `HTTP 422`（`Event type not allowed`） | 服务端 `eventTypes` 静态白名单漏配新增事件 | 将专属 HMAC Webhook 的 `eventTypes` 留空放行（或按源码清单补齐并加单测校验） |
| 切美区代理或传 `--high-mem` 仍抢不到 L4 | 全局/集群级晚高峰容量不足；L4 仅单一规格 `--high-mem` 被 CLI 忽略 | 保持 `TW` 低延迟稳态出口，依靠 `12:00` 午休锁卡 + 第 5 层应急 API 兜底，勿高频跨国切 IP |
| 第 5 层海外应急 API 晚高峰偶发 `HTTP 502` | 上游账号 `proxy_id` 留空走跨境直连，导致 `http2: client connection lost` / `write tcp timeout` | 将应急账号绑定到编排器自动校准的本地代理 `proxy_id` 并用 `/admin/accounts/<id>/test` 验证连通性 |
| `ssh tunnel pid ... exited before port ... became healthy` | `colab ssh -- bash -s` 退出后远端僵死 `sshd` 未释放，触发 `HTTP 429`/`502` | 加 `setsid nohup`、`COLAB_TUNNEL_SETTLE_SEC="3"`、`0600` stderr 日志留痕及 `--force` 重试 `COLAB_TUNNEL_RETRIES="4"` |
| 重负载预填充或出口抖动时活跃 SSH 隧道被误杀、触发 `502`/`429` 或 `audit` 误报授权失效 | 单次 `5s` 探活超时即强杀活跃隧道 / `whoami` 无网络重试 | 将 `/health` 默认超时放宽至 `10s`，存活 PID 连续 2 次探活失败才重连，并为 `audit whoami` 增加瞬时网络错误重试与原 `auth_ok` 状态保护 |
| 本地独显 VM 推理时整机 CPU 飙满、宿主机 `sy` 达 `40%+` | `Basalt` 按 vCPU 数开满 CPU 专家线程（`vCPU - 1`），超过物理核引发超线程抢占 | 在 `basalt_config.json` 设 `"pool-workers": <宿主机物理核数 - 1>` 并重启 `Basalt` |
| Windows 升级 `Basalt v0.11.0` / `v0.12.0` 后启动报 `cublasLt64_13.dll` 缺失 | 官方 release zip 不捆绑 CUDA 13 cuBLAS 运行库 | 从旧版 `bin\` 或 NVIDIA CUDA 13 `libcublas` 补齐 `cublas64_13.dll` / `cublasLt64_13.dll` 至新版 `bin\` |
| Windows 16GB 卡长时间运行后吞吐无故整体掉 ~7% | 显示器熄屏超时（默认 AC `900s`）触发 WDDM 降频 | 执行 `powercfg /change monitor-timeout-ac 0` 与 `standby-timeout-ac 0` 并保持高性能电源计划 |
| 小 `max_tokens` 请求（如 `512`/`1024`）客户端实测速度暴跌 | `answer-room: "auto"` 触发两段式思考收口并让模型多写过渡语 | 在 `models[0]` 配置 `"reasoning-wrap-up": "bare"`，按需评估显式 `"answer-room"` |
| PVE 面板显示显卡直通 VM 内存长期 `100%` | `balloon: 0` + PCIe 直通锁定全部 DMA 内存 | 正常假象；以客户机内部（任务管理器 / 内存监控）读数为准 |

---

### 上线前最小校验清单

- [ ] 确认推理端口 `max-context: 262144`、`kv: "nvfp4"`、`max-running: 2`、`conversation-cache-mib > 0`；`Colab L4` 下 `conversation-cache-mib` 不超过 `16384`，且上层客户端摘要阈值对齐 `128K`（`contextMode: "auto"`，保留 `256K` 硬上限）
- [ ] 确认网关并发上限 ≥ 突发 Bot 总数，日常 Bot 已设 `reasoning_effort: "low"`
- [ ] 确认敏感配置文件权限为 `0600`，且 API Key 通过 `--api-key-file` 传入
- [ ] （方案 A/C）确认 `COLAB_ENGINE` 一键回退参数保留、`COLAB_OFFPEAK_ROTATE_WINDOWS` 与 `503` 熔断/告警去重/`60s` 候选退避已配置、`audit` 定时任务正常、临时测速会话已清空（`assignments == []`）
- [ ] （方案 C）确认 `reconcile` 为 `1min`、`TimeoutStartSec=1800`、`HOLIDAY_DATES` 与 `RESPECT_LOCAL_GAME_WINDOW` 按需配置
- [ ] （告警）确认专属 HMAC Webhook `eventTypes` 已留空或覆盖全部 `qwen4.*` 事件
- [ ] （使用代理）确认 `urltest` 已配 `interval: "15m"`、`tolerance: 150~200`、`interrupt_exist_connections: false`
