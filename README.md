# Qwen4-35B-A3B 自托管部署与调优实战指南（Colab L4 + 本地独显混合架构）

[English](README.en.md) · **简体中文**

> 一套在真实多 Agent 生产环境（`256K` 长上下文、多模态视觉、高频并发与前缀复用）中持续打磨与压测的 **Qwen4-35B-A3B** 自托管经验合集。
> 不同用户的硬件条件各不相同——**不是每个人都有 RTX 5060 Ti 16GB 或常开的本地独显**——因此本仓库按**模块化、差异化拓扑**组织，涵盖 **纯 Colab L4 账号池**、**纯本地独显（16GB/24GB+）**、以及 **Colab + 本地独显混合热切换** 三条路线，附带脱敏配置模板与开箱即用脚本。

---

## 核心架构

采用 **「统一网关层 + 可插拔算力后端」**：上层业务只对接单一 OpenAI / Anthropic 兼容网关（示例使用 `Sub2API`），底层按需挂载 Google Colab L4 账号池、本地独显或应急 API，实现零中断热切换。

```mermaid
flowchart LR
    C["上层业务 / 多 Agent 客户端<br/>(统一调用 model: qwen4)"] --> G["统一网关 (如 Sub2API)<br/>并发准入: 账号 >=30 / 用户 >=32"]
    G -. "方案 A / C" .-> O["编排器 (低配 Linux / NAS)<br/>错峰换班 + 隧道自愈 + 僵尸清理"]
    O -. "热接力双槽 (SSH 隧道)" .-> SA["Colab L4 slot-a (:18001)<br/>Basalt-Ada NVFP4 262K"]
    O -. "热接力双槽 (SSH 隧道)" .-> SB["Colab L4 slot-b (:18002)<br/>Basalt-Ada NVFP4 262K"]
    G -. "方案 B / C" .-> L["本地独显节点 (可选)<br/>Basalt v0.12.0 NVFP4 262K"]
    L -. "仅桌面/游戏共用机" .-> D["显卡让渡守护 llm-ctl<br/>(游戏检测 / 一键让卡)"]
    G -. "可选兜底" .-> F["第 5 层按量应急 API<br/>(平时禁用, 断卡自动接管)"]
```

---

## 按你的硬件选路线

| 方案 | 适用人群 | 推荐引擎 | 必读文档与模板 |
| :--- | :--- | :--- | :--- |
| **方案 A：纯 Colab L4 多账号池** | 无本地独显 / 外出长期关机 / 不想开高功耗台式机 | [`Basalt-Ada v0.12.0-ada.2`](https://github.com/KurrynDev13/Basalt-Ada) (`NVFP4` + `dflash2` + `kv=nvfp4`) | [完整部署指南](docs/deployment-and-tuning-guide.md)（第二、三、六章） · [L4 配置模板](configs/basalt-colab-l4-24gb.example.json) · [Colab 启动脚本](scripts/colab/bootstrap-basalt-ada.example.sh) |
| **方案 B：纯本地独显（16GB / 24GB+）** | 已有 RTX 5060 Ti 16GB / 4090 / 5090 等独显 | [`Basalt v0.12.0`](https://github.com/jesdga95/basalt)（Blackwell）或 `Basalt-Ada v0.12.0-ada.2`（Ada） | [Basalt 专项调优速查](docs/basalt-tuning-cheatsheet.md) · [Linux 无头配置](configs/basalt-rtx5060ti-16gb-linux.example.json) · [Windows 配置](configs/basalt-rtx5060ti-16gb.example.json) |
| **方案 C：混合调度（Colab + 本地独显）** | 白天桌面/玩游戏，空闲/夜间用本地独显降成本、提速度 | 双端统一 `Basalt` + 编排器 + PVE 自动切卡钩子或 `llm-ctl` | [完整部署指南](docs/deployment-and-tuning-guide.md) · [PVE 单卡双机自动交接指南](docs/proxmox-linux-gpu-handoff.md) · [编排器配置模板](configs/orchestrator.env.example) |

---

## 核心实测成绩与关键发现

### 1. 同卡引擎横评（NVIDIA L4 24GB / Ubuntu 24.04 / CUDA 13.0）

| 引擎与核心配置 | 上下文 × 槽位 | 显存 / 内存 | 单路解码 | 27.2K 冷预填充 | 热前缀复用 (TTFT) | 双路并发总吞吐 | 生产推荐 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `llama.cpp b13604` (`UD-IQ3_S`, `q4_0 KV`, `draft-mtp`) | `131K × 2` | `20.7G / 5.9G` | `64.5 t/s` | `13.88s` | `99.9%` (`0.27s`) | `111.6 t/s` | 一键回退引擎 |
| `seppia v0.8.2` (`UD-IQ4_XS`, `int8 KV`) | `131K × 2` | `21.3G / 30.8G` | `106.5 t/s` | `4.90s` | **`0% (失效)`** | 短请求阻塞 | 不推荐 |
| **`Basalt-Ada v0.10.0-ada.2` (`NVFP4`, `kv=nvfp4`, `dflash2`)** | **`262K × 2`** | **`21.9G / 31.5G`** | **`97.8 t/s`** | **`6.50s`** | **`99.7%` (`0.18s`)** | **`175 t/s`** | **L4 首选主力** |

### 2. 本地 RTX 5060 Ti 16GB 实测（`Basalt v0.11.0`，`NVFP4` + `kv=nvfp4` + `262K × 2`，Windows 11 VM vs 无头 Linux VM）

| 指标 | Windows 11 VM (`v0.11.0`) | **无头 Ubuntu 24.04 VM (`v0.11.0`)** | 差异 |
| :--- | :--- | :--- | :--- |
| 服务重载耗时 | `22.7s`（`29.3 GiB`） | **`16.5s`**（`41.9 GiB`，含 `ple-io=ram`） | 快 `6.2s`；冷启整机到就绪 `~51–54s` |
| 常驻显存专家数 | `6,437 / 10,240`（`10,864 MiB`） | **`6,994 / 10,240`**（`11,804 MiB`） | 去掉 WDDM，**`+557` 专家 / `+1.0 GiB` 显存** |
| Python LRU 代码 (`1024 tok`) | `253.2 tok/s` / TTFT `0.28s` / 命中 `94.1%` | **`357.9 tok/s` (+41.4%)** / TTFT **`0.12s` (-57%)** / 命中 **`97.8%`** | DFlash 2 接受率 `77.0%`，`pcie=0.0%` |
| 结构化 JSON (`512 tok`) | `200.9 tok/s` / TTFT `0.42s` / 命中 `97.0%` | `182.7 tok/s` / TTFT **`0.25s` (-40%)** / 命中 `96.4%` | `T=0.2` 采样草稿接受波动，TTFT 降 40% |
| `io_uring` vs `epoll` (`1024 tok`) | *(未测)* | **`186.1 tok/s`** / TTFT **`0.15s`** / 命中 **`98.6%`** | `pcie=0.0%` |

- **Proxmox VE 单卡双机全自动交接**：在同一台 PVE 上把 RTX 5060 Ti 同时配置给 Windows 11 与无头 Linux VM，借助 [`scripts/proxmox/pve_gpu_handoff.py`](scripts/proxmox/pve_gpu_handoff.py) 钩子实现 **Windows 开机 `5.5s` 自动优雅停 Linux 让卡、Windows 关机 `52.5s` 自动交还并加载就绪、事件自动推 Webhook**（详见 [PVE 单卡双机自动交接指南](docs/proxmox-linux-gpu-handoff.md)）。
- **夜间多轮生产实测**（Windows `6 GiB 内存 + 16 GiB 磁盘` 对话缓存）：平均耗时 `3.43s`，P50 `1.27s`，P50 TTFT **`0.08s`**。

### 3. 关键生产避坑总结（每一条都踩过真坑）

1. **Colab L4 内存红线**：L4 虚拟机仅 `53 GiB` 内存且无 swap，**`conversation-cache-mib` 严禁超过 `16384`**（否则缓存满载后 OOM 强杀）；扩容应通过收紧上层客户端自动摘要阈值至 `128K`（保留 `256K` 硬上限）实现。
2. **多并发缓存“死亡螺旋”**：高并发必须用 `conversation-cache-eviction: "lru"` + `min-tokens: 8192` + `slots: 16~24`，避免 `"value"` 淘汰模式下旧快照反复踢掉最新 100K+ 长对话。
3. **Windows 熄屏触发 WDDM 隐性掉速 ~7%**：即使开了高性能电源计划，显示器超时关闭（默认 AC `900s`）也会让 WDDM 降速；运行 [`scripts/windows/disable-wddm-idle-throttle.ps1`](scripts/windows/disable-wddm-idle-throttle.ps1) 设 `VIDEOIDLE=0` 即可根治。
4. **虚拟化主机 `pool-workers` 对齐物理核**：当 VM vCPU > 宿主机物理核数时，务必设置 `"pool-workers": <物理核数 - 1>`，避免超线程 AVX-2 抢占把宿主机内核态拉到 `40%+`。
5. **专家热度表持久化与跨班接力（`expert-profile-save`）**：本地 16GB 卡配置落盘 `.prof`（仅 `81,940` 字节）让休眠唤醒免重学；Colab L4（`94.5%` 专家在 VRAM）可在换班停机前 25s 限时压缩回收 `.prof`、下一班启动时嵌入预埋。
6. **防小 `max_tokens` 收口拖慢与失控输出**：配置 `reasoning-budget-tokens: 8192` + **`reasoning-wrap-up: "bare"`** + `thinking-max-codeblocks: 8` + `fit-max-tokens: true`，并在 **`server` 块**配置 `force-call-on-reopen: true`。
7. **Colab 12 小时强杀与晚高峰 `503` 错峰破局**：6 个独立海外出口 IP（跨 GCP / Oracle 两家云商 ASN、覆盖 US/TW/HK/JP/SG）并行对照实测 **6/6 均报 `503`**，证实非同 IP 或地区限流，而是集群级午后/晚高峰缺卡；最佳实践是**在 `12:00` 午休闲时提前热接力锁卡**（罩住至 `23:05`），配合 `MIN_CU_THRESHOLD=32`（大于单班 `11.2h × 2.73 = 30.6 CU` 耗量）+ 2 次 `503` 熔断 + 可选第 5 层应急 API 兜底。
8. **区分网关并发与显卡槽位**：GPU 端保持 `max-running=2`，网关（Sub2API）账号并发应设为 `≥ 突发 Bot 总数`（如 `30`），让超出请求进入 Basalt 内置 FIFO 队列平滑消化。
9. **`Basalt /health` 陷阱**：模型加载期间 `/health` 也会返回 HTTP `200`（`loaded: false`），健康探活必须解析 JSON 检查 `loaded == true and not paused`。
10. **版本选择建议**：Blackwell（RTX 5060 Ti 等）推荐直接升级至 **`Basalt v0.12.0`**（单卡 Qwen4 解码提速约 `+7%`、共享 system prompt 槽位防踢槽、紧显存仍保留 DFlash 2 草稿图；Windows 升级记得从旧版补齐 `cublas64_13.dll` / `cublasLt64_13.dll`）；Ada（Colab L4）推荐直接升级至 **`Basalt-Ada v0.12.0-ada.2`**（已同步上游 `0.12.0` 并收编全部 `sm_89` 专属优化与修复，包括 `#203` 无查表 E2M1、`#205` L2 预读、`#206` INT8 Tensor Core Prefill、`cp.async` 专家块、`#294/#304` 大型工具 Schema Grammar 规则上限提至 `262,144` 及 Qwen4/Ada 稳定性修复，配置 v2 无需改包）。
11. **长上下文跨网隧道加速与零转换直通**：编排器默认给 Colab SSH 隧道开启 `-C` zlib 压缩（`COLAB_SSH_COMPRESSION="true"`），实测 220K 上下文（`800 KB` JSON）每轮上传从 **`1,987ms → 253ms`（提速 7.9×）**；配合可选零转换透传代理 [`orchestrator/qwen4_passthrough_proxy.py`](orchestrator/qwen4_passthrough_proxy.py) 让 Claude Code 等原生 Anthropic 客户端直连 Basalt `/v1/messages`（绕过 OpenAI 网关二次转译与缓冲），实测首字 TTFT 从 `2.3–4.2s` 降至 **`0.31s`**。

---

## 仓库目录

```text
.
├── README.md                                        # 中文总览（本文件）
├── README.en.md                                     # English overview
├── docs/
│   ├── deployment-and-tuning-guide.md               # 完整生产部署、排班、容灾与排错手册（中文）
│   ├── deployment-and-tuning-guide.en.md            # Full deployment & tuning handbook (English)
│   ├── basalt-tuning-cheatsheet.md                  # Basalt v0.12.0 & Basalt-Ada 专项调优速查（中文）
│   ├── basalt-tuning-cheatsheet.en.md               # Basalt tuning cheatsheet (English)
│   ├── proxmox-linux-gpu-handoff.md                 # PVE 单卡双机（无头 Linux ↔ Win11）自动交接指南（中文）
│   └── proxmox-linux-gpu-handoff.en.md              # Proxmox VE auto GPU handoff guide (English)
├── orchestrator/
│   ├── qwen4_orchestrator.py                        # 脱敏版纯标准库混合/纯 Colab/无头 Linux 编排器（含 SSH -C 压缩）
│   ├── qwen4_passthrough_proxy.py                   # 可选零转换原生 Anthropic/OpenAI 流式透传代理（自动跟随 slot-a/b）
│   └── README.md                                    # 编排器、透传代理与本地让卡模式部署与测试指南
├── deploy/systemd/
│   ├── basalt-qwen4.service.example                 # 无头 Linux GPU VM 的 Basalt systemd 服务模板
│   ├── qwen4-passthrough-proxy.service.example      # 零转换流式透传代理 systemd 服务模板
│   ├── qwen4-orchestrator-reconcile.service         # 1 分钟热巡检与切换单元（TimeoutStartSec=1800）
│   ├── qwen4-orchestrator-reconcile.timer
│   ├── qwen4-orchestrator-audit.service             # 每日 09:00 / 21:00 账号审计与僵尸清理
│   └── qwen4-orchestrator-audit.timer
├── configs/
│   ├── basalt-rtx5060ti-16gb-linux.example.json     # RTX 5060 Ti 16GB 无头 Linux (Basalt v0.12.0) 模板
│   ├── basalt-rtx5060ti-16gb.example.json           # RTX 5060 Ti 16GB Windows (Basalt v0.12.0) 模板
│   ├── basalt-colab-l4-24gb.example.json            # Colab L4 24GB (Basalt-Ada) 配置模板
│   ├── orchestrator.env.example                     # 纯 Colab / 混合调度编排器环境变量模板
│   └── sing-box-urltest.example.json                # 低延迟防抖代理分组模板（可选）
├── scripts/
│   ├── colab/
│   │   └── bootstrap-basalt-ada.example.sh          # Colab L4 独立启动脚本模板
│   ├── proxmox/
│   │   ├── pve_gpu_handoff.py                       # PVE 单卡双机互斥热交接 + Webhook 引擎
│   │   ├── gpu-handoff-hook.sh                      # Proxmox hookscript 包装器
│   │   ├── switch-gpu.sh                            # 手动切换 / 暂停 / 状态查看伴随 CLI
│   │   └── pve-gpu-handoff.env.example              # 脱敏环境变量模板
│   └── windows/
│       ├── llm_ctl.py                               # Windows 桌面/游戏共存显卡让渡守护进程
│       ├── llm-ctl.example.json                     # llm_ctl 配置模板
│       ├── start-basalt.example.ps1                 # Windows Basalt v0.12.0 启动脚本模板
│       ├── game-mode.example.ps1                    # 桌面一键让卡（游戏模式）脚本
│       └── disable-wddm-idle-throttle.ps1           # 关闭 Windows 熄屏 WDDM 降频脚本
└── tests/
    ├── test_orchestrator.py                         # 编排器单测（热度表校验、SSH -C 压缩、无头模式、启动脚本、Webhook 签名等）
    ├── test_passthrough_proxy.py                    # 零转换透传代理单测（路径白名单、鉴权、热切换槽位、真实 SSE 流式转发）
    ├── test_pve_gpu_handoff.py                      # PVE 单卡交接单测（防抢占、重启/锁保护、实机环回 Webhook）
    └── test_llm_ctl.py                              # llm_ctl 单测（游戏检测、周末免打扰与决策优先级）
```

## 运行单元测试

```sh
python3 -B -m unittest discover -s tests -p "test_*.py" -v
```

---

## 安全与免责声明

- 本仓库**仅包含原创文档、实测经验、脱敏配置模板与示例脚本**，不包含任何模型权重、官方闭源二进制文件、个人账号凭据或真实内网配置。
- 使用 Google Colab 与第三方 API 时请自行遵守对应平台服务条款与额度政策；请勿将包含真实 API Key、Token 或凭据的文件提交到任何公开仓库。
- 鸣谢上游开源推理引擎 [`jesdga95/basalt`](https://github.com/jesdga95/basalt)、[`KurrynDev13/Basalt-Ada`](https://github.com/KurrynDev13/Basalt-Ada) 与 [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)。

## License

[MIT](LICENSE)
