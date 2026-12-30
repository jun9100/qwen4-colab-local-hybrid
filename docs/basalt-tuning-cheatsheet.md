# Basalt & Basalt-Ada 专项调优速查（RTX 5060 Ti 16GB vs Colab L4 24GB）

[English](basalt-tuning-cheatsheet.en.md) · **简体中文**

本文档聚焦 `Qwen4-35B-A3B NVFP4` 在两类最具代表性的性价比显卡上的实测参数对照与避坑要点：
- **NVIDIA RTX 5060 Ti 16GB（Blackwell `sm_120`，Windows 11 / Linux）** → [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
- **NVIDIA L4 24GB（Ada Lovelace `sm_89`，Google Colab Ubuntu 24.04）** → [`KurrynDev13/Basalt-Ada`](https://github.com/KurrynDev13/Basalt-Ada)

---

## 1. 参数逐项对照表

| 参数 | RTX 5060 Ti 16GB (`Basalt v0.12.0`) | Colab L4 24GB (`Basalt-Ada v0.12.0-ada.2`) | 原因与实测依据 |
| --- | --- | --- | --- |
| `kv` | `"nvfp4"` | `"nvfp4"` | 仅 `7.0 KB/tok`（vs INT8 `11.8 KB/tok`），16GB 与 24GB 均可开足 `262K × 2` 槽位 |
| `max-context` | `262144` | `262144` | 生产多轮 Agent 常破 `131K`，切勿为省显存砍到 `131072` |
| `max-running` | `2` | `2` | GPU 端双路连续批处理；外层网关（如 Sub2API）并发设 `≥30` 让超出请求进入 Basalt FIFO 队列 |
| `drafter` | `"dflash2"` | `"dflash2"` | 与 NVFP4 包原生对齐；L4 双路吞吐比 `mtp` 高 `+26.8%` |
| `ple-io` | `"direct"` | `"ram"` | 5060 Ti 宿主机 36GB RAM 优先留给冷专家与对话缓存；Colab L4 有 53GB RAM 且云盘 4K 随机读弱，锁 RAM 收益极大 |
| `ple-row-cache` | `2097152`（~180 MiB） | 默认（`ple-io=ram` 时无需） | 减少 `ple-io: direct` 下的重复 4 KiB SSD 读 |
| `pool-workers` | `物理核数 - 1`（6 核设 `5`） | 默认 / `5`（6c/12t） | 避免超线程 AVX-2 抢占和虚拟化宿主机 `sy` 飙升 |
| `expert-profile-save` | `"D:/llm/qwen4-5060ti.prof"` | `"/content/qwen4-l4.prof"`（跨班回收/预埋） | 持久化 `81,940` 字节自适应专家热度表，重启/休眠唤醒/换班免重学 |
| `conversation-cache-mib` | `6144`（+ 磁盘 `16384`） | **`16384`（严格封顶！）** | Colab L4 仅 53GB RAM 且无 swap，超过 `16384` 有 OOM 强杀风险 |
| `conversation-cache-slots` | `16` | `24` | 配合 `min-tokens: 8192` + `eviction: "lru"`，防短请求污染与死亡螺旋 |
| `reasoning-budget-tokens` | `8192` | `8192` | 防止默认 `n_predict=-1` 引发万 token 思考失控（请求自传值优先） |
| `reasoning-wrap-up` | `"bare"` | `"bare"` | 触发思考预算或小 `max_tokens` 时直接闭合 `</think>`，消除 3–6s 过渡语拖慢 |
| `thinking-max-codeblocks` | `8` | `8` | 拦截思考块反复重写整份代码的死循环 |
| `fit-max-tokens` | `true` | `true` | `max_tokens` 超过剩余上下文时自动夹紧而非 `400` 报错 |
| `server.force-call-on-reopen` | `true`（必须在 `server` 块） | `true`（必须在 `server` 块） | 工具场景二次重开 `<think>` 强制落工具调用；写错块会被拒启 |
| `--kv-disk` | **不要开** | **不要开** | 仅支持 `int8/fp16` + 单槽 + 禁用对话缓存，不如 `kv=nvfp4` + 2 槽实用 |

---

## 2. RTX 5060 Ti 16GB 升级 `Basalt v0.12.0` 亮点与实测避坑

### 为什么推荐升级至 `Basalt v0.12.0`（相对 `v0.10.0` / `v0.11.0`）
- **单卡 Qwen4 解码再提速 ~7%**：融合 DFlash 2 drafter 与 verify kernel（`#4057`、`#4066`），且在紧显存（剩余低于 450 MiB）时仍保留单会话 DFlash 2 草稿图（`#5094`，对 16 GB 卡尤为友好）。
- **多 Agent 共享前缀防踢槽 + 并发读 Prompt 不再阻塞生成**：共享系统提示词只预填充一次（`#4107`）、回访长对话优先回原槽位（`#4713`、`#4881`），长 Prompt 预填充对并发生成的停顿由 ~215 ms 降至 ~27 ms（`#3936`）。
- **弹性加权专家缓存与稳定性修复**：空闲显存暂存热点专家副本（`#4112`、`#4801`）、修复长上下文最新 KV cell 误丢（`#5202`）以及 `--vision dynamic` 大图自动缩图不再拒收（`#5143`）。
- **历史 `v0.11.0` 基础优化已全部包含**：`ple-io: direct` 异步读盘重叠、WDDM 单路 DFlash 2 CUDA Graph 复用、Windows 物理内存/Commit 分离守卫与 `kv=nvfp4` 直接 Tensor Core 解码。
- **升级兼容性**：`.basalt` 模型包与 `version: 2` 配置完全兼容无需重转（仅注意旧 `--control-vector*` 已被统一的 `--adapter` 替代，且默认构建不再含 `Qwen3.6`）。
- **无头 Ubuntu 24.04 VM 升级 `v0.12.0` 实测**：在 PVE RTX 5060 Ti 16GB（驱动 `595.112.07`、`41.5 GiB` 模型加载 `23.8s`，`cuda0=13.4 GiB`、`ram=17.4 GiB`、`n-gram=10.7 GiB`）上验证 Anthropic `/v1/messages`（`320.2 t/s`，`acc=95%`，`hit=94.8%`）与 OpenAI `/v1/chat/completions`（`160 tok` 引擎 `405.0 t/s`，`acc=88%`，`dl=6.4`，`hit=94.3%`，`pcie=0.0%`）均零报错通过。

### 生产实测数据（同台 PVE 宿主机：Windows 11 VM vs 无头 Ubuntu 24.04 VM + RTX 5060 Ti 16GB + `v0.11.0`）
- 模型：`Qwen4-35B-A3B-Abliterated-NVFP4.basalt`（`kv=nvfp4`，`262K`，`max-running=2`，`pool-workers=5`，`T=0.2`）
- **Windows 11 VM**：热加载 `22.7s`（`29.3 GiB`，`cuda0=12.8 GiB` 驻留 **`6,437 / 10,240`** 专家 + `ram=16.5 GiB`，剩 `856 MiB` VRAM）；Python LRU **`253.2 tok/s`**（TTFT `0.28s`，命中 `94.1%`，`dl=4.89`）；结构化 JSON **`200.9 tok/s`**（TTFT `0.42s`，命中 `97.0%`）。
- **无头 Ubuntu 24.04 VM（推荐，摆脱 WDDM）**：热加载 **`16.5s`**（`41.9 GiB`，含 `10.7 GiB` `ple-io=ram`；`cuda0=13.8 GiB` 驻留 **`6,994 / 10,240`** 专家，比 Windows 多出 **`+557` 专家 / `+1.0 GiB` 显存**）；Python LRU **`357.9 tok/s` (+41.4%)**（TTFT **`0.12s` (-57%)**，命中 **`97.8%`**，`dl=4.99`）；结构化 JSON `182.7 tok/s`（TTFT **`0.25s` (-40%)**，命中 `96.4%`）；`io_uring` vs `epoll` **`186.1 tok/s`**（TTFT **`0.15s`**，命中 **`98.6%`**）。
  - *44 GiB 无头 Linux VM 内存提醒*：开启 `ple-io=ram` 后模型 + OS 占 `~34 GiB`，剩余 `8.1 GiB`（扣除 `2.5 GiB` 安全线后内存对话缓存实际可用约 `5.5–6 GiB`）；若需 `14–16 GiB` 内存对话缓存请改回 `ple-io: "direct"` + `ple-row-cache: 2097152`。
  - 若宿主机同时有 Windows 游戏机，可直接用 Proxmox 钩子实现自动交接（详见 [PVE 单卡双机自动交接指南](proxmox-linux-gpu-handoff.md)）。
- **自动落盘**：休眠卸载或退出后自动写出 `81,940` 字节 `.prof` 热度表，下次唤醒优先加载。

### Windows 升级必避 2 个坑
1. **缺少 `cublasLt64_13.dll`**：官方 Windows release zip 不自带 CUDA 13 cuBLAS 运行库。升级解压后记得把旧版 `bin\cublas64_13.dll` 与 `bin\cublasLt64_13.dll` 拷入新版 `bin\` 目录，并在新版目录运行一次 `uv sync --frozen --no-dev`。
2. **显示器熄屏超时触发 WDDM 隐性降频 ~7%**：Windows 默认交流电 `VIDEOIDLE` 为 `900s`（15 分钟）。即使未休眠，一旦触发软件熄屏，实测 decode 和 prefill 会整体掉速约 `7%`。请运行仓库内置脚本 [`scripts/windows/disable-wddm-idle-throttle.ps1`](../scripts/windows/disable-wddm-idle-throttle.ps1)（或手动执行 `powercfg /change monitor-timeout-ac 0`）。

---

## 3. Colab L4 24GB（Linux）升级 `Basalt-Ada v0.12.0-ada.2` 与跨班接力

### 为什么推荐从 `v0.10.0-ada.2` 升级至 `Basalt-Ada v0.12.0-ada.2`
[`KurrynDev13/Basalt-Ada v0.12.0-ada.2`](https://github.com/KurrynDev13/Basalt-Ada/releases/tag/v0.12.0-ada.2) 已同步上游 `Basalt 0.12.0` 全部改进，并完整收编了此前观望的全部 `sm_89`（Ada Lovelace）专属优化与稳定性修复：
1. **同步上游 `0.12.0` 核心红利**：多 Agent 共享系统提示词槽位亲和防踢槽（`#4713`）、紧显存保留 DFlash 2 草稿图（`#5094`）、弹性加权专家缓存、`--vision dynamic` 大图自动缩放与长上下文 KV 保护（`#5202`）；
2. **完整收编 `sm_89` 专属内核优化**：
   - 无查表 `__byte_perm` E2M1→FP16 转换（`#203`）；
   - 等待 CPU 专家计算时预读下一层进 L4 的 **48 MB 大 L2**（`#205`）；
   - `sm_89` NVFP4 MoE prefill 改用 per-row INT8 `m16n8k32` / FP8 Tensor Core（`#206`、`#237`、`#240`）；
   - `cp.async` 专家块加载、寄存器内 7/8-row hyper-connection 读取与 Ada DFlash 2 tap 显式写入修复（`#259`、`#263`、`#265`、`67178c021`）。
3. **`ada.2` 工具调用与 Qwen4/Ada 稳定性加固**：相同匿名 Grammar 规则去重并将上限提升至 `262,144`（`#294`、`#304`，大幅改善多工具/MCP 大 Schema 解析）、修复 Ada 17–32 行 split GDN 递归与 FP8 scratch OOM 优雅报错（`#286`、`#295`、`#300`）、保留 `sm_100` 以下带符号 FP4 零值与 TF32 残差精度（`#318`），并恢复 `POST /v1/trim` 与 Request ID 透传。
4. **零迁移成本**：只需更新环境变量 `COLAB_BASALT_ADA_URL` 至 `v0.12.0-ada.2` 发行包即可，无需重新转换 `.basalt` 模型或修改现有 `version: 2` 配置（注意 `v0.12.0-ada` 系列起不再接受给取值型引擎参数传布尔值，且旧 `--control-vector*` 已替换为 `--adapter`）。

### L4 跨班专家热度接力机制
Colab L4 24GB 实测显存常驻 **`9,683 / 10,240`** 个专家（`94.5%`），其余 `~557` 个在 RAM 中靠自适应换入补热。
- 在 `basalt-colab.json` 中配置 `"expert-profile-save": "/content/qwen4-l4.prof"`（每 10 分钟在请求间隙原子写入 `81,940` 字节二进制文件）。
- 编排器在每次 11 小时热切换后、销毁旧会话前，先发 `POST /pause {"unload": true}` 触发落盘，再用 45 秒限时 best-effort 将 `/content/qwen4-l4.prof` 经 `gzip | base64` 拉回本地并按 `expert_cache.cpp` 二进制头（`uint32[5]` + `n_ranked × uint16[2]`）校验落盘；下一班启动时再通过 bootstrap 脚本嵌入预埋，让新 L4 第一条请求即获得满血专家命中率。
