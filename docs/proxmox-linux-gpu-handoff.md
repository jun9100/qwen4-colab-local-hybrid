# Proxmox VE 单卡双机全自动交接指南（无头 Linux Basalt ↔ Windows 11 游戏机）

[English](proxmox-linux-gpu-handoff.en.md) · **简体中文**

如果你把单张独立显卡（例如 **RTX 5060 Ti 16GB**）直通给 Proxmox VE（PVE）宿主机上的 **Windows 11 游戏/桌面虚拟机**，平时为了兼容游戏只能在 Windows 下跑大模型，会吃掉大量 WDDM 显存开销与额外延迟。

本方案在同一台 PVE 宿主机上并行维护一台轻量 **Ubuntu 24.04 无头 Linux 推理虚拟机**，通过 Proxmox 原生 `hookscript` 实现**单卡与大内存的全自动互斥热交接**：
- **Windows 开机** → 自动优雅关停 Linux 推理 VM（落盘 `.prof` 专家热度表）→ 等待 PCIe 预留与内存释放 → Windows 无痛接管显卡（实测 `5.5s` 释放、`13s` 启动完成、零 Code 43）→ 触发 **Webhook 通知**；
- **Windows 运行期间** → 任何手动或定时启动 Linux 推理 VM 的操作均会被 `pre-start` 钩子拦截，绝对保证 Windows / 游戏优先权；
- **Windows 关机** → 跳过宿主机关机 / Windows 重启 / 备份锁等边界条件后，异步拉起 Linux 推理 VM → 等待 `Basalt v0.12.0 /health` 返回 `loaded: true`（冷启到模型满载实测约 **`52.5s`**）→ 触发 **Webhook 通知**。

---

## 一、为什么把 16GB 显卡迁移到无头 Linux VM？（同卡同题实测）

同一台 PVE 宿主机（6 核 12 线程 CPU、64 GiB DDR4-2666、PCIe Gen 4 x8、RTX 5060 Ti 16GB），同一份 `Qwen4-35B-A3B` NVFP4 模型与 `Basalt v0.11.0`（`kv=nvfp4`、`262K`、`max-running=2`、`dflash2`、`T=0.2`）同题实测对比：

| 指标 | Windows 11 VM (`v0.11.0`) | 无头 Ubuntu 24.04 VM (`v0.11.0`) | 变化 / 说明 |
| --- | --- | --- | --- |
| 服务重载耗时 | `22.7s`（加载 `29.3 GiB`） | **`16.5s`**（加载 `41.9 GiB`，`2,334 MB/s`） | 快 `6.2s`；冷启动整机到就绪约 `51–54s` |
| 常驻显存专家数 | `6,437 / 10,240`（`10,864 MiB`） | **`6,994 / 10,240`**（`11,804 MiB`） | 甩掉 WDDM，多出 **`+1.0 GiB`** 显存 / **`+557` 个热专家** |
| 显存模型占用 / 剩余 | `12.8 GiB` / 剩 `856 MiB` | `13.8 GiB`（总 `15,220 / 16,311 MiB`）/ 剩 `630 MiB` | 待机 `37°C (24W)`，满载 `51°C (124W)` |
| **Python 线程安全 LRU (`1024 tok`)** | `253.2 tok/s` / TTFT `0.28s` / 总 `4.32s` / 命中 `94.1%` | **`357.9 tok/s` (+41.4%)** / TTFT **`0.12s` (-57%)** / 总 **`2.97s`** / 命中 **`97.8%`** | DFlash 2 接受率 `77.0%` (`dl=4.99`)，`pcie=0.0%` |
| **NVFP4 对比 JSON (`512 tok`)** | `200.9 tok/s` / TTFT `0.42s` / 总 `2.96s` / 命中 `97.0%` | `182.7 tok/s` / TTFT **`0.25s` (-40%)** / 总 `3.02s` / 命中 `96.4%` | 本次 `T=0.2` 草稿接受率波动（`dl=2.26` vs `2.87`），但 TTFT 降 40% |
| **`io_uring` vs `epoll` (`1024 tok`)** | *(未测)* | **`186.1 tok/s`** / TTFT **`0.15s`** / 总 `5.63s` / 命中 **`98.6%`** | `dl=2.20`，`pcie=0.0%` |

### 44 GiB 无头 Linux VM 内存账本（`ple-io: "ram"` vs `"direct"`）

当无头 Linux VM 分配 `44 GiB`（`45056 MiB`）且开启 `ple-io: "ram"` 时：
- 冷专家 RAM 驻留 `17.4 GiB` + `ple-io=ram` n-gram 表 `10.7 GiB` + OS / CUDA 固定页 `~6 GiB` = **`~34 GiB`**；
- 机内可见 `43 GiB` 中剩余约 **`8.1 GiB` available**；扣除 Basalt 默认 `2.5 GiB` 最小剩余内存保护线后，**实际可用内存对话缓存上限约为 `5.5–6 GiB`**（模板 [`configs/basalt-rtx5060ti-16gb-linux.example.json`](../configs/basalt-rtx5060ti-16gb-linux.example.json) 已按实测设为 `6144 MiB`）。
- **如何取舍**：
  - 单请求极速响应 + `~6 GiB` 内存对话缓存 → 保持 **`"ple-io": "ram"`**；
  - 若需要高频多 Bot 超长上下文并发（需要 `14–16 GiB` 内存对话缓存）→ 改为 **`"ple-io": "direct"`** + `"ple-row-cache": 2097152`，即可立刻释放 `10.7 GiB` 内存给 `conversation-cache-mib`。

---

## 二、工作原理与关键避坑设计

```mermaid
sequenceDiagram
    participant U as PVE WebUI / CLI / 桌面
    participant H as hookscript (gpu-handoff-hook.sh)
    participant P as pve_gpu_handoff.py
    participant L as Linux VM (Basalt v0.12.0)
    participant W as Windows 11 VM
    participant WH as Webhook 通知

    Note over L: 平时运行，持有 RTX 5060 Ti 与 44 GiB RAM
    U->>W: 启动 Windows 11 (qm start)
    W->>H: pre-start 钩子 (同步阻塞)
    H->>P: hook <WIN_VMID> pre-start
    P->>L: qm shutdown (60s 优雅停机保存 .prof，超时兜底 qm stop)
    P->>P: 等待 PID / .cleanup / pci-id-reservations 清空
    P-->>W: 返回 0，QEMU 启动并接管 RTX 5060 Ti
    W->>H: post-start 钩子
    H->>P: systemd-run 异步发送 Webhook
    P->>WH: 通知「Windows 已开机接管资源」

    Note over W: Windows 运行期间尝试启 Linux VM 会被 Linux pre-start 直接拒绝

    U->>W: Windows 正常关机
    W->>H: post-stop 钩子 (PVE 9.x 在 vm_stop_cleanup 中执行)
    H->>P: 校验非宿主机关机 / 非重启 / 非备份锁 / 未暂停
    P->>P: systemd-run 异步 return-to-linux (4s 防抖)
    P->>L: qm start 启动 Linux VM
    P->>L: 轮询 /health 等待 loaded=true (释放锁，允许随时被 Windows 抢占)
    P->>WH: 通知「Linux VM 与 Basalt 已就绪」
```

### 五个生产级避坑细节

1. **两台 VM 配置里静态保留 `hostpci0`，不要在钩子里动态 `qm set` 修改当前 VM**：
   - 在 Proxmox VE 中，`pre-start` 钩子执行在 `qm start` 已加载配置并持有 VM 配置锁之后；若在钩子里尝试给正在启动的 VM 改 `hostpci0`，会死锁或配置不生效。
   - 正确做法是**两台 VM 都静态配置同一 `hostpci0`**（Windows 带 `x-vga=1`，Linux 不带），靠 `pre-start` 互斥停机 + 等待 `/run/qemu-server/pci-id-reservations` 清空即可零冲突切卡。
2. **必须用 `systemd-run --no-block --collect` 异步化 `post-stop` 交还与 Webhook**：
   - `post-stop` 运行在 `qm cleanup` 的 VM 锁上下文里；绝对不能在钩子内同步阻塞等待 50 秒模型加载或远程 HTTP 超时，否则会卡住 PVE 任务队列。
3. **重启 / 宿主机关机 / 备份锁三重防误触**：
   - Windows 内部点“重启”不会退出 QEMU 进程，不会触发 `post-stop`；
   - 通过 PVE WebUI 点 `Reboot` 会创建 `/run/qemu-server/<WIN_VMID>.reboot`，脚本检测到该标记即放弃交还；
   - PVE 宿主机关机/重启时检测 `systemctl is-system-running == stopping` 与 `pve-guests.service == deactivating`，避免关机时反向拉起 Linux VM；
   - 检测 `lock: backup / rollback / migrate`：`post-stop` 期间不误启 Linux VM；`pre-start` 遇到 `lock: backup`（`vzdump` 备份关机态 Windows 拉起临时暂停 KVM）时若 Linux VM 正在运行则直接拒绝（绝不误停推理服务），若 Linux 已关机则静默放行并在 `post-start` 抑制「Windows 已开机」假通知。
4. **锁不能跨越模型加载期，允许用户中途反悔**：
   - `return-to-linux` 仅在 `qm start <LINUX_VMID>` 期间持 `/run/gpu-handoff.lock`，启动后立即释放锁进入 `/health` 轮询；若在加载模型中途用户立刻又开了 Windows，监控循环检测到 `win_wanted` 标记后静默退出且不发过期通知。
5. **关机超时兜底 + `flock` 句柄隔离**：
   - 所有子进程调用使用 `close_fds=True`，彻底杜绝 QEMU 继承文件锁 FD 导致后续操作假锁死。

---

## 三、部署步骤

### 1. 准备无头 Linux GPU 虚拟机（以 Ubuntu 24.04 为例）

1. 在 PVE 上创建 Linux VM（Q35 + OVMF + `cpu: host` + `balloon: 0` + `qemu-guest-agent` + `onboot: 0`，静态分配局域网 IP 与 `44 GiB` 内存，硬盘建议 `120–160 GiB`）。
2. 在 VM 内安装 NVIDIA Open 驱动（如 `nvidia-driver-595-open`）、CUDA 13 cuBLAS（`libcublas-13-5`）与官方 Linux 版 `Basalt v0.12.0`。
3. 放入模型包与配置：
   - 创建运行目录：`sudo mkdir -p /opt/llm/logs /opt/llm/secret && sudo chmod 700 /opt/llm/secret`
   - 配置模板：[`configs/basalt-rtx5060ti-16gb-linux.example.json`](../configs/basalt-rtx5060ti-16gb-linux.example.json) → `/opt/llm/basalt_config.json`
   - 服务单元：[`deploy/systemd/basalt-qwen4.service.example`](../deploy/systemd/basalt-qwen4.service.example) → `/etc/systemd/system/basalt-qwen4.service`（内置 `ConditionPathExists=/dev/nvidia0` 和 `TimeoutStopSec=45`，无卡维护启动自动跳过、关机优雅保存 `.prof`）
   - 密钥文件：`/opt/llm/secret/apikey.txt`（`chmod 600`，注意不要带尾随 `\r\n`）。

### 2. 在 PVE 宿主机安装自动交接套件

```sh
# 1) 在 local 存储启用 snippets（请先用 cat /etc/pve/storage.cfg 查看原有 content，再追加 ,snippets；PVE < 8.2 去掉 import）
pvesm set local --content iso,vztmpl,backup,snippets
mkdir -p /var/lib/vz/snippets

# 2) 安装核心引擎、钩子包装器、控制 CLI 与环境配置
install -m 0755 scripts/proxmox/pve_gpu_handoff.py /usr/local/sbin/pve_gpu_handoff.py
install -m 0755 scripts/proxmox/gpu-handoff-hook.sh /var/lib/vz/snippets/gpu-handoff-hook.sh
install -m 0755 scripts/proxmox/switch-gpu.sh /usr/local/sbin/switch-gpu.sh
install -m 0600 scripts/proxmox/pve-gpu-handoff.env.example /etc/pve-gpu-handoff.env

# 3) 编辑 /etc/pve-gpu-handoff.env，填写你的 VMID、PCI 地址、健康检查地址与 Webhook 配置
nano /etc/pve-gpu-handoff.env

# 4) 给两台 VM 静态绑定同一 PCIe 显卡并挂载 hookscript（请按实际 VMID 和 PCI 地址修改）
qm set 103 --hostpci0 0000:01:00,pcie=1,x-vga=1 --hookscript local:snippets/gpu-handoff-hook.sh
qm set 107 --hostpci0 0000:01:00,pcie=1 --hookscript local:snippets/gpu-handoff-hook.sh
```

### 3. 联动混合编排器（无头 Linux 模式）

使用本方案时不再需要 Windows 上的 `llm_ctl.py` 守护进程：
1. 在编排器 `config.env` 中将 `BASALT_URL` 指向无头 Linux VM（例如 `http://192.0.2.20:8080`），并**将 `LLM_CTL_URL` 留空**（`LLM_CTL_URL=""`）。
2. 在统一网关（Sub2API）中把本地独显账号的 `base_url` 更新为 `http://192.0.2.20:8080/v1`。
3. 编排器会自动进入 `headless-linux` 模式：直接通过 `BASALT_URL/health` 判定本地卡是否可用——Windows 开机时 Linux VM 关机、探活自然返回不可用，编排器按 `LOCAL_FAILURE_BACKOFF_MIN` 优雅退避并保持/切回 Colab L4；Windows 关机后 Linux VM 自动就绪，下次巡检即可恢复可用。

---

## 四、日常运维命令

```sh
switch-gpu.sh status       # 查看两台 VM 状态、PCI 占用、自动交还模式与最近日志
switch-gpu.sh pause        # 临时暂停自动交还（跨重启自动恢复；拆机/维护前推荐）
switch-gpu.sh resume       # 恢复自动交还
switch-gpu.sh disable      # 持久关闭自动交还（跨重启生效）
switch-gpu.sh to-windows   # 手动切给 Windows（触发钩子停 Linux + 推 Webhook）
switch-gpu.sh to-linux     # 手动切给 Linux（优雅关 Windows + 拉起 Linux 等就绪 + 推 Webhook）
```

---

## 五、进阶可选：为无头 Linux VM 直通独立 NVMe SSD 的避坑要点

如果你希望把 34–42 GiB 模型文件与 PVE 系统盘彻底隔离，可以将一块闲置的独立 M.2 NVMe SSD（要求位于独立 IOMMU 分组）以 `hostpci1` 直通给无头 Linux 推理 VM：

1. **早期绑定 `vfio-pci` 前务必确认 Vendor:Device ID 全局唯一**：
   - 将目标 NVMe 控制器的 PCI ID（如 `126f:2263`）加入 `/etc/modprobe.d/*vfio*.conf` 的 `options vfio-pci ids=...` 并执行 `update-initramfs -u` 之前，先运行 `lspci -nn -d <vendor:device>` 确认宿主机上**没有同款型号的系统盘**，避免开机把 PVE 系统盘一起抢进 `vfio-pci`。
2. **慧荣 SM2263XT 等 DRAM-less NVMe 主控的 `MSI-X` BAR0 重叠报错**：
   - 部分消费级 NVMe（例如采用 Silicon Motion **SM2263XT / `126f:2263`** 主控的硬盘）固件在 16K BAR0 中将 `MSI-X` 向量表（`Count=22`，`0x2000..0x215F`）与 `PBA`（`0x2100`）声明重叠，QEMU 启动时会直接拒启并报错：
     ```text
     vfio 0000:05:00.0: failed to add PCI capability 0x11[0x50]@0xb0: table & pba overlap, or they don't fit in BARs, or don't align
     ```
   - **修复方法**：给该 NVMe 设备单独添加 QEMU MSI-X 重定位参数（仅作用于 `hostpci1`，不影响 `hostpci0` 显卡）：
     ```sh
     qm set 107 --hostpci1 0000:05:00,pcie=1 --boot order=hostpci1 \
       --args "-set device.hostpci1.x-msix-relocation=bar2"
     ```
   - 迁移后务必实测一次「关机 → 再开机」的冷启 FLR 复位循环，确保宿主机 `vfio-pci ...: resetting → reset done` 与客机内核均零报错。
3. **直通 NVMe 的零密钥 SMART 定时监测**：
   - 硬盘直通后 PVE 宿主机的 `smartd` 无法再直接读取该盘；建议在 Linux VM 内安装 `nvme-cli`，在 PVE 宿主机通过 QEMU Guest Agent 定时采集 JSON 读数（无需在 VM 内放任何 SSH 或 Webhook 密钥，VM 关机期间自动静默跳过）：
     ```sh
     qm guest exec 107 -- nvme smart-log -o json /dev/nvme0
     ```
   - 重点监控 `critical_warning != 0`（如 Bit 3 = `0x8` 固件只读锁）、`avail_spare` 下跌、`media_errors` 增长与温度告警线，异常时直接复用宿主机 Webhook 推送告警。
