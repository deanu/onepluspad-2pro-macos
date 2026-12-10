# A830 原生 Metal（Route 3）迁移路线图

分支：`nm-native-a830`。策略：**前期 Turnip / Route 3 并行，长期转向原生 Metal**。
本分支由维护者自行维护，不与上游 `dev` 对齐，也不以性能对比作为前置条件。

本文所有事实来自 2026-12-10 在本机（OPD2413 / erhai / SM8750 / Adreno 830
`0x44050001` / macOS 27.3 `26C5035r`）的实测与对公开源码的逐项核对。

---

## 1. 为什么现在可以做

### 1.1 用户态栈已经基本就绪

`native-metal-port/NativeMetal-a8xx` 是一份接近完整的 Route 3 用户态实现，
不是从零开始：

| 组件 | 现状 |
|---|---|
| `cpp/pm4-a830` | `A830IbBuilder`、gen8 描述符、A830 host 测试齐全 |
| `cpp/air-to-nir` | AIR → NIR → IR3，29 个文件 |
| `cpp/compiler-shim` | 已修 bindless lowering（见下），4 个文件 |
| `rust/metal-plan` / `rust/backend-xnu-adreno` | 16 / 5 个文件 |
| `objc/NativeAdrenoMetalV2` | `NMAdrenoMetalDevice` 插件前端，6 个文件 |
| ABI 结构 | method 17–21 的 `#[repr(C)]` 结构齐全（`abi.rs`）：scoped max=160、`0x8000_0000`、`NOTE_WORDS=30`、STATUS_PAGE=32 / FLEX=64 |
| A830 profile | gen1 参数已全部正确：`sub_gen=1`、GMEM 12 MiB、`A8XX_GEN1_SYSMEM`、`supports_double_threadsize=false`、`qctdd10982019_double_pvtmem_size=true`、`reg_size_vec4=96` |

**唯一的用户态开关**是 `rust/backend-xnu-adreno/src/chip.rs` 的
`ADRENO830_PROFILE.pm4_backend_ready`（当前 `false`）。FFI 在
`rust/native-metal-v2-ffi/src/lib.rs:8272` 据此拒绝 A830 的 live emitter；
A840 已经是 `true`。

### 1.2 底层提交能力已经真机证明

本分支（提交 `a6d884e` / `f4f6319`）已在真机跑通：

- `TEST COMPUTE_CS_A830: PASS` — IR3 compute shader，`out[0]=0xCAFEBABE`，`faults=0`
- `TEST TRIANGLE_A830_NATIVE: PASS` — 原生三角形，`exact_green=1682`，`faults=0`
- 根因修复：SSBO 访问必须用 `nir_address_format_vec2_index_32bit_offset`，
  否则 `stib`/`ldib` 的 BINDLESS 位（bit 8）为 0，硬件走未编程的
  `SP_CS_UAV_BASE`，读写被静默丢弃、零 fault。

### 1.3 内核缺口有公开参考

本机内核 ABI 只到 method 16（`Query=1 … BoImport=16`）。Route 3 需要
17–20（+ 可选 21）、STAT 状态页、scoped imports、抢占。

公开参考：`UniXNU/Adreno740`（MIT）有完整实现：

| 文件 | Adreno740 | 本机 PianoA830 | 判断 |
|---|---|---|---|
| `NativeAdrenoABI.h` | 260 行 | 193 行 | 补 method 17–20 + 状态页 |
| `NativeAdrenoVm.cpp` | 1782 | **1828** | 本机已是超集，补增量 |
| `NativeAdrenoSubmit.cpp` | **1766** | 621 | 主要缺口（manifest 路径） |
| `NativeAdrenoPreempt.cpp` | 230 | 无 | 需回移 |

method 21 `SubmitManifestFlex` **无公开内核实现**，但它是可选的
（`params.flags & 64` 才启用），不实现则回落 method 19，不阻塞路线。

### 1.4 并行加载机制已经确认

`nmm5` 源码注释确认：内核按进程名决定插件——`agx-nmv2=nmm5` 时
`AGXAccelerator` 只对 `nmm5` 回答 `MetalPluginName=NMAdrenoMetal` /
`MetalPluginClassName=NMAdrenoMetalDevice`。其它进程（含 WindowServer）
继续用现装的 `NativeAdrenoMetal`。这使两栈可以在同一台设备上并存验收，
无需替换现网插件。

### 1.5 bundle 装在哪里（不进 boot add-on，也不进 ESP）

三条路径要分清：

| 机制 | 装什么 | GPU bundle 在不在里面 |
|---|---|---|
| 只读 **Project APFS 卷**（`scratch-project.img`，启动时 union 覆盖 `/System/Library/Extensions`） | 现网 `NativeAdrenoMetal.bundle` + `libvulkan_freedreno.dylib` | ✅ 现网插件在这里 |
| sealed SystemOS（`macos_root`） | GPU 固件 `/System/Library/Firmware/Adreno830/{gen80000_*}` | ❌ |
| **boot add-on**（`NGPUADD2` / `/chosen/memory-map GpuAddon`） | kext 固件 pin（`EFI/UniXNU/firmware/...`）、传感器 pack | ❌ |
| **ESP**（`macos_esp`） | `BOOT.BIN`、`VERSION`、`UniXNU.efi`、`unixnu.toml`、`IDENTITY.BIN`、传感器 pack | ❌ |

完整链路：构建产物 `build/graphics/NativeAdrenoMetal.bundle` →
`tools/build-support/desktop.py:193-195` 写入 Project 卷的
`System/Library/Extensions/` → 内核 `project-image=1` 在 launchd 前只读叠加到
sealed system 同路径 → 设备 `/System/Library/Extensions/NativeAdrenoMetal.bundle/...`。
它不是烘焙进 sealed `root.img` 的，所以更新插件不必重做系统映像。

**我们要装的 native bundle 走另一条路**：`/Library/GPUBundles/NMAdrenoMetal.bundle`
——Data 卷上的独立目录，不打包进任何映像。并行测试只需要 scp 一个 bundle +
改启动参数（`native-gpu-backend=native agx-nmv2=nmm5`），不覆盖现网插件、
不动系统映像、不需要重打包。`metal-probe` 已把 `/Library/GPUBundles` 列为候选路径。

---

## 2. 阶段路线图

### 阶段 0 — 并行分支与开关（1 周）✅ 已完成

**目标**：建立可切换的构建，默认行为不变。

| # | 任务 | 交付物 | 验收 |
|---|---|---|---|
| 0.1 | 自建分支 `nm-native-a830` | ✅ `76f367f` 之前建立 | `git branch` 显示 |
| 0.2 | 加启动参数 `native-gpu-backend=turnip\|native`（默认 `turnip`） | ✅ `76f367f` | `tools/tests/gpu_backend_switch_test.py`：10 用例 + 3 构建检查全 PASS |
| 0.3 | 把 `NativeMetal-a8xx` 作为受控依赖纳入本分支 | ✅ `db12b82` | `third_party/nativemetal/`：227 文件、`SHA256SUMS` 全 OK、`PROVENANCE.md` |
| 0.4 | native bundle 构建脚本（参考 `nm.yml`） | ✅ `1c365db` | `preflight.py` 全 PASS；`bash -n` 通过；完整构建待 macOS runner |
| 0.5 | 参考材料入库 | ✅ `499bca5` | `references/iceland-route3/` |

**实现要点（与最初设想的差异）**：

- `native-gpu-backend` 是**字符串**参数，用 `PE_parse_boot_arg_str` 读取（不是整数）；
  `agx-nmv2=<name>[,…]` 限定哪些进程拿到 native 插件，其余进程（含 WindowServer）
  保持现网插件。插件名在 `AGXAccelerator::copyProperty()` 的三个重载里替换，
  只改 `MetalPluginName` / `MetalPluginClassName`，其它属性原样透传。
- 两个 token 加入 `USERLAND_BOOT_PREFIXES` 以保留在 CommandLine head，
  因此老内核的 `kern.bootargs` 回退也能读到。0066/0076 补丁自动携带新 token，
  **无需新增内核启动参数补丁**。
- `NativeMetal-a8xx` 领先公开 upstream **55 个提交**（含 A830 支持，公开 upstream
  根本没有 `cpp/pm4-a830`），所以**不能用 git submodule**，改为 vendor 精确快照：
  源 HEAD `5de5cba7…`、tree `f657970c…`、upstream base `e6fc480…`，227 文件 + SHA-256 清单。
- iPadOS/staged 的 `NativeAdrenoAccelerator.cpp` 不参与本 macOS kext 构建，未改。
- 构建脚手架刻意**不**在 vendor 代码里翻 `pm4_backend_ready`——那是阶段 2 的工作，
  在源树 `NativeMetal-a8xx` 做，然后重新切快照。

### 阶段 1 — 内核 ABI 回移（3–5 周，最大块）

**目标**：内核提供 Route 3 需要的全部 ABI 能力。

| # | 任务 | 参考 | 验收 |
|---|---|---|---|
| 1.1 | ABI 头：method 17–20、`NativeAbiNote`(30 words)、`NativeAdrenoSharedStatus` | Adreno740 `NativeAdrenoABI.h` | ✅ `047a27d` 结构 static_assert 通过 |
| 1.2 | STAT 状态页：`IOConnectMapMemory64` type `'STAT'`、magic `'ADRS'` v1 | 同上 | ✅ `test_a830fence`：IRQ 退休同步、seqlock 读、故障 epoch；与 `'FN'` 并存 |
| 1.3 | `Submit.cpp`：method 19 manifest 提交路径（40 access、4080 B） | Adreno740 `Submit.cpp` | ✅ `test_userclient` 22 blocks（含 7 个畸形 manifest 拒绝） |
| 1.4 | `Vm.cpp`：manifest 的 scoped 维护（`publishMappedScoped` / `acquireImportedScoped` / `needsAcquireWork`） | Adreno740 + 本机超集 | ✅ `test_p1vm` 78 checks；`test_vm` 零回归 |
| 1.4b | cpu_tag 跳过（OBS-3）与 `hasPinnedConflict` | Adreno740 | 待 NativeMetal 真的发 cpu_tag 后再做 |
| 1.5 | `Preempt.cpp` 回移（230 行） | Adreno740 | ✅ `test_preempt` 37 checks；模块 **EXCLUDED**，见下 |
| 1.6 | method 21（可选，最后做） | 无公开实现 | 不实现则确认回落 19 正常 |

**1.4 的取舍**：Adreno740 的 scoped 路径建立在一套 `care_` 兴趣位 + `work` 位掩码 + `kind` 统计上，
本机 VM 是另一套结构（paged 别名索引 + 只挂 GPU-只读 import 的 maintained 链表）。逐行照搬会
把两套记账混在一起，所以这里按本机结构实现同一语义：manifest 带 COMPLETE 位时只维护它点名的范围，
其余情况一律退回整表遍历。门禁 `piano-gpu-maint=scoped` 默认关闭，因此现网 Turnip 路径
（从不调用 scoped）与本机 method 1–16 的行为完全不变。cpu_tag 跳过（OBS-3）留到 NativeMetal
真的开始发 tag 之后再做——现在做只是空转。

**1.5 的关键限制**：Adreno740 的 `NativeAdrenoPreempt` 用的是 A6XX/A7XX 的
`CP_CONTEXT_SWITCH_*`（0x08a0/0x08a1/0x08a3）、`RB_CONTEXT_SWITCH_GMEM_SAVE_RESTORE_ENABLE`
（0x8e50）和 GMU keepalive（0x1f8c4）。**A830（chip_id 0x44050001, a8xx_gen1）上这些偏移
没有任何本机寄存器定义或真机探测证据**。所以本阶段只做源码回移 + 37 项主机单测，
并在 `scripts/build-adreno830.py` 的 `EXCLUDED` 里显式标注原因：它不进 kext、没有任何调用方。
把双 ring 抢占真正接进内核之前，必须先在设备上读这些寄存器确认行为；否则写 STOP 位
可能直接把 GPU 挂住。`ring_retired[1]` 也保持 0 直到那时。

**硬约束**：每步都跑 Turnip 老路径零回归测试。这是并行路线的生命线。

**selector 17 冲突（阶段 1.3 发现，必须记住）**：本分支的 `AGXDeviceUserClient::run()` 早把
selector 17 截给了 DisplayHold（16 B 记录、uid 0/88），而 Route 3 的 ABI method 17 是
SetPriority（两个 u32）。现在 `externalMethod` 的 17 号条目改成可变长度，`run()` 按
`input_size` 分流：16 B → DisplayHold，8 B → SetPriority。18/19/20 是新增表项，不与任何
私有方法号冲突。DisplayHold 在仓库里没有用户态客户端，所以这个折中是安全的；等阶段 3
拿到 NativeMetal 真实调用序列后，如果 SetPriority 根本不被调用，可以再把它收回去。

### 阶段 2 — 打开 emitter，最小提交闭环（1–2 周）

**目标**：Route 3 路径能在真机上提交并取回正确结果。

| # | 任务 | 验收 |
|---|---|---|
| 2.1 | `chip.rs:228` `pm4_backend_ready: true`；同步修 `lib.rs:9582` 断言 | cargo 测试全绿 |
| 2.2 | 复用 `nm_pm4_cs` / `nm_pm4_triangle` 作闭环判据 | native 路径下 `faults=0`、`out[0]=cafebabe` |
| 2.3 | 接 `air-to-nir`，验证 shader `.base0` / BINDLESS bit8=1 | 自动断言（见 §4.2） |
| 2.4 | 对照 `a8xx-host-tests.txt` 的 A830 golden 值校验 emitter | words 数 / wait 计数一致 |

**注意**：2.1 可以提前做，不必等阶段 1 全部完成——直接 ABI 路径（我们的 smoke）
不依赖 manifest，可以先点亮 emitter。

### 阶段 3 — 接上 Metal 前端，第一帧（2–4 周）

**目标**：完整 Route 3 栈端到端出图。

| # | 任务 | 验收 |
|---|---|---|
| 3.1 | 从源码构建 `NMAdrenoMetal.bundle`，独立目录安装（不覆盖原装） | bundle id 正确、codesign 通过 |
| 3.2 | 从 `references/iceland-route3/clients/nmm5.m` 构建 nmm5（MIT） | ad-hoc 签名、4 KiB pages |
| 3.3 | 用 `agx-nmv2=nmm5` 让内核只对 nmm5 回答 native 插件 | device step PASS，名字为 A830 |
| 3.4 | 跑 nmm5 全项 | device / buffer / blit / compute / queue / px 全 PASS |
| 3.5 | 接 WindowServer 合成（单独进程白名单） | 桌面出图、`gpu_fault_reset=0`、无 CB 错误 |

### 阶段 4 — 并行稳定（持续）

- 两栈并存：Turnip 作基线回退，native 逐步默认开启
- 长时间稳定性、fault 计数、GPU 重启恢复数据
- 回移 iceland 的实战修复（MIT，见 §4.3）：
  - patch #30：编译缓存 key 包含 patch 系列 hash（防旧缓存命中）
  - patch #21：fence wait 超时后轮询共享状态页（诊断 + 代次同步）
  - patch #67：sparse `PlannedOp` discriminant（避免 PAC trampoline 踩 x16）
  - patch #15：gen8 用 `CACHE_CLEAN` 而非 `CACHE_FLUSH7`（本分支已独立验证）
  - patch #16：`CP_WAIT_FOR_ME` before `CP_MEMCPY`
  - patch #18：接受 ir3 branchstack 64
  - patch #61：undef-phi/alu 环折叠

### 阶段 5 — 默认切换

- native 稳定后把默认 backend 改为 `native`
- Turnip 保留为可切换回退，源码快照不删
- 最终视情况决定是否移除 Turnip 路径

---

## 3. 工期汇总

| 阶段 | 工期 | 性质 |
|---|---|---|
| 0 | 1 周 | 已部分完成 |
| 1 | 3–5 周 | 硬骨头，动内核 submit/VM 核心 |
| 2 | 1–2 周 | 可提前部分进行 |
| 3 | 2–4 周 | 集成验收 |
| 4 | 持续 | 并行稳定 |
| 5 | — | 默认切换 |

单人估约 **2–3 个月**（比 issue #162 原估乐观，因为用户态已就绪、A830 底层已证明、
a8xx 后端有 MIT 公开来源）。

---

## 4. 从 iceland 借鉴的三件事

### 4.1 构建门禁（直接抄）

- 所有第三方源按 40 字符 commit pin，构建前校验
- patch 系列先核 SHA-256，应用后核 **Git tree id**（不是 commit）
- hygiene：静态扫 forbidden libs（`vulkan`/`turnip`/`llvm`）与符号（`vk*`/`tu_*`/LLVM）
- PAC rewrite 后断言 `0 x30 left`
- `codesign --verify --strict`

### 4.2 IR3 产物的自动断言（最高优先级）

这次的根因（BINDLESS bit8 为 0）**没有被任何检查捕获**——所有"逐字段核对"
都只看了 isaspec 的 bitset 名字 `stib.b`。借鉴 `shader-check.yml` 的 golden 思路：
对每条生成的 `stib`/`ldib` 解码二进制 bit 8，断言为 1 且反汇编带 `.base0`。
这样能永久防住同类回归。

### 4.3 编译缓存 key

参考 patch #30：把整个 compiler patch 系列的 sha256-12 编进 revision，
加载端校验 header，不匹配则重编（不删旧）。本地 `spirv2ir3_a830` 有同样隐患——
shim 刚改过，旧缓存可能产出 BINDLESS=0 的 shader。

---

## 5. 风险与边界

1. **两栈不能同时加载**。必须经 `native-gpu-backend` 二选一；同时加载会争
   `AGXAccelerator` user client 与 BO 池。
2. **内核 ABI 回移必须零回归**。阶段 1 的每一步都带 Turnip 测试。
3. **method 21 无公开实现**。先回落 19；若确实需要再自行实现。
4. **不要覆盖设备现装插件**。它是 `org.droidvm.NativeAdrenoMetal`，12/12 PASS。
   native bundle 是另一套 id，独立安装。
5. **A830 是 gen1，不要照搬 A840 的 gen2 规则**（VSC binning、sysmem-first、
   MSAA D/S resolve、LRZ tiling flush）。以 Turnip 的 `A8XX` 分支为准。

---

## 6. 参考

- `references/iceland-route3/` — 本仓库内的 pinned 参考材料（MIT）
- `UniXNU/Adreno740` — 内核 ABI 17–20 + STAT + scoped + Preempt 的 MIT 公开实现
- `mzakamin-hub/iceland-gpu-userland@nm-a840-up12` — 67 个 NativeMetal patch + 103 个 Mesa patch、CI 门禁、shader-check
- `issues/162`（upstream）— 路线对比与 owner 决策背景

最后更新：2026-12-10
