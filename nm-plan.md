<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Erhai · Adreno 830 原生 Metal 开发计划

更新于 2026-12-14。开发范围为 deanu 的 mine 仓库，分支 `nm-native-a830`。第一目标是让指定进程经 Metal API 在 A830 上完成可验证的离屏绘制。保留 Turnip 作为默认桌面、对照和恢复路径。暂不安排上游合入、远程改写或默认切换。

## A0 · 双仓库集成

- [x] [NativeMetal-A830](https://github.com/deanu/NativeMetal-A830) 的 main 和 dev 初始指向 7b4e867。用户态日常开发走 dev。main 是集成基线，尚未通过目标系统验证。以 pins/nativemetal.lock.toml 中的提交和树为准。
- [x] 修复 A830 时间戳字段与 Mesa 头文件不一致，独立仓库 tools/test-a830 在 WSL 通过 ASan/UBSan 74 项检查。完整编译、签名和安装留待 A5。
- [x] 系统分支保留内核、部署与测试。native-metal/BackendSelector.h 负责进程选择，NativeMetalABI.h 保存 Route 3 扩展。原始 third_party/nativemetal 快照只供历史核对，目标构建验证前保留。
- [x] 每次同步主线或升级用户态后执行 `tools/native-bundle/check-integration`。按 [构建说明](tools/native-bundle/README.md) 验证本地开发提交，再更新固定版本并从远端复测。保留系统与用户态两份提交号。
- [ ] 核对实际设备的启动参数解析、插件加载和窗口合成。切换方式为启动时选择，不支持运行中热切换。
- [ ] 通过 Mac 构建和 B/C 后评估归档旧快照。不要将私有路径、原始日志、签名材料或 Apple 产物提交到公开仓库。

| 启动配置 | 预期行为 |
|---|---|
| 默认、未知值或 `native-gpu-backend=turnip` | 所有进程用 Turnip |
| `native-gpu-backend=hybrid agx-nmv2=nmm5` | 仅 nmm5 使用新插件。名单为空、过长或无效则保留 Turnip。WindowServer 不进入名单 |
| 旧 `native-gpu-backend=native agx-nmv2=nmm5` | 保留按名单选择。新实验统一使用 hybrid |
| `native-gpu-backend=native` 无名单 | 全局原生，含 WindowServer。桌面验证前不要使用 |

若启动链丢失整个名单参数，旧 native 配置将成为全局选择，因此受控实验只用 hybrid。插件加载失败后没有自动恢复机制。

## 起点与证据

- [x] 取回 `mine/nm-native-a830@57426c8`，本地恢复点 `backup/nm-native-a830-57426c8`。旧共同基底 `9c992f0`。历史提交号可从恢复点追溯。
- [x] 变基到 `origin/main@aa23e88`，当时 `mine/main@af3cfcc` 落后 155 个提交。变基后代码头 `9d203a7`。已推送变基结果。后续开发基于本地变基结果，勿直接 pull 合并旧历史。
- [x] 核对 `git range-diff 9c992f0..57426c8 aa23e88..9d203a7`，29 个提交一一对应。仅 76f367f → 6c40b8b 有补丁差异。沿用 main 删除的旧头文件 PianoBootArgs.h 和移除 union-hide-lower 的决定，保留 PE 读取和 Turnip 默认值。
- [x] 变基后 WSL 实跑下列四组测试及 shell 语法检查通过。预检失败已复现，列为 A1。尚未构建新 kext、bundle 或连接设备。

```sh
python3 -B tools/tests/gpu_abi_header_test.py
python3 -B tools/tests/gpu_abi_methods_test.py
python3 -B tools/tests/gpu_backend_switch_test.py
python3 -B tools/tests/nativemetal_vendor_test.py
bash -n tools/native-bundle/build-native-bundle.sh
python3 -B tools/native-bundle/preflight.py
```

[Flash 旧路线图](docs/NATIVE-METAL-ROADMAP.md) 保留为历史资料。标记完成需区分源码检查、主机运行、目标构建和设备实测。旧记录中的 8 PASS 与 12/12 属于现装插件基线，待按同一版 nmm5 逐项重测。旧版直接 PM4 测试使用 GLSL → SPIR-V → IR3，尚无完整 Metal → AIR → NIR → IR3 → PM4 的本机通过证据。

## A · 复核 Flash 代码与构建

- [x] A1 已从 UniXNU 基底 e6fc480 重建 227 个文件，树 c86cd27e 与记录一致。原始 55 个本地提交未找到，使用快照导入 442f54e。旧预检的三项失败已解决。重新拉取固定版本通过，错误提交、树、工作区改动及关闭 A830 profile 均被拒绝。
- [x] A2 主机复核和修复。按连接打开时的插件选择区分查询结果。保留 Turnip 原语义，原生只声明 HostImport、Manifest 和默认模式下已绑定的 STAT。piano-gpu-maint=scoped 时隐藏 STAT 并拒绝映射，避免硬件完成早于缓存同步。设备探针此时加 --scoped，另测 WAIT_FENCE 回退。原生不把 GPUPrivate 当成 MemoryPressure，不宣告 Seed、SurfaceGen 或双环抢占。
- [x] A2 方法 19 与方法 5 共用电源、锁、重试、Fence 和故障记录。根据 HasCpuTags 解码 40×24 或 60×16 字节记录。启用 scoped 且清单完整时，按作业保留需要完成维护的范围；关闭时保留原有路径。
- [x] A2 单环无法兑现调度优先级，合法 SetPriority 提示返回 Unsupported，非法值仍拒绝。DisplayHold 的 16 字节记录和 UID 权限分支不变。STAT 的并发写入合并到单一发布者，提交、完成、恢复和挂起计数变化时刷新。
- [ ] A2 设备复核移交 B2。仅在允许设备操作后，以 hybrid 名单 stage1_probe 运行新版探针。另测非名单、WindowServer、空名单、过长参数及 UID 0/88 以外的拒绝路径。核对真实 XNU 参数解析、实际插件映像和 STAT 读数。
- [x] A3.1 静态审查（2026-12-14，用户态 7b4e867）。macOS 非 mock 的 nm_v2_device_create 调用 IoKitAdrenoTransport::open，使用 NTNL 探测，失败后尝试 0xC0DE。NativeAdrenoPublish.cpp 的 externalMethod 按 selector 1–20 和结构尺寸直接分派，没有 NTNL 解包，clientMemoryForType 对 0xC0DE 返回 Unsupported。stage1_probe 直调成功也不能证明插件能初始化。
- [x] A3.1 本地主机实现。NativeMetal-A830 的 dev 工作树用 a830-direct 特性直调 0x4147 连接，常规调用与 FFI 快速等待均覆盖。仅 A830 构建启用两个芯片 ID，默认传输不变。拒绝短回复、非原生 flags、错误地址窗口及无效队列。方法 5 固定 3104 字节，19 固定 4080 字节，19 失败不重放。Rust 目标 arm64e-apple-darwin，Clang 保持 arm64e-apple-macos27.0。
- [x] A3.2 主机 ABI 对照。系统仓库运行 `python3 tools/tests/a830_wire_test.py ../NativeMetal-A830`，比较 C 探针、C++ ABI 与 Rust 的 20 个 selector、27 个共享结构和常量。17 只作提示，20 返回 Unsupported，21 不发送，禁用 3872 字节的旧 scoped 方法 5。无 STAT 时回退到方法 6。内核夹具在 scoped 两态验证 40/60 条访问、越界和畸形、超时、引用保留与释放。抢占仍排除。
- [x] A3 系统 pin 已固定到 dev 的 27363d17efad28faef28a29dd572d8d7a7340e0a，树 b7a208cc4333b3de49c96ba6e39aed93715b5634。从 GitHub 重新抓取并通过 check-integration。用户态 main 保留 7b4e867。
- [ ] B2 核实真实进程 selector 权限、STAT 映射、合法提交、缓存回读和等待。设备操作先按文末检查回滚。
- [x] A4 Rust 主机测试通过，默认 125 项，A830 直连 129 项。Ubuntu ASan/UBSan 补测抢占模拟 37 项通过。抢占仍排除在驱动构建外。
- [ ] A4 Ubuntu 主机夹具：基线 a4f25fb 和 A2 修改后均在 test_vm.cpp 第 73 行初始化 programmer 时编译失败，test_submit 均报告 130 个分配共 49,655,944 字节未释放。定位两项后复测，在 macOS 另跑 run-host-tests.py 的 fence、vm、submit、userclient、preempt。
- [ ] A4 编译器复核：AIR 的 ir3_pipeline.cpp 调用了 mark_nonuniform_bindless_accesses，独立 compiler_shim.cpp 未见同名处理。核实两条编译路径的 IR3 指令和描述符，重新生成三角形和计算输入并解释差异。
- [ ] A5 在匹配 SDK 的 macOS 环境分别构建内核集合、启动包及独立 NMAdrenoMetal.bundle。核对 Mesa 交叉编译、Rust target、头文件、链接对象、PAC、arm64e、最低系统版本、签名和加载依赖。确认无 Vulkan、Turnip、metal2vulkan、libLLVM 运行时依赖，记录输入版本和产物散列。

**通过条件**　六条主机命令全部通过，反例能失败，目标产物可复建。新路径失败时先定位所在层，不以源码字符串匹配替代真实执行。

## B · 在 OPD2413 上复验底层路径

设备连接、安装、重启、启动参数和休眠操作按当次明确授权分别执行。先确认可恢复的 Turnip 启动环境，保留原插件。遇到 GPU fault、reset、超时、黑屏或重启，停止扩大测试范围，保存脱敏证据并按授权恢复。

- [ ] B1 使用同一版 nmm5 记录原系统和新内核默认 Turnip 的插件标识、子项明细、启动时间及 GPU 日志。核实原有桌面、DisplayHold 和应用无回归。用 kern.boottime 和实际日志交叉核对，不能将缺失的计数器当成零。
- [ ] B2 运行 tools/nm-abi-probe/stage1_probe.c。逐项核验 FN/STAT、17 两种调用、18、19 拒绝路径和 20。按实际 check 调用记录结果，随后另测合法 method 19 提交、Fence 退休、回读和释放。探针本身不提交 PM4。
- [ ] B3 在 paged 模式重跑 tools/nm-pm4-smoke 的 clear、copy、compute、triangle。复核历史 a6d884e / f4f6319 的 out[0]=0xCAFEBABE、stray=0，以及 eabe2bd 的 64×64、1682 个精确绿色像素。比对整帧参考、边界、背景和错误计数，不能只看超过 1000 像素的 PASS。
- [ ] B4 排查三角形 Fence 后固定等待 100 ms 的问题。对照 Turnip 的缓存维护、完成信号和 CPU 映射，交替帧颜色与序号检测旧帧。定位后移除对固定等待的依赖。建议连续 1000 次结果一致，零超时、错帧、fault、reset。

**通过条件**　默认栈无回归，新 ABI 正反例符合预期，GPU 结果正确且同步可重复。任一步失败先复现并修复，暂不切换桌面。

## C · 首个真正的 Metal 应用帧

- [ ] C1 新插件独立安装，核实实际加载目录和签名。仅对 nmm5 选择 native，核对其加载映像、bundle 标识和构建散列，同时证明 WindowServer 与对照进程仍走 Turnip。
- [ ] C2 依次验证 device、buffer、blit、compute、queue、像素回读。记录原生提交调用、实际 selector 与 Fence，不以设备名称判断后端。测试 20/21 缺失时的真实行为。
- [ ] C3 从 Metal 源码或已知 metallib 开始，追踪 AIR → NIR → IR3 → A830 PM4。以动态输入的计算任务和离屏彩色三角形验证读写，复测冷、热缓存及错误着色器。排除预生成 IB、旧缓存或 Turnip 代跑。

**通过条件**　进程、编译链、提交链和像素结果四项证据齐全，连续运行无异常。此时才标记原生 Metal 首帧完成。

## D · 合成、稳定性与性能

- [ ] D1 从单窗口开始，验证 IOSurface 跨进程共享、透明混合、纹理、Drawable 回收、队列并发和进程退出。再单独评估 WindowServer，分别记录截图及实体屏幕观察。
- [ ] D2 在可恢复条件下测试 Finder、Safari、Chrome、Core Image、多窗口和长时间运行。跟踪驻留内存、Fence 延迟、故障和 DPU 交接。另行授权后验证睡眠唤醒及首帧。
- [ ] D3 同一硬件、系统、刷新率、温度范围和工作负载下重复对比 Turnip 与原生路径，区分冷启动和稳态。记录 FPS、P50/P99 帧时、CPU、内存及可测功耗。按实测瓶颈决定 GMEM、UBWC、LRZ 等优化顺序。

**通过条件**　记录兼容性矩阵、异常复现与恢复结果，再决定是否扩大默认使用范围。没有数据的项目保持未验证。

## 每次验证的记录格式

| 日期及代码版本 | 环境、插件及产物散列 | 用例与对照 | 预期与实测 | 结论及脱敏证据 | 下一步 |
|---|---|---|---|---|---|
| 2026-12-13 · 9d203a7 | WSL 主机 | 上述六条命令 | 四组测试和语法通过，预检失败 3 项 | 旧 HEAD、树和 ready 断言 | A1 |

只记录可复核摘要，不提交设备私有标识、原始会话、Apple 输入或启动产物。
| 2026-12-13 · A0/A1 | WSL 与 7b4e867 | 新仓库拉取、预检、ABI、选择器、PM4 | 通过；Mac 和设备未测 | 选择器 19 项，PM4 74 项 | A2 和 A3 |
| A2 · 本地 | WSL Ubuntu 临时 Clang 17，ASan/UBSan | test_a830fence、test_poolbypass、test_p1vm 各自带 --route3 | 三项通过，STAT 另重复 10 次通过 | 使用仓库 Runner 的源文件和夹具，替换 xcrun 为 Linux Clang。Fence 用通用配置，另两项用 ADRENO830_MACOS | 待目标构建 |
| A2 · erhaibuild | Ubuntu x86_64，独立目录 Clang 17，ASan/UBSan | 同上三项 --route3 | 2026-12-14 三项通过 | 仅验证主机夹具，未编译 XNU 或运行设备探针 | 待目标构建 |
| A2 · 修复前 | WSL | 完整 test_userclient、test_p1vm、test_a830fence | 分别遇到过期接口编译错误、泄漏报告、watchdogHang 断言 | erhaibuild 上 a4f25fb 和工作树均复现三类失败。两边 VM 各泄漏 93,056 字节、6 个分配，Fence 均在原第 262 行失败 | 见后续复测 |
| A2 · 修复后 | 2026-12-14 erhaibuild，ehai，Clang 17 ASan/UBSan | test_userclient、test_p1vm、test_a830fence 默认完整用例，另跑三项 --route3 | 均通过，Fence 217 项，VM 缩比重放 7627 对象 | 更新过期连接接口、watchdog 计时与跳过 0 的 fence 回绕预期。仅主机夹具回收隔离资源，普通路径逐例核对缓冲区和元数据计数。未运行 VM 全尺寸 --replay 或全部 GPU 测试 | 待 XNU 构建与 B2 |
| A2 · 顺序完成复核 | erhaibuild，ASan/UBSan | 两个在途作业写不同缓存页，只等第二个 Fence | 旧逻辑复现前序作业未退休，复用 retireCompletedLocked 后通过，UserClient 复测通过 | 超时未提前维护，完成后两页各失效一次，重复等待不重复维护 | 待真机 |
| A3.1 · WSL | Linux IOKit 模拟，Cargo | backend-xnu-adreno | direct 27/27，默认 23/23 | 模拟上传、提交、超时、错误、清理；非真机 | 待 B2 |
| A3.2 · 两仓库 | WSL 与 erhaibuild | a830_wire_test.py，test_poolbypass --route3 | Rust 186、C 44 项对照通过；scoped 两态通过 | Rust macOS ARM64 cargo check 通过 | 待完整链接 |
| A3.2 · Rust 静态库 | WSL nightly，MACOSX_DEPLOYMENT_TARGET=27.0 | arm64e-apple-darwin，a830-direct，Release，build-std | 24 个 Mach-O 对象均为 arm64e，包含 _nm_v2_device_create | erhaibuild 的 libnative_metal_v2_ffi.a，SHA256 11903becefa40fea4e78b63cd659597eaec86f10936b534146bd3a2b39e3128d | 未签名、未部署 |
| A3 · 扩展回归修复前 | WSL，7b4e867 独立副本对照 | schema、metal-plan、native-metal-v2-ffi | schema 4/4，计划器 45/46，FFI 37/41 | 同样 5 项在基线失败，涉及 BC 格式、资源与缓存用例 | 下行已复测 |
| A3 · 2026-12-14 修复后 | WSL，用户态 dev 工作树 | cargo test --workspace --offline --locked，另加 --features native-metal-v2-ffi/a830-direct | 默认 125/125，直连 129/129，含原 5 项 | 双向 BC 块校验、压缩纹理分配和视图、堆内 UBWC 正反例、显式维护映射回退。C++ 头文件确认 PM4 配置为 80 字节，更新主机测试断言。跨仓库 ABI 复测通过 | 缓存行为待真机验证 |
| A3 · 修复后静态库 | WSL nightly，arm64e Release | 24 个 Mach-O 对象，设备创建符号存在 | 构建机副本 SHA256 ebdd442c9f84131e7214ad0c6e7529a4f0f0815fa7d4df2fc8f7fbd0264885b9 | libnative_metal_v2_ffi.a | 未部署 |

### 平板变更前的回滚检查

- [ ] 先只读确认当前启动配置、系统版本和实际修改目标。保存对应的已知可启动产物、配置与原文件至构建机，核对摘要和可读取性。
- [ ] 先验证不依赖平板 macOS 或 SSH 的恢复入口可达，确认能选择原启动项或恢复原产物。优先临时启动，保留默认启动路径。任何一项不具备均停在主机验证。
- [ ] 每次只改一个变量，记录回滚步骤。启动失败、显示异常、GPU 超时或失联时停止试验，恢复原配置并核对显示、SSH 和原后端。刷写、重启及启动参数变更另行确认。
