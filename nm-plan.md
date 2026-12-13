<!-- SPDX-License-Identifier: BSD-2-Clause-Patent -->
# Erhai · Adreno 830 原生 Metal 开发计划

更新于 2026-12-13。开发范围为 deanu 的 mine 仓库，分支 `nm-native-a830`。第一目标是让指定进程经 Metal API 在 A830 上完成可验证的离屏绘制。保留 Turnip 作为默认桌面、对照和恢复路径。暂不安排上游合入、远程改写或默认切换。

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
- [ ] A2 对照 main 与旧分支逐项走读启动参数、属性查询、Fence 退休、Submit、Vm、Publish 及状态页。覆盖默认值、未知值、同名前缀、空白名单、长命令行截断、WindowServer 不误选。现有 893/896 字节是合成测试；再验证实际打包参数和内核分流。核实 17 号 DisplayHold 与 SetPriority 输入、输出长度及权限隔离。
- [ ] A3 核对 Rust/C/C++ 的 selector、结构偏移、对齐、状态页读写、资源上限和回退。验证 19 有效及畸形 manifest、scoped 开关两态、资源释放和超时。20 预期 Unsupported，21 缺失时验证客户端回退；确认无调用依赖再延期。抢占模块保持排除，直至有 A830 寄存器依据与单独验证。
- [ ] A4 用兼容 edition 2024 的 Rust 跑相关 crate 测试，在 macOS 运行 drivers/soc/gpu/PianoA830/adreno830/tests/run-host-tests.py，保留 ASan/UBSan，覆盖 fence、vm、submit、userclient、preempt。复查 AIR 与独立 shim 是否都包含 bindless 修复，检查实际 IR3 指令位与描述符，重生成三角形和计算测试输入并解释差异。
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
