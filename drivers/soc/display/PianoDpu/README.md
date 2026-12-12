# PianoDpu

piano's display processor for native macOS 27: the SM8750 MDSS / DPU 12.0 that scans the boot framebuffer out to the NT36532 panel
through two bonded DSI 6G controllers. **Level 1**: a read-only survey of what the boot stages left driving the panel, so that the
zero-copy flips (B1b), refresh switching (B1c) and Night Light (B1d) start from measured facts. **Level 2 (B1b)**: the zero-copy
flips, a ladder of four steps (`piano-dpu-flip=1..4`), the last of which serves NativeGopDisplay (`native-gop-display-flip=1`).

- `piano-dpu=1`: the display clocks first (nothing of MDSS is loaded unless GCC's display AHB, the MDSS GDSC, its AHB and the MDP
  clock are on), then every pipe, CTL, layer mixer, DSPP (PCC/GC), MERGE_3D, DSC encoder, INTF, both DSI controllers and both DSI
  PHYs (a PLL only while the boot left it powered); the panel ID pin; the apps SMMU's entries and bank for the DPU's streams 0x800-0x803; the refresh measured from INTF1/INTF2's frame counters
  read twice; the path and what a zero-copy flip would write. Every MMIO access is a load; no store at all. NativeGopDisplay is not
  touched. `piano-dpu-ahb-vote=1|2` (`DpuAhbVote.h`) adds the one register level 1 may write, GCC_DISP_AHB_CBCR, before the survey,
  under PianoA830's GCC vote lock: 1 its enable if clear and the gate's GCC check by Linux's rule (enabled and hardware-gated counts
  as on, as the tablet reads it), 2 also hardware gating off (forced on, CLK_OFF must clear); undone after the survey unless a later
  stage reads MDSS.
- `piano-dpu=2`: level 1, then B1b on the same thread: the pipes the survey found on the boot framebuffer re-pointed by their
  source address and stride with one CTL flush, latched at the next frame (the vsync interrupt, SPI 83, enabled only around a flush);
  step 1 re-flushes their own addresses, step 2 shifts the boot framebuffer by 64 rows for 2 s, step 3 reprograms the DPU stream's own
  SMMU bank in place (identity blocks for 2-4 GiB plus four 32 MiB windows below 2 GiB, never moving the stream) and shows a test
  pattern through a window, step 4 maps each IOSurface NativeGopDisplay hands over into a window and flips to it. Any missed latch,
  SMMU fault or underrun puts the boot framebuffer back, the bank as found, and turns flips off for the boot (NativeGopDisplay copies).
- Writing slices, each inert without its own argument (and all on top of `piano-dpu` >= 1): `piano-dpu-refresh=plan|60|120|auto`
  (B1c: 120 <-> 60 Hz by the vertical front porch, verified, reverted on an anomaly, an idle policy), `piano-dpu-pcc=1|2` (B1d: Night
  Light in the DSPPs' PCC from macOS's colour matrices), `piano-dpu-panel=1` (B1e: the panel's light sleep with display sleep over the
  DSI command FIFO, the timing engines stopped slave first). One thread, its own page maps and a store guard that cannot reach TLMM.
- `piano-dpu-cold=0|1|2|3` (`DpuCold.h`, default 3): a system sleep with the internal display off powers the display off after the
  timing engines stop, the way Linux does: 1 the panel (display-off, sleep-in, reset, LCD bias, vddio), 2 also both DSI hosts' link
  clocks, the DSI PLL and both PHYs, 3 also MDSS (VBIF halted, its clocks, the GDSC, the DISPCC PLLs) with MMCX's sleep vote at 0. At
  wake MMCX is voted back and confirmed, then the display is rebuilt from the words read at sleep entry (the boot's link, PHY, PLL
  and clock words, the DPU's configuration) and the panel re-initialised with the board's on-commands. A power-off step that fails
  puts back what it took down (the panel keeps its power); a failed rebuild leaves the display dark without touching unpowered
  blocks; either turns the cold path off for the boot. 0 keeps the panel powered through the sleep (only the timing engines stop).
  `sysctl machdep.piano_dpu_cold=N` sets the depth of the next sleeps, from 0 up to the boot's value, so one boot can compare
  depths. Lines: `cold #N: off to depth ...`, `cold #N: on from depth ...`.

## Experimental issue #181 depth-2 test

This fork experiment restores the saved MDSS clocks, VBIF and DPU configuration on every depth-2 wake, even when the GDSC
already reports powered up. It tests whether CX collapse lost configuration before power returned.

Contributor validation of f63408b on OPD2413 / CSOT XN242: three consecutive system-state-3, display-depth-2 sleeps woke with
normal physical panel output. The first two sleeps lasted 105.610 and 106.456 seconds; the third lasted 722.682 seconds with
712.148 seconds of additional CX collapse. Both display interfaces resumed at about 120 Hz with `MDSS rebuilt=1`. After the long
sleep, physical touch produced 618 additional reports and 54 down/up pairs, with no checksum, dispatch or dropped-report errors.
There was one failed touch firmware reload during a brief wake followed immediately by sleep before the long suspend; the final
wake reloaded successfully. These results validate this device's depth-2 configuration, not depth 3 or all devices.

1. Build from this branch, recompiling PianoDpu and relinking the kernel collection before repacking the development boot image.
   Use the existing build/install workflow with `piano-sleep-state=3`. Record `git rev-parse HEAD` and the image hash.
2. After boot, run `sudo sysctl -w machdep.piano_dpu_cold=2`, then save
   `sysctl machdep.piano_sleep machdep.piano_dpu_cold machdep.erhai_touch_native` before sleeping.
   Confirm system `state 3` and display cold depth `2`.
3. Sleep for about one minute and wake with the power key. Record the physical panel result separately from any screenshot.
4. Save the same sysctl output and `log show --last 5m | grep -E 'PianoDpu|ErhaiTouch'` after waking.
   The new image must log `on from depth 2` with `MDSS rebuilt=1`; CX sleep counters must increase to exercise the target case.
   Check whether both display-scan frame deltas advance and whether flip-latch or vsync failures remain.
5. If the panel works, repeat twice without rebooting. If it fails, preserve the first failure's logs before rebooting.
   Runtime cold depth resets after reboot; set it to 2 again before another test.

## Issue #181 slave PLL PERF_OPTIMIZE restoration test

The current candidate restores the bonded slave PHY's PERF_OPTIMIZE register (+0x260) from the sleep snapshot, after both PHY
biases are enabled and before starting the master PLL. The previous code restored this word only on the master. Linux's
`dsi_pll_config_hzindep_reg` writes it on both PHYs, and `dsi_pll_v7_2_program_slave` programs it before the master PLL starts:
linux-sm8750 erhai-v1.0.2, drivers/gpu/drm/msm/dsi/phy/dsi_phy_7nm.c:320-323,520-542,569-576. The register is configuration, not
lock status (registers/display/dsi_phy_7nm.xml:258). The driver uses the captured value, not an unconditional 0x22.

The same-build e8045dc test had a normal cold-2 wake and failed cold-3 wake with real CX collapse in both. The only compared-word
difference on the failed wake was slave PERF_OPTIMIZE at 0xae97760: saved 0x22, read 0x23. This is a concrete restore omission;
whether fixing it recovers the physical panel remains to be tested. GDSC and PLL software shutdown both remain enabled.

The validated depth-2 checkpoint is commit b343e6a (driver code f63408b). The preceding PLL-isolation experiment, 8e4dcb2, still
produced a brief corrupt image followed by a black panel: 82.274 seconds asleep, 81.177 seconds of CX collapse, rebuilt MDSS and
both interfaces scanning at about 120 Hz. Skipping explicit DISPCC PLL shutdown alone was insufficient.

Commit 5f69f27 additionally skipped mdssOff's explicit GDSC software collapse and woke with normal physical panel output twice:
82.502 and 102.368 seconds asleep, with 81.391 and 101.016 seconds of additional CX collapse. Both interfaces scanned at about
120 Hz. A subsequent read-only SSH check showed 175 touch reports, 26 down/up pairs and no checksum, dispatch or dropped reports.
The result implicates the explicit GDSC cycle but does not identify which lost state or sequencing detail causes the failure.

The PLL control, 6a300a8, also succeeded twice with PLL software shutdown restored and only explicit GDSC software collapse skipped:
117.138 and 218.840 seconds asleep, with 115.452 and 215.690 seconds of additional CX collapse. Both interfaces resumed at about
120 Hz. This is the latest successful diagnostic checkpoint; it still bypasses full software GDSC power-off.

The DSC experiment 51b4f98 restored the original explicit GDSC shutdown as well as PLL shutdown, and added DSC_DATA_IN_SWAP (+0x08)
and DSC_CLK_CTRL (+0x0c) to each DSC encoder control block's saved/restored words. These configuration offsets are defined in
linux-sm8750 erhai-v1.0.2, drivers/gpu/drm/msm/disp/dpu1/dpu_hw_dsc_1_2.c:60-61. They were absent from the snapshot despite its
restoring the adjacent DSC_CTL, DSC_CFG and merge controls. Whether they are nonzero or explain the physical-panel failure is
unproven. The contributor test failed: physical panel black, clean flip-source lock-screen capture, 73.021 seconds of CX collapse,
about 120 Hz scanout. All four cores reported swap=0x0002c688 and clock=0 in both saved and readback values, with zero differences.
Restoring these two words was insufficient. The local build also corrected cold::kDscCount to kDscCount; that correction is now in
the branch. The host header tests do not compile the kernel-only DpuSlices.cpp translation unit.

The e8045dc diagnostic retained the DSC experiment's power/restore sequence and added readback of the already captured DPU,
PHY common, PHY lane and DSI PLL words after restoration, before engines start. Each `context` group logs counts and its first two
differences as physical address, saved value and readback. Status and intentionally changed PHY/PLL words may differ normally;
compare the good and failed runs rather than treating every difference as an error. No additional recovery writes or retries.

That comparison reported 913 DPU, 98 PHY-common and 70 PHY-lane words identical in both cases; cold 2 had all 68 DSI-PLL words
matching, while cold 3 had only the slave PERF_OPTIMIZE difference above. The regression now models its observed reset value
0x23, independently seeds both boot values as 0x22, and verifies the captured slave value is restored before the master starts.
A separate fixture captures 0x24 to reject a hardcoded-0x22 implementation. Before the fix: 615 checks, 15 failures; after: 0 failures.

For the device test, rebuild PianoDpu, relink the collection and repack/install the development image. Keep `piano-sleep-state=3`, then set
`sudo sysctl -w machdep.piano_dpu_cold=3` and save the pre-sleep state. Sleep about one minute, wake and capture the same state,
logs and physical screen observation as above. Require `off to depth 3`, `on from depth 3`, `MDSS rebuilt=1` and
`depth-3 experiment: GDSC software collapse restored; slave PERF_OPTIMIZE restored`. Report the increment in `cxsd`, both interface frame
deltas, and touch reports after physical input. Preserve the first failure before rebooting; if successful, repeat once.
Preserve `slave PERF_OPTIMIZE: saved=... read=...` and all `context` lines. On this device the saved/read pair should now be
0x22/0x22 instead of 0x22/0x23. Preserve the DSC extra lines as well. Require sleep-entry GDSC off
as well as increasing CX counters before treating a normal panel as a successful full-shutdown test. If it fails, capture
`sudo gop-shot /tmp/depth3-dsc-wake.png` and its terminal output while the physical panel is still faulty, before rebooting.
If the saved extra words are all zero and match readback but the panel fails, this specific missing-word hypothesis is not supported.

The display host suite covers a collapse followed by GDSC power-up with configuration still lost. This does not
validate panel output or replace a device test. This experiment is intended for this fork, not an upstream pull request.

Design, hardware facts, the staged plan, the boot arguments and the test plan with the expected lines: `docs/drivers/dpu.md` in
UniXNU-xiaomipad8pro, where this driver comes from (revision 2438556, see `NOTICE`):
<https://github.com/lenzhang/UniXNU-xiaomipad8pro/blob/2438556c77c90c22c7b76e57eb8b40c44b35f1af/docs/drivers/dpu.md>. It was
written for the Xiaomi Pad 8 Pro; the comments that cite `docs/drivers/dpu.md` mean that document. The cold path (`piano-dpu-cold`)
is described above and in `DpuCold.h`.

| File | What |
|---|---|
| `PianoDpu.cpp` | the IOService on IOPlatformExpertDevice; the survey thread, its log lines and the `piano-dpu-survey` property; level 2 hands over to `DpuFlip.cpp` and forwards `callPlatformFunction` |
| `DpuSurvey.h` | portable: what level 1 reads (no store in the file), the clock gate, the decoders, the path and route verdicts, the walk |
| `DpuAhbVote.h` | portable: `piano-dpu-ahb-vote`, the GCC display AHB branch's enable / hardware gating under the GCC vote lock, and its undo |
| `DpuHw.h` | the facts, each with its source, including the blocks level 1 does not read |
| `DpuSmmu.h` | portable (B1b): the DPU's SMMU bank in place: geometry and plan (stage 1 or 2 from the bank), the table and windows, the enable and its exact undo, the TLB sync, the window slots |
| `DpuFlip.h` | portable (B1b): the flip path from the survey, program and latch, the ladder steps, the `PianoDpuFlip` service, the reverts, the rate-limited log |
| `DpuFlip.cpp`, `DpuFlipKernel.h` | B1b's kernel side: MMIO and SMMU pages, SPI 83, table and surface memory, cache cleans, the test pattern, the watch, the boot arguments |
| `PianoDpuFlipClient.h` | the `PianoDpuFlip` request NativeGopDisplay sends (header only, no link dependency) |
| `tests/dpu_host.cpp` | host tests of level 1 against register models (the gate, what is and is never loaded, decoders, verdicts, SMMU, walk) |
| `tests/dpu_flip_host.cpp` | host tests of B1b against DPU/MDSS/SMMU/RAM models (`dpu_flip_host N` prints step N's lines) |
| `DpuSlices.h` | portable: what B1c/B1d/B1e share: the Io, the store guard, the live path, frame edges, line windows, latches, the rate |
| `DpuRefresh.h`, `DpuPcc.h`, `DpuPanel.h` | portable: B1c's switch and policy, B1d's conversion and stores, B1e's DCS FIFO packets and sleep/wake |
| `DpuSlices.cpp` | the slices in the kernel: arguments, the worker thread, page maps, the platform functions NativeGopDisplay calls; the sleep actions and the cold path's maps, RPMh votes and log lines |
| `DpuCold.h` | portable: the cold path's capture, power-off and rebuild by depth, its store list (host tests: `../tests/cold-path.cpp`) |
| `tests/dpu_model.h`, `tests/dpu_{refresh,pcc,panel}_host.cpp` | a timed register model and the slices' host tests |

Build: `tooling/k27/build-native-piano-dpu.sh` (all host tests, the objects, the import check). PianoDpu is in
`configs/k27-native-kexts.txt` and inert without `piano-dpu`. Sources and licences: `UPSTREAM`, `LICENSE` (BSD-2-Clause-Patent).
