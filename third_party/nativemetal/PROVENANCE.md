# NativeMetal — vendored snapshot (Route 3 userland)

This directory is a **read-only vendored snapshot** of `NativeMetal-a8xx`, the
Route 3 (AIR → NIR → IR3 + direct PM4) userland stack used by the A830 bring-up
on branch `nm-native-a830`. Nothing here is edited in place: updates come from a
new snapshot with a new provenance record.

## Exact source

| Field | Value |
|---|---|
| Local source tree | `/home/ehai/Desktop/erhai-handover/native-metal-port/NativeMetal-a8xx` |
| Source HEAD | `3a575da53b288105b7d0a343c5b1cd00a9d8b354` |
| Source tree id | `c86cd27e365e9ff095fad232933653829ac55c07` |
| Upstream base | `UniXNU/NativeMetal` `e6fc48081f8ccf01c17d11fe4aabb98128549158` (public `origin/main`) |
| Commits ahead of upstream | 55 (A830/A840 gen8 delta + iceland patch series + this project's PM4 fixes) |
| Export method | `git archive HEAD \| tar -x` (no `.git`, no build artifacts) |
| File count | 227 |
| `SHA256SUMS` digest | `3b863250edbf37786b10280e30761b631517be6715362cb4a7fc921c02284713` |

Why a snapshot and not a git submodule: the A830 support lives in 55 **local**
commits that are not on any public remote (`UniXNU/NativeMetal` main has no
`cpp/pm4-a830` at all). A submodule pointing at the public repo would silently
lose exactly the code we need. The snapshot pins both the upstream base and
the tree id so a future refresh can be diffed precisely.

## Licence

NativeMetal and the NativeMetal-derived material in this snapshot are **MIT**.
The SPDX header is preserved in each source file; representative examples:

- `cpp/pm4-a830/src/pm4_a830.cpp` — `SPDX-License-Identifier: MIT`
- `objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm` — `SPDX-License-Identifier: MIT`
- `rust/backend-xnu-adreno/src/chip.rs` — MIT

The A830 delta itself came from Elden (`Thxsry/unixnu-elden`, MIT) via iceland's
patch 0001; see `mzakamin-hub/iceland-gpu-userland@nm-a840-up12`
`LICENSE-BASIS.md` / `NOTICE` for the attribution chain. Mesa-generated register
headers under `cpp/pm4-a740/third_party/mesa-registers/generated/` carry their
own upstream notices as shipped by NativeMetal.

## What is here

The components needed to build a native A830 Metal stack:

| Path | Role |
|---|---|
| `cpp/pm4-a830/` | A830 PM4 emitter (`A830IbBuilder`), gen8 descriptors, host tests |
| `cpp/pm4-a740/` | A7XX/A8XX shared emitter, Mesa register headers |
| `cpp/air-to-nir/` | AIR → NIR → IR3 compiler (29 files) |
| `cpp/compiler-shim/` | C ABI compiler shim |
| `rust/metal-plan/` | render-pass / GMEM / UBWC / hazard planner |
| `rust/backend-xnu-adreno/` | XNU `NativeAdrenoABI` v2 backend; A830 profile |
| `rust/native-metal-v2-ffi/` | checked C ABI bridge |
| `objc/NativeAdrenoMetalV2/` | `NMAdrenoMetalDevice` Metal plugin frontend |
| `schema/`, `Cargo.toml`, `Cargo.lock` | ABI schema and Rust workspace |

## Known state of the snapshot

- `ADRENO830_PROFILE` has the correct gen1 parameters (GMEM 12 MiB,
  `gen8.sub_gen=1`, `qctdd10982019_double_pvtmem_size=true`, etc.) and, as of
  source commit `3a575da53b288105b7d0a343c5b1cd00a9d8b354`, **`pm4_backend_ready` is `true`** (stage 2). The A830
  emitter itself is unchanged from the earlier snapshot; only the gate and the
  route assertions moved, so the device smoke results from the earlier commit
  still apply. Setting the bit back to `false` restores the old refusal.
- `rust/backend-xnu-adreno/src/abi.rs` already has the method 17–21 structs
  needed by the kernel ABI backport (stage 1).

## Verifying

```sh
cd third_party/nativemetal
sha256sum -c SHA256SUMS
```

All 227 entries must report `OK`. A failing entry means the snapshot was
modified in place and must be re-exported from the recorded source commit.

## Refreshing

1. In the source tree, check out the new commit and record its HEAD and tree id.
2. Re-export with `git archive <commit> | tar -x -C <this directory>`
   after clearing stale files.
3. Regenerate `SHA256SUMS`, update the table above, and commit as a new
   provenance record. Do not hand-edit files here.
