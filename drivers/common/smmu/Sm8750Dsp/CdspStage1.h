// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "../SmmuStage1Window.h"
#include "ErhaiCdspBoard.h"

namespace cdsp {
constexpr uint64_t kOutMask = sm8750smmu::stage1::kOutMask;
constexpr uint64_t kDescTable = sm8750smmu::stage1::kDescTable;
constexpr uint32_t kIdr2Ptfs4k = sm8750smmu::stage1::kIdr2Ptfs4k;
constexpr uint64_t kXn = 1ull << 54;
constexpr uint64_t kPxn = 1ull << 53;
constexpr uint64_t kLeafRwCoherent = sm8750smmu::stage1::kDescPageCoherent & ~3ull;
inline unsigned idr2Oas(uint32_t idr2) { return (idr2 >> 4) & 0xfu; }
struct Stream {unsigned context, sid, ambiguous;};
constexpr Stream streams[] = ERHAI_CDSP_STREAMS;
constexpr bool selectable(unsigned context) {
    bool found = false;
    for (auto s : streams) if (s.context == context) {
        if (s.ambiguous) return false;
        found = true;
    }
    return found;
}

// OPD2413 QHEE-trapped Apps SMMU free SMR slots hold illegal S2CR baselines
// (e.g. 0x0300006e: type=0, bank=110 >= banks, or type=3 reserved). Writing
// an unrestorable S2CR back through trapped MMIO triggers an SError.
constexpr bool s2crRestorable(uint32_t s2cr, uint32_t banks) {
    const uint32_t type = (s2cr >> 16) & 3u;
    return type == 1u || type == 2u || (type == 0u && (s2cr & 0xffu) < banks);
}

namespace detail {
template<class...> using VoidT = void;
template<class T> T declval() noexcept;
template<bool Cond, class T = int> struct EnableIf {};
template<class T> struct EnableIf<true, T> { using type = T; };

template<class B, class = void>
struct HasLazyTableOps { static constexpr bool value = false; };

template<class B>
struct HasLazyTableOps<B, VoidT<
    decltype(declval<B &>().allocTablePage(declval<uint64_t *&>(), declval<uint64_t &>())),
    decltype(declval<B &>().freeTablePage(declval<uint64_t *>(), declval<uint64_t>())),
    decltype(declval<B &>().cleanTableRange(declval<const void *>(), declval<size_t>()))
>> { static constexpr bool value = true; };
} // namespace detail

// Software table owner, no MMIO. The caller serializes this object and
// owns the contiguous L1 (or contiguous pool in legacy prepare()) until
// hardware is detached. Supports both:
//   1. Legacy contiguous pool mode: prepare(..., memory, pa, pages)
//   2. On-demand lazy L2/L3 mode:   prepareLazy(..., l1Memory, l1Pa)
//      spanning up to the full 4 GiB 32-bit Stage-1 IOVA space with near-zero
//      resident page-table overhead for small/idle sessions.
// Verify must check the complete SID set and exclusive ownership of tables
// and CB. pin must reject reserved, unowned and table pages.
// sync publishes stores and waits for the actual context's TLB completion.
template<class Backend, unsigned Capacity>
class Stage1 {
    static_assert(Capacity > 0, "need mapping records");
    static constexpr uint64_t page = 4096, limit = 1ull<<32, dramBase = 0x80000000ull;
    static constexpr uint64_t wordMask = cdsp::kOutMask;
    static constexpr unsigned kMaxL1 = 4u;
    static constexpr unsigned kMaxL3 = kMaxL1 * 512u; // 2048 L3 pages = 4 GiB
    struct Region {uint64_t first, end, generation;};
    Region active[Capacity]{};
    Backend &io;
    uint64_t *tables = nullptr; // L1 table VA (pool base in pool mode, single 4 KiB L1 page in lazy mode)
    uint64_t *l2Va[kMaxL1]{};
    uint64_t *l3Va[kMaxL3]{};
    uint16_t l3Ref[kMaxL3]{};
    uint64_t base = 0, end = 0, cursor = 0, pool = 0, poolEnd = 0, serial = 0;
    unsigned context = 0, l2Count = 0;
    unsigned lazyL2Pages = 0, lazyL3Pages = 0;
    bool lazyMode = false, isolated = false, needWrapSync = false;

    static bool alignUp(uint64_t v, uint64_t align, uint64_t &out) {
        const uint64_t mask = align - 1u;
        if (v > UINT64_MAX - mask) return false;
        out = (v + mask) & ~mask;
        return true;
    }
    bool findFreeRange(uint64_t start, uint64_t limitEnd, uint64_t bytes, uint64_t align,
                       uint64_t &outAt) const {
        uint64_t at = 0;
        if (!alignUp(start, align, at)) return false;
        for (;;) {
            if (at < start || at > limitEnd || bytes > limitEnd - at) return false;
            uint64_t next = at;
            for (const auto &r : active) {
                if (r.generation && at < r.end && at + bytes > r.first && r.end > next) next = r.end;
            }
            if (next == at) {
                outAt = at;
                return true;
            }
            if (!alignUp(next, align, at)) return false;
        }
    }
    uint64_t &leaf(uint64_t addr) {
        if (lazyMode) {
            return l3Va[addr >> 21][(addr >> 12) & 511u];
        }
        return tables[(1+l2Count)*512 + (addr>>12) - ((base>>21)<<9)];
    }
    void cleanRange(const void *ptr, size_t bytes) {
        if constexpr (detail::HasLazyTableOps<Backend>::value) {
            if (lazyMode && ptr && bytes) io.cleanTableRange(ptr, bytes);
        } else {
            (void)ptr;
            (void)bytes;
        }
    }
    void cleanLeafRange(uint64_t first, uint64_t lastEnd) {
        if (!lazyMode) return;
        for (uint64_t at = first; at < lastEnd;) {
            const uint64_t l3Idx = at >> 21;
            const uint64_t off = (at >> 12) & 511u;
            const uint64_t nextBoundary = (l3Idx + 1u) << 21;
            const uint64_t segEnd = (lastEnd < nextBoundary) ? lastEnd : nextBoundary;
            const uint64_t n = (segEnd - at) >> 12;
            if (l3Va[l3Idx]) cleanRange(&l3Va[l3Idx][off], size_t(n) * sizeof(uint64_t));
            at = segEnd;
        }
    }
    bool ensureLazyTables(uint64_t first, uint64_t lastEnd) {
        if constexpr (!detail::HasLazyTableOps<Backend>::value) {
            (void)first;
            (void)lastEnd;
            return false;
        } else {

            bool l1Dirty = false;
            const uint64_t firstL3 = first >> 21;
            const uint64_t lastL3 = (lastEnd - 1u) >> 21;
            for (uint64_t l3Idx = firstL3; l3Idx <= lastL3; ++l3Idx) {
                const unsigned l1i = unsigned(l3Idx >> 9);
                const unsigned l2i = unsigned(l3Idx & 511u);
                if (!l2Va[l1i]) {
                    uint64_t *va = nullptr;
                    uint64_t pa = 0;
                    if (!io.allocTablePage(va, pa) || !va || (pa & (page - 1u)) ||
                        pa < dramBase || pa >= (1ull << 36)) {
                        if (va) io.freeTablePage(va, pa);
                        if (l1Dirty) cleanRange(tables, page);
                        return false;
                    }
                    for (unsigned k = 0; k < 512u; ++k) va[k] = 0;
                    cleanRange(va, page);
                    l2Va[l1i] = va;
                    tables[l1i] = (pa & wordMask) | kDescTable;
                    l1Dirty = true;
                    ++lazyL2Pages;
                }
                if (!l3Va[l3Idx]) {
                    uint64_t *va = nullptr;
                    uint64_t pa = 0;
                    if (!io.allocTablePage(va, pa) || !va || (pa & (page - 1u)) ||
                        pa < dramBase || pa >= (1ull << 36)) {
                        if (va) io.freeTablePage(va, pa);
                        if (l1Dirty) cleanRange(tables, page);
                        return false;
                    }
                    for (unsigned k = 0; k < 512u; ++k) va[k] = 0;
                    cleanRange(va, page);
                    l3Va[l3Idx] = va;
                    l2Va[l1i][l2i] = (pa & wordMask) | kDescTable;
                    cleanRange(&l2Va[l1i][l2i], sizeof(uint64_t));
                    ++lazyL3Pages;
                }
            }
            if (l1Dirty) cleanRange(tables, page);
            return true;
        }
    }
    void reclaimEmptyLazyL3(uint64_t first, uint64_t lastEnd, bool syncWalkCache) {
        if constexpr (!detail::HasLazyTableOps<Backend>::value) {
            (void)first;
            (void)lastEnd;
            (void)syncWalkCache;
            return;
        } else {
            if (!lazyMode) return;
            const uint64_t firstL3 = first >> 21;
            const uint64_t lastL3 = (lastEnd - 1u) >> 21;
            bool unlinked = false;
            for (uint64_t l3Idx = firstL3; l3Idx <= lastL3; ++l3Idx) {
                if (l3Ref[l3Idx] != 0u || !l3Va[l3Idx]) continue;
                const unsigned l1i = unsigned(l3Idx >> 9);
                const unsigned l2i = unsigned(l3Idx & 511u);
                const uint64_t pa = l2Va[l1i][l2i] & wordMask;
                // Invalidate descriptor (bits[1:0]=0) while keeping PA for reclaim or detach().
                l2Va[l1i][l2i] = pa;
                cleanRange(&l2Va[l1i][l2i], sizeof(uint64_t));
                unlinked = true;
            }
            if (!unlinked) return;
            if (syncWalkCache && !sync({first, lastEnd, 0})) {
                // Hardware sync failed (session quarantined); keep unlinked L3 pages
                // recorded in l3Va/l2Va (invalid desc) for detach() to free safely.
                return;
            }
            for (uint64_t l3Idx = firstL3; l3Idx <= lastL3; ++l3Idx) {
                if (l3Ref[l3Idx] != 0u || !l3Va[l3Idx]) continue;
                const unsigned l1i = unsigned(l3Idx >> 9);
                const unsigned l2i = unsigned(l3Idx & 511u);
                if ((l2Va[l1i][l2i] & 3u) != 0u) continue;
                const uint64_t pa = l2Va[l1i][l2i] & wordMask;
                uint64_t *va = l3Va[l3Idx];
                l2Va[l1i][l2i] = 0;
                cleanRange(&l2Va[l1i][l2i], sizeof(uint64_t));
                l3Va[l3Idx] = nullptr;
                io.freeTablePage(va, pa);
                if (lazyL3Pages) --lazyL3Pages;
            }
        }
    }
    void release(Region &r) {
        const uint64_t rFirst = r.first, rEnd = r.end;
        for (uint64_t at=rFirst; at<rEnd; at+=page) {
            io.unpin(leaf(at) & wordMask);
            leaf(at) = 0;
            if (lazyMode) {
                const uint64_t l3Idx = at >> 21;
                if (l3Ref[l3Idx]) --l3Ref[l3Idx];
            }
        }
        cleanLeafRange(rFirst, rEnd);
        r = {};
    }
    bool sync(const Region &r) {
        if (io.sync(context, r.first, r.end-r.first)) return true;
        isolated = true;
        return false;
    }
public:
    struct Mapping {const Stage1 *owner; uint32_t iova; uint64_t bytes, generation;};
    explicit Stage1(Backend &backend) : io(backend) {}
    Stage1(const Stage1 &) = delete;
    Stage1 &operator=(const Stage1 &) = delete;

    // Geometry from Apps SMMU IDR2 (OPD2413: 0x5111). Host tests use a
    // synthetic backend. A device adapter must independently verify MAIR,
    // coherency and all register readbacks before exposing this table.
    bool prepare(unsigned cb, uint32_t idr2, uint64_t first, uint64_t bytes,
                 uint64_t *memory, uint64_t pa, unsigned pages) {

        if (tables || !selectable(cb) || !memory || !first || first >= limit || !bytes ||
            bytes > limit-first || ((pa|first|bytes|uintptr_t(memory)) & (page-1)) ||
            !(idr2 & kIdr2Ptfs4k) || idr2Oas(idr2) != 1 || pa < dramBase) return false;
        uint64_t last = first+bytes-1;
        unsigned mids = (last>>30)-(first>>30)+1;
        unsigned needed = 1+mids+((last>>21)-(first>>21)+1);
        if (pages < needed || pa > (1ull<<36)-needed*page ||
            !io.verify(cb, streams, pa, needed)) return false;
        tables = memory;
        base = first;
        end = last+1;
        cursor = base;
        needWrapSync = false;
        lazyMode = false;
        pool = pa;
        poolEnd = pa+needed*page;
        context = cb;
        l2Count = mids;
        for (unsigned i=0; i<needed*512; ++i) tables[i] = 0;
        for (unsigned i=0; i<mids; ++i) tables[(first>>30)+i] = (pa+(1+i)*page) | kDescTable;
        for (unsigned i=0; i<needed-1-mids; ++i)
            tables[512+((first>>21)&511)+i] = (pa+(1+mids+i)*page) | kDescTable;
        return sync({base,end,0});
    }

    // On-demand lazy L2/L3 Stage-1 mode for large (up to 4 GiB) IOVA windows.
    // Only the 4 KiB L1 page is resident at prepare time; L2 and L3 table pages
    // are allocated on demand during map() and reclaimed when unmapped/detached.
    template<class B = Backend, typename detail::EnableIf<detail::HasLazyTableOps<B>::value, int>::type = 0>
    bool prepareLazy(unsigned cb, uint32_t idr2, uint64_t first, uint64_t bytes,
                     uint64_t *l1Memory, uint64_t l1Pa) {

        if (tables || !selectable(cb) || !l1Memory || !first || first >= limit || !bytes ||
            bytes > limit-first || ((l1Pa|first|bytes|uintptr_t(l1Memory)) & (page-1)) ||
            !(idr2 & kIdr2Ptfs4k) || idr2Oas(idr2) != 1 || l1Pa < dramBase ||
            l1Pa > (1ull<<36) - page) return false;
        for (unsigned i = 0; i < 512u; ++i) l1Memory[i] = 0;
        io.cleanTableRange(l1Memory, page);
        if (!io.verify(cb, streams, l1Pa, 1u)) return false;
        tables = l1Memory;
        base = first;
        end = first + bytes;
        cursor = base;
        needWrapSync = false;
        lazyMode = true;
        pool = l1Pa;
        poolEnd = l1Pa + page;
        context = cb;
        l2Count = 0;
        lazyL2Pages = 0;
        lazyL3Pages = 0;
        for (unsigned i = 0; i < kMaxL1; ++i) l2Va[i] = nullptr;
        for (unsigned i = 0; i < kMaxL3; ++i) { l3Va[i] = nullptr; l3Ref[i] = 0; }
        return sync({base, end, 0});
    }

    bool map(const uint64_t *pages, unsigned count, Mapping &out, uint64_t align = page,
             bool executable = false) {

        if (!tables || isolated || !pages || !count || count > (end-base)/page || serial == UINT64_MAX ||
            align < page || (align & (align-1)) != 0 || align > (end-base)) return false;
        unsigned slot = 0;
        while (slot < Capacity && active[slot].generation) ++slot;
        if (slot == Capacity) return false;
        const uint64_t bytes = uint64_t(count)*page;
        uint64_t at = 0;
        bool wrapped = false;
        // Rotating IOVA cursor: prefer advancing past recently freed addresses to avoid
        // Hexagon v79 L2 dirty-line aliasing on identical IOVAs; wrap around only when
        // the tail of the window cannot satisfy the request, forcing a full-window sync.
        if (!findFreeRange(cursor, end, bytes, align, at)) {
            if (cursor <= base || !findFreeRange(base, end, bytes, align, at)) return false;
            wrapped = true;
        }
        for (unsigned i=0; i<count; ++i) {
            uint64_t pa = pages[i];
            if ((pa & (page-1)) || pa < dramBase || pa >= (1ull<<36) ||
                (pa >= pool && pa < poolEnd) || !io.pin(pa)) {
                while (i) io.unpin(pages[--i]);
                return false;
            }
        }
        if (lazyMode && !ensureLazyTables(at, at + bytes)) {
            for (unsigned i = 0; i < count; ++i) io.unpin(pages[i]);
            reclaimEmptyLazyL3(at, at + bytes, /*syncWalkCache=*/true);
            return false;
        }
        Region &r = active[slot];
        r = {at, at+bytes, ++serial};
        const uint64_t leafAttrs = executable ? (kLeafRwCoherent & ~(kXn | kPxn)) : kLeafRwCoherent;
        for (unsigned i=0; i<count; ++i) {
            const uint64_t va = at + uint64_t(i) * page;
            leaf(va) = pages[i] | leafAttrs | 3;
            if (lazyMode) ++l3Ref[va >> 21];
        }
        cleanLeafRange(at, at + bytes);
        const bool fullSync = wrapped || needWrapSync;
        if (!sync(fullSync ? Region{base, end, 0} : r)) return false;
        if (at + bytes < end) {
            cursor = at + bytes;
            needWrapSync = false;
        } else {
            cursor = base;
            needWrapSync = true;
        }
        out = {this, uint32_t(at), bytes, serial};
        return true;
    }
    // Caller has drained every RPC using this mapping. Keep the PA in the
    // invalid descriptor until it is safe to drop the last pin.
    bool unmap(Mapping m) {
        if (isolated || m.owner != this || !m.generation) return false;
        for (auto &r : active) if (r.generation == m.generation && r.first == m.iova && r.end-r.first == m.bytes) {
            const uint64_t rFirst = r.first, rEnd = r.end;
            for (uint64_t at=rFirst; at<rEnd; at+=page) leaf(at) &= wordMask;
            cleanLeafRange(rFirst, rEnd);
            if (!sync(r)) return false;
            release(r);
            if (lazyMode) reclaimEmptyLazyL3(rFirst, rEnd, /*syncWalkCache=*/true);
            return true;
        }
        return false;
    }
    bool quarantined() const {return isolated;}
    unsigned activeL2Pages() const {return lazyMode ? lazyL2Pages : l2Count;}
    unsigned activeL3Pages() const {return lazyL3Pages;}
    bool detach() {
        if (!tables || !io.detached(context)) return false;
        for (auto &r : active) if (r.generation) release(r);
        if constexpr (detail::HasLazyTableOps<Backend>::value) {
            if (lazyMode) {
                for (unsigned l3Idx = 0; l3Idx < kMaxL3; ++l3Idx) {
                    if (!l3Va[l3Idx]) continue;
                    const unsigned l1i = l3Idx >> 9;
                    const unsigned l2i = l3Idx & 511u;
                    const uint64_t pa = l2Va[l1i] ? (l2Va[l1i][l2i] & wordMask) : 0u;
                    if (l2Va[l1i]) l2Va[l1i][l2i] = 0;
                    io.freeTablePage(l3Va[l3Idx], pa);
                    l3Va[l3Idx] = nullptr;
                    l3Ref[l3Idx] = 0;
                    if (lazyL3Pages) --lazyL3Pages;
                }
                for (unsigned l1i = 0; l1i < kMaxL1; ++l1i) {
                    if (!l2Va[l1i]) continue;
                    const uint64_t pa = tables[l1i] & wordMask;
                    tables[l1i] = 0;
                    io.freeTablePage(l2Va[l1i], pa);
                    l2Va[l1i] = nullptr;
                    if (lazyL2Pages) --lazyL2Pages;
                }
            }
        }
        tables = nullptr;
        cursor = 0;
        isolated = false;
        needWrapSync = false;
        lazyMode = false;
        return true;
    }
};
} // namespace cdsp
