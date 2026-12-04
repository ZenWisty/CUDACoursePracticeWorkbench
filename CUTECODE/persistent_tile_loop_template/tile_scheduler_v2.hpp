/******************************************************************************
 * 使用提示 / Usage notes
 * ----------------------------------------------------------------------------
 * 【这是什么】
 *   从 libflash_attn (Hopper SM90 FA3) 中提取出来的 persistent kernel 调度器
 *   参考架构。分四层：
 *     L0  SemaphorePool        : device 侧全局计数器，per-launch 归零/复位
 *     L1  TileScheduler (4 实现): Single / Static / Dynamic / (StreamK)
 *     L2  PersistentTileLoop   : producer/consumer 驱动层（在 persistent_tile_loop.hpp）
 *     L3  mainloop/epilogue     : 只消费 block_coord，完全不感知 persistent
 *
 * 【不能直接编译】
 *   本文件是"提取版"，依赖以下外部头文件：
 *     - cutlass/fast_math.h            (cutlass::FastDivmod)
 *     - cutlass/arch/barrier.h         (cutlass::arch::NamedBarrier)
 *     - named_barrier.hpp              (本工程 hopper/named_barrier.hpp，
 *                                       定义 FwdNamedBarriers::TileCountSmemEmpty/Full)
 *     - CHECK_CUDA 宏                  (CUTLASS 的 cutlass/util/debug.h)
 *   要编译需把 CUTLASS 3.5.1 的 cutlass/include 与原工程 hopper/ 加进 include path，
 *   并把 named_barrier.hpp 一并复制过来；CHECK_CUDA 若无则自行定义：
 *       #define CHECK_CUDA(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
 *           printf("CUDA error %s @%d\n", cudaGetErrorString(e), __LINE__);} } while(0)
 *
 * 【与原工程代码的关系】
 *   - L1 的 Static / Dynamic 两个实现对应原工程 hopper/tile_scheduler.hpp
 *     中的同名类，修掉了四个缺陷：
 *       D1 全局信号量改为 device 内存（原 src/flash.cu:196 是主机栈变量，
 *          device 端 atomicAdd 会非法访存）
 *       D2 新增 tail()：最后一个完成的 CTA 复位计数器，否则下次 launch
 *          起始 tile 偏移 -> 漏 tile / 重复 tile
 *       D3 退出/发布协议显式化："跳过 tile 也必须发布下一票"
 *       D4 producer 取票后缺少 warp 内广播：atomicAdd 只由 leader 线程执行，
 *          若不把新 tile_idx 广播回整个 producer warp，其余线程的
 *          is_valid() 会一直用陈旧值判断 -> producer 不收敛 / 重复处理 tile。
 *          （原工程把这个广播放在 get_next_work<IsProducer=true> 的
 *            __shfl_sync 里；摘录版改为在 prefetch_next_work 里就地广播。）
 *       D5 补回 init_consumer()：原工程用它给单槽握手"预热"（每个 consumer
 *          线程 arrive 一次 Empty barrier），否则 producer 的第一次
 *          sync(Empty) 永远等不满 -> 静默死锁。
 *   - 本文件为独立副本，未改动原工程任何代码。
 *
 * 【整合到别的工程时的三个必查点】
 *   1) grid 单位：cluster>1 时 grid.x 是 cluster 数而非 CTA 数，
 *      num_sm 必须先除以 cluster_size，且 tile 序要以 cluster 为单位，
 *      否则 tile_idx + gridDim.x 的步长与 tile 序不一致（原工程有此隐患）。
 *   2) 信号量生命周期：每次 launch 前必须清零（R2）、同一 launch 独占（R3）；
 *      若要跨 launch 复用，必须启用 device 侧 persistent_semaphore_reset，
 *      且其中 __threadfence() 不可省。
 *   3) 退出条件唯一：只允许用 is_valid（tile_idx < total_blocks）收敛，
 *      不要写 break / early-return（warp-specialization 下 producer 与
 *      consumer 的循环次数必须匹配）。
 *   4) SMEM 契约：DynamicPersistent 的 tile_count_smem 至少要 2 个 int
 *      （[0] = 发布槽，[1] = producer 内部广播字，仅当 producer 是整个
 *      warpgroup 时才用到）；producer 线程必须是一个 warp 对齐的连续分组
 *      （NumProducerThreads=32 即"一个 producer warp"，FA3 就是这种）。
 *      只有这样 threadIdx.x % NumProducerThreads == 0 才会命中唯一 leader。
 *
 * 【四个实现的适用场景】
 *   SingleTileScheduler   : 非持久，一 CTA 一 tile；varlen（batch/head 不等长）
 *   StaticPersistent...    : 范式 A 静态轮转，无共享队列；tile 代价均匀（非 causal）
 *   DynamicPersistent...   : 范式 B 全局原子计数器（真·任务队列）；tile 代价不均（causal）
 *   StreamKTileScheduler   : 扩展点，K 维切分；票 -> (tile_id, iter_offset)
 *
 * 【核心不变量】
 *   I1 每个 tile 恰好处理一次
 *   I2 producer 领先 consumer 至多一个 tile（SMEM 单槽保证）
 *   I3 producer 与 consumer 必须看到同一个终止票（同一张 SMEM 槽）
 *   I4 信号量 launch 时为 0、结束时归零
 *******************************************************************************/

/******************************************************************************
 * Persistent tile scheduling for Hopper (SM90) — reference architecture.
 *
 * Four layers:
 *   L0  SemaphorePool        : device-side global counters, zero-init per launch
 *   L1  TileScheduler (4 impls): Single / Static / Dynamic / (StreamK stub)
 *   L2  PersistentTileLoop   : producer/consumer driver, owns the exit protocol
 *   L3  mainloop/epilogue     : only consumes block_coord
 *
 * Nothing here is SM100/CLC-specific; that would be a 5th L1 implementation.
 *******************************************************************************/

#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cutlass/fast_math.h"
#include "cutlass/arch/barrier.h"

// cute::tuple (used by WorkTileInfo::get_block_coord).  CUTLASS 3.5 moved it
// to cute/container/tuple.hpp; without this include the qualified name
// `cute::tuple` is unknown and the compiler reports a bogus parse error
// ("qualified name is not allowed" / "a nonstatic data member cannot be
// declared as inline") at every get_block_coord() declaration.
#include "cute/container/tuple.hpp"

#include "named_barrier.hpp"

namespace flash3 {

//==============================================================================
// L0 : SemaphorePool
//==============================================================================
//
// A persistent kernel with a *global* work queue needs one device-visible
// counter that survives across CTAs.  Requirements (all three are mandatory):
//
//   (R1) it lives in DEVICE memory  — a host stack variable would make the
//        device-side atomicAdd() an illegal access;
//   (R2) it is ZERO at launch      — the first CTA must receive tile index 0;
//   (R3) it is EXCLUSIVE to one launch — two concurrent launches sharing a
//        counter would interleave their tile indices.
//
// We additionally offer a device-side reset (see semaphore_reset()) so a
// buffer can be recycled without a host memset between launches.

struct PersistentSemaphore {
    int* claim = nullptr;     // number of tiles handed out so far (monotonic)
    int* finished = nullptr;  // number of CTAs that already finished
    int num_ctas = 0;        // grid size, needed by the reset protocol
};

// Per-stream pool: one counter pair per stream, so concurrent streams never
// share a counter (satisfies R3).
class SemaphorePool {
public:
    static SemaphorePool& instance() {
        static SemaphorePool pool;
        return pool;
    }

    // Returns the counter pair for `stream`, allocating + zeroing on first use.
    PersistentSemaphore acquire(cudaStream_t stream) {
        cudaStream_t key = stream;
        auto it = pool_.find(key);
        if (it == pool_.end()) {
            int* claim = nullptr;
            int* finished = nullptr;
            // One allocation of 2 ints, 256B aligned.
            void* ptr = nullptr;
            CHECK_CUDA(cudaMalloc(&ptr, 256));
            claim = reinterpret_cast<int*>(ptr);
            finished = claim + 1;
            CHECK_CUDA(cudaMemsetAsync(claim, 0, 2 * sizeof(int), stream));
            it = pool_.emplace(key, Buffer{claim, finished}).first;
        }
        return PersistentSemaphore{it->second.claim, it->second.finished, 0};
    }

    // MUST be called on every launch, before the kernel is enqueued (R2).
    void reset(PersistentSemaphore& sem, cudaStream_t stream) {
        if (sem.claim) {
            CHECK_CUDA(cudaMemsetAsync(sem.claim, 0, 2 * sizeof(int), stream));
        }
    }

    ~SemaphorePool() {
        for (auto& kv : pool_) {
            cudaFree(kv.second.claim);
        }
    }

private:
    struct Buffer { int* claim; int* finished; };
    std::unordered_map<cudaStream_t, Buffer> pool_;
};

// Device-side reset protocol.  Every CTA calls this exactly once, at the very
// end of its life.  The last CTA to arrive clears both counters, so the buffer
// is immediately reusable by the next launch on the same stream.
//
// Safety argument:
//   * a CTA increments `finished` only AFTER it has stopped reading `claim`
//     (program order + __threadfence()), so when `finished` reaches grid-1 all
//     other CTAs are provably done reading;
//   * the resetting CTA is itself the last reader.
//
// NOTE: `__threadfence()` is required — without it the counter updates could
// still be in flight in L2 when the next kernel starts.
CUTLASS_DEVICE void
persistent_semaphore_reset(int* claim, int* finished, int grid_size) {
    __threadfence();
    int old = atomicAdd(finished, 1);
    if (old == grid_size - 1) {
        atomicExch(claim, 0);
        atomicExch(finished, 0);
    }
}

//==============================================================================
// L1 : Scheduler interface
//==============================================================================
//
// Every scheduler answers exactly the same question in the same way:
//
//     WorkTileInfo  w = get_initial_work();      // where do I start
//     while (is_valid(w)) { ...; w = acquire(); } // what is my next tile
//     tail();                                    // clean up
//
// `is_valid` is the ONLY exit condition in the whole design.  There is no
// "break", no early return: the kernel's control flow is uniform across the
// CTA and the validity bit is the single source of truth.

template <class Derived>
struct TileSchedulerBase {
    // NOTE: every member below is a member *template* with a deduced return
    // type.  This is not cosmetic:
    //   * a non-template member mentioning `typename Derived::X` would be
    //     instantiated together with the class template, i.e. while Derived is
    //     still incomplete -> "incomplete type is not allowed" (CRTP pitfall);
    //   * a trailing return type that does not depend on the template
    //     parameters is evaluated eagerly for the same reason.
    // With `auto` the bodies are only instantiated on first use, at which
    // point Derived is complete.

    // --- host side -------------------------------------------------------
    template <class Args>
    static dim3 get_grid_dim(Args const& args, int num_sm) {
        return {uint32_t(num_sm)};
    }

    // --- device side -----------------------------------------------------
    // Consumer-side one-shot initialisation.
    //
    // The dynamic scheduler uses it to prime the single-slot handshake: every
    // consumer thread arrives once on the "Empty" barrier, so that the
    // producer's first `sync(Empty)` (which waits for
    // NumMmaThreads + NumProducerThreads arrivals) can complete.  Without it
    // the producer blocks at the very first broadcast -> silent deadlock.
    //
    // Static / Single / StreamK have no handshake, so it is a no-op there.
    template <class Dummy = void>
    CUTLASS_DEVICE void
    init_consumer() const {
        static_cast<const Derived&>(*this).init_consumer_impl();
    }

    template <class Dummy = void>
    CUTLASS_DEVICE auto
    get_initial_work() const {
        return static_cast<const Derived&>(*this).get_initial_work_impl();
    }

    template <class Params, class Work>
    CUTLASS_DEVICE auto
    get_next_work(Params const& params, Work const& current) const {
        return static_cast<const Derived&>(*this).get_next_work_impl(params, current);
    }

    template <class Params, class Work>
    CUTLASS_DEVICE void
    prefetch_next_work(Params const& params, Work& current) const {
        static_cast<const Derived&>(*this).prefetch_next_work_impl(params, current);
    }

    template <class Work>
    CUTLASS_DEVICE void
    broadcast_next_work(Work const& current) const {
        static_cast<const Derived&>(*this).broadcast_next_work_impl(current);
    }

    template <class Params, class Work>
    CUTLASS_DEVICE bool
    is_valid(Params const& params, Work const& w) const {
        return static_cast<const Derived&>(*this).is_valid_impl(params, w);
    }

    // Tail: called once per CTA when the loop terminates.
    template <class Params>
    CUTLASS_DEVICE void
    tail(Params const& params) const {
        static_cast<const Derived&>(*this).tail_impl(params);
    }
};

//----------------------------------------------------------------------------
// 1) SingleTileScheduler : non-persistent, one tile per CTA
//----------------------------------------------------------------------------
struct SingleTileScheduler : TileSchedulerBase<SingleTileScheduler> {
    struct Arguments {
        int const num_blocks_m, num_head, num_batch;
        int* const tile_count_semaphore = nullptr;
    };
    struct Params {};

    static Params to_underlying_arguments(Arguments const&) { return {}; }

    struct WorkTileInfo {
        int M_idx = 0, H_idx = 0, B_idx = 0;
        CUTLASS_DEVICE bool is_valid(Params const&) const { return true; }
        CUTLASS_DEVICE cute::tuple<int32_t, int32_t, int32_t>
        get_block_coord(Params const&) const { return {M_idx, H_idx, B_idx}; }
    };

    CUTLASS_DEVICE explicit SingleTileScheduler(int* tile_count_smem) {}

    CUTLASS_DEVICE WorkTileInfo get_initial_work_impl() const {
        return {int(blockIdx.x), int(blockIdx.y), int(blockIdx.z)};
    }
    CUTLASS_DEVICE WorkTileInfo get_next_work_impl(Params const&, WorkTileInfo const&) const {
        return {-1, -1, -1};                      // invalid -> loop ends
    }
    CUTLASS_DEVICE void init_consumer_impl() const {}   // no handshake
    CUTLASS_DEVICE void prefetch_next_work_impl(Params const&, WorkTileInfo&) const {}
    CUTLASS_DEVICE void broadcast_next_work_impl(WorkTileInfo const&) const {}
    CUTLASS_DEVICE bool is_valid_impl(Params const&, WorkTileInfo const& w) const {
        return w.M_idx >= 0;
    }
    CUTLASS_DEVICE void tail_impl(Params const&) const {}
};

//----------------------------------------------------------------------------
// 2) StaticPersistentTileScheduler : paradigm A (static rotation)
//----------------------------------------------------------------------------
//
// No shared queue.  Each CTA walks the global linear tile order with stride
// == number of resident CTAs.  CTA i handles tiles i, i+G, i+2G, ...
//
// Advantages: zero synchronisation, zero atomic traffic, perfectly balanced
// (every CTA gets exactly ceil(total/G) or floor(total/G) tiles).
// Limitation: no load balancing — a CTA whose tile is fully masked (causal)
// still burns its slot.  Hence: use it only when tile cost is uniform.
struct StaticPersistentTileScheduler : TileSchedulerBase<StaticPersistentTileScheduler> {
    struct Arguments {
        int const num_blocks_m, num_head, num_batch;
        int* const tile_count_semaphore = nullptr;
    };
    struct Params {
        int total_blocks;
        cutlass::FastDivmod m_block_divmod, head_divmod;
    };

    static Params to_underlying_arguments(Arguments const& args) {
        return {args.num_blocks_m * args.num_head * args.num_batch,
                cutlass::FastDivmod(args.num_blocks_m),
                cutlass::FastDivmod(args.num_head)};
    }

    struct WorkTileInfo {
        int tile_idx;
        CUTLASS_DEVICE bool is_valid(Params const& p) const { return tile_idx < p.total_blocks; }
        CUTLASS_DEVICE cute::tuple<int32_t, int32_t, int32_t>
        get_block_coord(Params const& p) const {
            int m_block, bidh, bidb;
            bidb = p.head_divmod.divmod(bidh, p.m_block_divmod.divmod(m_block, tile_idx));
            return {m_block, bidh, bidb};
        }
    };

    CUTLASS_DEVICE explicit StaticPersistentTileScheduler(int* tile_count_smem) {}

    CUTLASS_DEVICE WorkTileInfo get_initial_work_impl() const {
        return {int(blockIdx.x)};
    }
    CUTLASS_DEVICE WorkTileInfo get_next_work_impl(Params const&, WorkTileInfo const& cur) const {
        return {cur.tile_idx + int(gridDim.x)};
    }
    CUTLASS_DEVICE void prefetch_next_work_impl(Params const&, WorkTileInfo&) const {}
    CUTLASS_DEVICE void broadcast_next_work_impl(WorkTileInfo const&) const {}
    CUTLASS_DEVICE bool is_valid_impl(Params const& p, WorkTileInfo const& w) const {
        return w.tile_idx < p.total_blocks;
    }
    CUTLASS_DEVICE void init_consumer_impl() const {}   // no handshake
    CUTLASS_DEVICE void tail_impl(Params const&) const {}   // nothing to release
};

//----------------------------------------------------------------------------
// 3) DynamicPersistentTileScheduler : paradigm B (global atomic queue)
//----------------------------------------------------------------------------
//
// The real task queue.  A device-resident int32 counter in GMEM is the queue
// head; every CTA does one atomicAdd(1) to pop the next ticket.
//
//   ticket = atomicAdd(claim, 1) + gridDim.x
//
// The `+ gridDim.x` term encodes "round 0 is distributed statically
// (CTA i takes tile i), rounds >= 1 are handed out dynamically".  With G
// resident CTAs and total T tiles, the tiles handed out are
// {0..G-1} (static) and then {G, G+1, ...} (dynamic), which is exactly the
// static schedule interleaved with dynamic stealing.
//
// Publication is a single-slot SMEM handshake guarded by two named barriers:
//   consumer: init_consumer() -> arrive(Empty)          <-- primes the barrier
//   producer: sync(Empty) -> write slot -> arrive(Full)
//   consumer: sync(Full)  -> read  slot -> arrive(Empty)
// The single slot gives the crucial invariant "producer leads consumer by at
// most one tile".
//
// Note on the ticket distribution: the atomicAdd is executed by ONE leader
// thread of the producer group and the result is then broadcast to the whole
// group (warp -> __shfl_sync, warpgroup -> SMEM relay).  This is not an
// optimisation but a correctness requirement: the producer loop condition
// `is_valid()` is evaluated per thread, so the non-leader threads must see
// the same tile_idx as the leader, otherwise they never terminate.
struct DynamicPersistentTileScheduler : TileSchedulerBase<DynamicPersistentTileScheduler> {
    // The real implementation lives in the nested Impl class; this outer class
    // only carries the type.  A no-op keeps TileSchedulerBase<Dynamic...>
    // instantiable (the handshake itself is implemented by Impl).
    CUTLASS_DEVICE void init_consumer_impl() const {}

    template <int NumMmaThreads = 2 * cutlass::NumThreadsPerWarpGroup,
              int NumProducerThreads = cutlass::NumThreadsPerWarp>
    class Impl : public TileSchedulerBase<Impl<NumMmaThreads, NumProducerThreads>> {
    public:
        using Derived = Impl<NumMmaThreads, NumProducerThreads>;

        struct Arguments {
            int const num_blocks_m, num_head, num_batch;
            int* const tile_count_semaphore;   // device ptr to {claim, finished}
        };
        struct Params {
            int const total_blocks;
            cutlass::FastDivmod const m_block_divmod, head_divmod;
            int* const tile_count_semaphore;
        };

        static Params to_underlying_arguments(Arguments const& args) {
            return {args.num_blocks_m * args.num_head * args.num_batch,
                    cutlass::FastDivmod(args.num_blocks_m),
                    cutlass::FastDivmod(args.num_head),
                    args.tile_count_semaphore};
        }

        struct WorkTileInfo {
            int tile_idx;
            CUTLASS_DEVICE bool is_valid(Params const& p) const { return tile_idx < p.total_blocks; }
            CUTLASS_DEVICE cute::tuple<int32_t, int32_t, int32_t>
            get_block_coord(Params const& p) const {
                int m_block, bidh, bidb;
                bidb = p.head_divmod.divmod(bidh, p.m_block_divmod.divmod(m_block, tile_idx));
                return {m_block, bidh, bidb};
            }
        };

        // SMEM layout required by this class (see the "必查点 4" note above):
        //   tile_count_smem[0] : publication slot (producer -> consumer)
        //   tile_count_smem[1] : producer-internal broadcast word
        //                         (only used when the producer is a whole
        //                          warpgroup, i.e. NumProducerThreads == 128)
        int* const tile_count_smem;

        // Named barrier used ONLY among the producer threads (warpgroup
        // producer path).  This is a *user* level id: the effective hardware
        // id is id + cutlass::arch::ReservedNamedBarriers::FirstUserBarrier
        // (= 6) -> 15, which is unused by FwdNamedBarriers (0..7) and by
        // BwdNamedBarriers (0..8).
        static constexpr int kProducerOnlyBarrierId = 9;

        CUTLASS_DEVICE explicit Impl(int* tile_count_smem_)
            : tile_count_smem(tile_count_smem_) {}

        CUTLASS_DEVICE WorkTileInfo get_initial_work_impl() const {
            return {int(blockIdx.x)};
        }

        // Consumer side: prime the single-slot handshake.
        //
        // Every consumer thread arrives once on the "Empty" barrier so that
        // the producer's first `sync(Empty)` (which waits for
        // NumMmaThreads + NumProducerThreads = 288 arrivals) can complete.
        // Count check: 256 consumer threads arrive here, and the producer's
        // 32 threads each arrive once inside sync(Empty) -> 288 = 288.
        // Without this arrive the producer blocks forever at the first
        // broadcast (silent deadlock, no CUDA error).
        CUTLASS_DEVICE void init_consumer_impl() const {
            cutlass::arch::NamedBarrier::arrive(NumMmaThreads + NumProducerThreads,
                                                static_cast<int>(FwdNamedBarriers::TileCountSmemEmpty));
        }

        // Producer side: pop one ticket, then broadcast it inside the
        // producer group.
        //
        // (1) Exactly ONE thread of the producer group may perform the
        //     atomicAdd.  Otherwise a warpgroup producer would pop
        //     NumProducerThreads/32 tickets per round and silently drop the
        //     extra ones (the consumer only ever sees the published ticket).
        //     The leader is `threadIdx.x % NumProducerThreads == 0`, which is
        //     unique iff the producer threads form one contiguous, group
        //     aligned block (a warp for NumProducerThreads == 32).
        //
        // (2) The popped ticket MUST be broadcast to every producer thread.
        //     The producer loop condition
        //         while (sched.is_valid(params, work))
        //     is evaluated per thread: if only the leader knew the new
        //     tile_idx, the other threads would keep re-testing the stale
        //     tile_idx (blockIdx.x) forever -> no convergence, duplicated
        //     work, and divergence between the lanes of the producer warp.
        //
        //     * producer == 1 warp (NumProducerThreads == 32, the FA3 default):
        //       plain __shfl_sync from lane 0.
        //     * producer == 1 warpgroup (NumProducerThreads == 128):
        //       __shfl_sync cannot cross warps, so the leader relays the
        //       ticket through the second SMEM word, guarded by a
        //       producer-only named barrier.
        //
        // Preconditions: all producer threads call this function
        // unconditionally (never under a `lane_predicate` guard), otherwise
        // the full-mask __shfl_sync would wait for non-participating lanes.
        CUTLASS_DEVICE void prefetch_next_work_impl(Params const& p, WorkTileInfo& cur) const {
            if constexpr (NumProducerThreads == cutlass::NumThreadsPerWarp) {
                int ticket = 0;
                if (threadIdx.x % NumProducerThreads == 0) {
                    ticket = atomicAdd(p.tile_count_semaphore, 1) + int(gridDim.x);
                }
                // Lane 0 of the producer warp holds the ticket; every lane
                // picks it up.  All 32 producer threads execute this call,
                // so the full mask is safe.
                cur.tile_idx = __shfl_sync(0xffffffff, ticket, 0);
            } else {
                // Warpgroup producer: relay the ticket through SMEM.
                if (threadIdx.x % NumProducerThreads == 0) {
                    *(tile_count_smem + 1) =
                        atomicAdd(p.tile_count_semaphore, 1) + int(gridDim.x);
                }
                cutlass::arch::NamedBarrier::sync(NumProducerThreads,
                                                   kProducerOnlyBarrierId);
                cur.tile_idx = *(tile_count_smem + 1);
            }
        }

        // Producer side: publish the ticket into the SMEM slot.
        //
        // `cur.tile_idx` is uniform across the producer group (it was
        // broadcast in prefetch_next_work_impl), so writing it from the
        // leader thread only is safe.
        CUTLASS_DEVICE void broadcast_next_work_impl(WorkTileInfo const& cur) const {
            cutlass::arch::NamedBarrier::sync(NumMmaThreads + NumProducerThreads,
                                               static_cast<int>(FwdNamedBarriers::TileCountSmemEmpty));
            if (threadIdx.x % NumProducerThreads == 0) {
                *tile_count_smem = cur.tile_idx;
            }
            cutlass::arch::NamedBarrier::arrive(NumMmaThreads + NumProducerThreads,
                                                static_cast<int>(FwdNamedBarriers::TileCountSmemFull));
        }

        // Consumer side: fetch the published ticket.
        CUTLASS_DEVICE WorkTileInfo get_next_work_impl(Params const&, WorkTileInfo const&) const {
            cutlass::arch::NamedBarrier::sync(NumMmaThreads + NumProducerThreads,
                                               static_cast<int>(FwdNamedBarriers::TileCountSmemFull));
            int tile_idx = *tile_count_smem;
            cutlass::arch::NamedBarrier::arrive(NumMmaThreads + NumProducerThreads,
                                                static_cast<int>(FwdNamedBarriers::TileCountSmemEmpty));
            return {tile_idx};
        }

        CUTLASS_DEVICE bool is_valid_impl(Params const& p, WorkTileInfo const& w) const {
            return w.tile_idx < p.total_blocks;
        }

        // Tail: last CTA out resets the counters so the buffer can be reused.
        CUTLASS_DEVICE void tail_impl(Params const& p) const {
            if (p.tile_count_semaphore) {
                persistent_semaphore_reset(p.tile_count_semaphore,
                                           p.tile_count_semaphore + 1,
                                           int(gridDim.x));
            }
        }
    };
};

//----------------------------------------------------------------------------
// 4) StreamKTileScheduler : K-dimension splitting (extension point)
//----------------------------------------------------------------------------
//
// Stream-K decomposes the total FLOPs into equal-size "MAC iterations" and
// hands them out dynamically; partial tiles are combined through a fixup
// (reduction) pass.  The *queue* part is identical to DynamicPersistent; only
// the ticket->work decomposition differs:
//
//     total_iters = sum over all tiles of iters_per_tile
//     ticket -> (tile_id, iter_offset, iter_count)
//
// Left as a stub on purpose: it shows where the seam is.
struct StreamKTileScheduler : TileSchedulerBase<StreamKTileScheduler> {
    struct Arguments {
        int const num_blocks_m, num_head, num_batch;
        int* const tile_count_semaphore = nullptr;
    };
    struct Params {
        int total_blocks;
        cutlass::FastDivmod m_block_divmod, head_divmod;
    };
    static Params to_underlying_arguments(Arguments const& args) {
        return {args.num_blocks_m * args.num_head * args.num_batch,
                cutlass::FastDivmod(args.num_blocks_m),
                cutlass::FastDivmod(args.num_head)};
    }
    struct WorkTileInfo {
        int tile_idx;
        CUTLASS_DEVICE bool is_valid(Params const& p) const { return tile_idx < p.total_blocks; }
        CUTLASS_DEVICE cute::tuple<int32_t, int32_t, int32_t>
        get_block_coord(Params const& p) const {
            int m_block, bidh, bidb;
            bidb = p.head_divmod.divmod(bidh, p.m_block_divmod.divmod(m_block, tile_idx));
            return {m_block, bidh, bidb};
        }
    };
    CUTLASS_DEVICE explicit StreamKTileScheduler(int* tile_count_smem) {}
    CUTLASS_DEVICE void init_consumer_impl() const {}   // no handshake
    CUTLASS_DEVICE WorkTileInfo get_initial_work_impl() const { return {int(blockIdx.x)}; }
    CUTLASS_DEVICE WorkTileInfo get_next_work_impl(Params const&, WorkTileInfo const& c) const {
        return {c.tile_idx + int(gridDim.x)};
    }
    CUTLASS_DEVICE void prefetch_next_work_impl(Params const&, WorkTileInfo&) const {}
    CUTLASS_DEVICE void broadcast_next_work_impl(WorkTileInfo const&) const {}
    CUTLASS_DEVICE bool is_valid_impl(Params const& p, WorkTileInfo const& w) const {
        return w.tile_idx < p.total_blocks;
    }
    CUTLASS_DEVICE void tail_impl(Params const&) const {}
};

} // namespace flash3
