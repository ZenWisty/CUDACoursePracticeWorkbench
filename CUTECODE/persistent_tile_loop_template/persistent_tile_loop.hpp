/******************************************************************************
 * 使用提示 / Usage notes
 * ----------------------------------------------------------------------------
 * 【这是什么】
 *   L2 驱动层：从 libflash_attn (Hopper SM90 FA3) 提取的 persistent kernel
 *   producer/consumer 骨架。负责"谁去领任务、谁去算、什么时候收尾"，
 *   让 L3（mainloop/epilogue）完全不感知 persistent 的存在。
 *
 * 【不能直接编译】
 *   依赖 tile_scheduler_v2.hpp（同一目录）以及 CUTLASS 3.5.1 的
 *   cutlass/include 与原工程 hopper/ 目录（named_barrier.hpp）。
 *   本文件中的 persistent_producer_body 是"伪代码骨架"，函数体用 break 占位，
 *   真正可跑的循环在原工程 hopper/flash_fwd_kernel.h:112-135（producer）与
 *   :142-186（consumer），以及 hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:324-331
 *   （prefetch / broadcast 的实际插入点）。
 *
 * 【最容易踩的坑：跳过 tile 也必须发布下一票】
 *   causal 下某个 (m_block, h, b) 可能完全没有 n_block，必须跳过。但跳过时
 *   仍然要先 prefetch（领票）+ broadcast（发布），否则 consumer 会永远等在
 *   NamedBarrier::TileCountSmemFull 上 -> 死锁（不是报错）。
 *   原工程把这条规则藏在 mainloop.load() 里，重写 kernel 时极易漏掉，
 *   所以本驱动层把它显式化到循环骨架里。
 *
 * 【退出协议】
 *   - 循环条件只用 is_valid（tile_idx < total_blocks），不写 break/early-return
 *   - producer 与 consumer 必须读到同一个终止票 -> 二者共用同一张 SMEM 槽
 *   - 两个角色在循环结束后都要调用 tail()（persistent_tail）：
 *       静态调度器无资源可释放；动态调度器由最后一个完成的 CTA 复位计数器
 *
 * 【单槽握手（范式 B）】
 *   producer: sync(Empty) -> 写 SMEM 槽 -> arrive(Full)
 *   consumer: sync(Full)  -> 读 SMEM 槽 -> arrive(Empty)
 *   单槽天然给出"producer 领先 consumer 至多一个 tile"，无需环形缓冲。
 *
 * 【整合到新 kernel 的顺序】
 *   1. 定义 tile 语义（WorkTileInfo + get_block_coord 解码）
 *   2. 选调度器（代价均匀 -> Static；不均 -> Dynamic；varlen -> Single）
 *   3. 申请 device 计数器 + launch 前清零
 *   4. 套用本文件的 producer / consumer 循环骨架
 *   5. 两个角色都加 tail()
 *   6. 核对 grid = min(#SM/cluster_size, total_blocks) 与 I1-I4 不变量
 *******************************************************************************/

/******************************************************************************
 * L2 : PersistentTileLoop — the producer/consumer driver.
 *
 * The kernel body (mainloop / epilogue) only ever sees a `block_coord`.
 * All the persistent-protocol logic lives here:
 *
 *   - producer: pop a ticket, publish it, prefetch the tile's data
 *   - consumer: take the ticket, run mainloop + epilogue
 *   - both    : stop exactly when the ticket index runs past the total
 *   - both    : call tail() at the end (releases / resets shared resources)
 *
 * The rule that is easy to get wrong and that lives here on purpose:
 *   "if you skip a tile, you MUST still publish the next ticket".
 *******************************************************************************/

#pragma once

#include "tile_scheduler_v2.hpp"

namespace flash3 {

//----------------------------------------------------------------------------
// Producer side (one warpgroup in a warp-specialised kernel)
//
//   producer_body:
//     w = sched.get_initial_work()
//     while (sched.is_valid(params, w)) {
//         coord = w.get_block_coord(params)
//         if (tile_has_no_work(coord)) {
//             sched.prefetch_next_work(params, w);   // pop next ticket
//             sched.broadcast_next_work(w);         // publish it  <-- required
//             continue;                              // skip, but keep the pipe alive
//         }
//         issue_tma_loads(coord);                   // Q/K/V -> SMEM
//         sched.prefetch_next_work(params, w);      // pop next ticket (overlaps TMA)
//         issue_last_tma_load();
//         sched.broadcast_next_work(w);             // publish it
//     }
//
// Consumer side (the other warpgroups)
//
//   consumer_body:
//     sched.init_consumer()
//     w = sched.get_initial_work()
//     while (sched.is_valid(params, w)) {
//         coord = w.get_block_coord(params)
//         if (tile_has_no_work(coord)) { w = sched.get_next_work(params, w); continue; }
//         run_mainloop(coord)
//         run_epilogue(coord)
//         w = sched.get_next_work(params, w)
//     }
//
// IMPORTANT: producer and consumer must agree on the terminal ticket, otherwise
// one of them waits forever on the SMEM-slot barrier.  In this design both
// read the SAME tile_idx from the same slot, so they always see the same
// value — that is the reason the slot (and not two independent counters) is
// used.
//----------------------------------------------------------------------------

template <class Scheduler, class Params>
CUTLASS_DEVICE void
persistent_producer_body(Scheduler const& sched,
                          Params const& params,
                          typename Scheduler::WorkTileInfo& work) {
    work = sched.get_initial_work();
    while (sched.is_valid(params, work)) {
        auto block_coord = work.get_block_coord(params);
        // ... mainloop::load() issues the TMA loads and calls
        //     sched.prefetch_next_work(params, work);
        //     sched.broadcast_next_work(work);
        // inside, at the right point (see mainloop_fwd_sm90_tma_gmma_ws.hpp).
        (void)block_coord;
        break;   // placeholder — see the real kernel for the full body
    }
}

//----------------------------------------------------------------------------
// Driver that owns the shared-resource lifetime.
//
// Called once per CTA, after the main loop terminates:
//   - releases anything the scheduler allocated
//   - resets the global counters (dynamic scheduler)
//   - MUST be called even if the loop body never executed (e.g. grid larger
//     than the number of tiles: some CTAs exit immediately).
//----------------------------------------------------------------------------
template <class Scheduler, class Params>
CUTLASS_DEVICE void
persistent_tail(Scheduler const& sched, Params const& params) {
    sched.tail(params);
}

} // namespace flash3
