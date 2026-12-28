// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
// Intentionally included twice, once per read transport. The generated prefix
// opens the original function with its complete local DG state and closures.
#include <deep_gemm/dg_comm_steps.inc>
    static_assert(path == CommPath::DispatchOnly && width == 1 && !kProfile && !AFD_DG_DISPATCH_DEDUP);
    comm::wait_until([&]() __aicore__ {
        const auto pending = [&]() __aicore__ {
            return pull.pool_block_idx < num_routed_m_blocks
#if AFD_DG_URMA_DISPATCH
                || reads->completed != reads->completions
#endif
                ;
        };
        if (pending())
            advance_dispatch_pull();
#if AFD_DG_URMA_COMBINE
        // Output and return addresses are populated before launch. Progress
        // writes even while the read CQ is empty, and vice versa.
        if (push.retired_blocks < num_routed_m_blocks)
            advance_combine_push();
        if (push.retired_blocks != num_routed_m_blocks)
            return false;
#endif
        return !pending();
    }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
    asc_sync_pipe(PIPE_MTE3);
    asc_sync_data_barrier(DSB_DDR);
}
