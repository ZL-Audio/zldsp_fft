#if defined(ZLDSP_FFT_COMMON_HYBRID_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_HYBRID_HPP_
#undef ZLDSP_FFT_COMMON_HYBRID_HPP_
#else
#define ZLDSP_FFT_COMMON_HYBRID_HPP_
#endif

#include <algorithm>
#include <cstddef>

#include <hwy/highway.h>

#include "zldsp_fft_common_init.hpp"
#include "zldsp_fft_common_macro_dif.hpp"
#include "zldsp_fft_common_stockham.hpp"
#include "zldsp_fft_common_transpose.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * execute micro CFFTs and tiled terminal transpose for the hybrid CFFT;
     * macro input and final transpose handle direction, so every leaf uses a forward micro FFT
     * @tparam micro_order compile-time leaf order, or 0 for runtime dispatch
     * @tparam is_forward
     * @tparam F
     * @tparam OutPtr
     * @param state
     * @param out
     * @param scratch [macro leaves] [tile real] [tile imag] [micro workspace shared by successive rows]
     */
    template <size_t micro_order, bool is_forward, typename F, typename OutPtr>
    HWY_NOINLINE void execute_hybrid_tail(const CFFTState<F>& state, OutPtr out, F* HWY_RESTRICT scratch) noexcept {
        static_assert(micro_order == 0 || (micro_order >= 8 && micro_order <= 11));
        const size_t micro_fft_size = [&]() {
            if constexpr (micro_order == 0) {
                return static_cast<size_t>(1) << state.micro_order;
            } else {
                return static_cast<size_t>(1) << micro_order;
            }
        }();
        const size_t micro_fft_size_padded = micro_fft_size + get_transpose_padding<F>();

        static constexpr size_t kTransposeTileRows = kHybridTransposeTileRows;
        F* HWY_RESTRICT transpose_tile_r = scratch + 2 * state.macro_stride;
        F* HWY_RESTRICT transpose_tile_i = transpose_tile_r + state.transpose_tile_stride;
        F* HWY_RESTRICT micro_workspace = transpose_tile_i + state.transpose_tile_stride;

        // process micro CFFTs one reusable transpose tile at a time
        for (size_t tile_row_begin = 0; tile_row_begin < state.num_micro_ffts; tile_row_begin += kTransposeTileRows) {
            const size_t tile_row_end = std::min<size_t>(tile_row_begin + kTransposeTileRows, state.num_micro_ffts);
            const size_t num_tile_rows = tile_row_end - tile_row_begin;

            // execute micro CFFTs in natural output-row order
            for (size_t tile_row = 0; tile_row < num_tile_rows; ++tile_row) {
                const size_t output_row = tile_row_begin + tile_row;
                const size_t macro_leaf_index = state.radix4_digit_reversal[output_row];

                F* HWY_RESTRICT macro_leaf = scratch + 2 * macro_leaf_index * micro_fft_size;
                SoAPtr<F> tile_row_output = make_soa<F>({
                    transpose_tile_r + tile_row * micro_fft_size_padded,
                    transpose_tile_i + tile_row * micro_fft_size_padded,
                });
                if constexpr (micro_order == 0) {
                    execute_stockham_micro_generic(state, macro_leaf, tile_row_output, micro_workspace);
                } else {
                    execute_stockham_micro_fixed<micro_order>(state, macro_leaf, tile_row_output, micro_workspace);
                }
            }

            transpose_hybrid_tile<is_forward>(state, transpose_tile_r, transpose_tile_i, out,
                                              micro_fft_size, micro_fft_size_padded,
                                              tile_row_begin, num_tile_rows);
        }
    }

    /**
     * execute macro Cooley-Tukey DIF CFFT into the scratch workspace
     * @tparam is_forward
     * @tparam F
     * @tparam InPtr
     * @param state CFFT state with at least one macro stage
     * @param in
     * @param scratch aligned scratch of at least state.scratch_size elements
     */
    template <bool is_forward, typename F, typename InPtr>
    HWY_INLINE void execute_hybrid_macro(const CFFTState<F>& state, InPtr in, F* HWY_RESTRICT scratch) noexcept {
        static constexpr size_t vector_bytes = hn::ScalableTag<F>{}.MaxBytes();
        F* HWY_RESTRICT macro_workspace = scratch;
        const F* HWY_RESTRICT w = state.macro_w.get();
        if constexpr (vector_bytes == 32) {
            common::radix4_first_pass_dif_compact_aosoa<is_forward>(
                in, macro_workspace, state.cfft_size, w, state.macro_stages[0].tile_width);
        } else {
            common::radix4_first_pass_dif_fused_aosoa<is_forward>(in, macro_workspace, state.cfft_size, w);
        }
        w += state.macro_stages[0].w_stride;

        const size_t remaining_stages = state.num_macro_stages - 1;
        if (remaining_stages != 0) {
            const size_t width = state.cfft_size >> 4;
            if constexpr (vector_bytes == 32) {
                common::radix4_dif_compact_aosoa_depth_first(macro_workspace,
                                                             state.cfft_size, width, remaining_stages,
                                                             w, state.macro_stages.data() + 1);
            } else {
                common::radix4_dif_aosoa_depth_first(macro_workspace,
                                                     state.cfft_size, width, remaining_stages,
                                                     w, state.macro_stages.data() + 1);
            }
        }
    }

    /**
     * dispatch the hybrid CFFT tail after the macro pass has consumed the input
     * @tparam is_forward
     * @tparam F
     * @tparam OutPtr
     * @param state
     * @param out
     * @param scratch aligned scratch of at least state.scratch_size elements
     */
    template <bool is_forward, typename F, typename OutPtr>
    HWY_INLINE void dispatch_hybrid_tail(const CFFTState<F>& state, OutPtr out, F* HWY_RESTRICT scratch) noexcept {
        switch (state.micro_order) {
        case 8:
            execute_hybrid_tail<8, is_forward>(state, out, scratch);
            return;
        case 9:
            execute_hybrid_tail<9, is_forward>(state, out, scratch);
            return;
        case 10:
            execute_hybrid_tail<10, is_forward>(state, out, scratch);
            return;
        case 11:
            execute_hybrid_tail<11, is_forward>(state, out, scratch);
            return;
        default:
            execute_hybrid_tail<0, is_forward>(state, out, scratch);
            return;
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
