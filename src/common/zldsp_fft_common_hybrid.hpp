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
#include "zldsp_fft_common_rfft.hpp"
#include "zldsp_fft_common_stockham.hpp"
#include "zldsp_fft_common_transpose.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * find the first output row with a carry after signed radix-4 digit reversal
     * @param rows number of macro leaves P
     * @return first of the (P - 1) / 3 rows that wrap from negative indices
     */
    [[nodiscard]] inline constexpr size_t first_shifted_hybrid_row(const size_t rows) noexcept {
        // choosing digit -1 at every stage gives the smallest index -(1 + 4 + ... + P/4)
        return rows - (rows - 1) / 3;
    }

    /**
     * execute one micro CFFT and place its bins in a padded transpose row
     * @tparam micro_order compile-time leaf order, or 0 for runtime dispatch
     * @tparam F
     * @param state
     * @param scratch macro leaves in physical DIF order
     * @param micro_workspace scratch shared by successive micro CFFTs
     * @param columns number of complex bins per leaf
     * @param output_row global row in natural output order
     * @param first_shifted_row first row that needs a one-bin rotation
     * @param dest start of the row after its leading padding
     */
    template <size_t micro_order, typename F>
    HWY_INLINE void execute_hybrid_leaf(const CFFTState<F>& state, F* HWY_RESTRICT scratch,
                                       F* HWY_RESTRICT micro_workspace, const size_t columns,
                                       const size_t output_row, const size_t first_shifted_row,
                                       SoAPtr<F> dest) noexcept {
        const size_t macro_leaf_index = state.radix4_digit_reversal[output_row];
        F* HWY_RESTRICT macro_leaf = scratch + 2 * macro_leaf_index * columns;

        // start wrapped rows one element early in the padding so column k receives leaf bin k + 1
        const bool shift = output_row >= first_shifted_row;
        dest.real -= shift;
        dest.imag -= shift;
        if constexpr (micro_order == 0) {
            execute_stockham_micro_generic(state, macro_leaf, dest, micro_workspace);
        } else {
            execute_stockham_micro_fixed<micro_order>(state, macro_leaf, dest, micro_workspace);
        }
        if (shift) {
            // wrap bin zero to the last column
            dest.real[columns] = dest.real[0];
            dest.imag[columns] = dest.imag[0];
        }
    }

    /**
     * execute forward micro CFFTs in tiles, with direction handled by the macro input and terminal transpose
     * @tparam micro_order compile-time leaf order, or 0 for runtime dispatch
     * @tparam is_forward
     * @tparam F
     * @tparam OutPtr
     * @param state
     * @param out
     * @param scratch [macro leaves] [tile real] [tile imag] [micro workspace shared by successive rows]
     * @param rfft_w forward post-processing weights when all rows fit in a single tile
     */
    template <size_t micro_order, bool is_forward, typename F, typename OutPtr>
    HWY_NOINLINE void execute_hybrid_tail(const CFFTState<F>& state, OutPtr out, F* HWY_RESTRICT scratch,
                                         const F* rfft_w) noexcept {
        static_assert(micro_order == 0 || (micro_order >= 8 && micro_order <= 11));
        const size_t micro_fft_size = [&]() {
            if constexpr (micro_order == 0) {
                return static_cast<size_t>(1) << state.micro_order;
            } else {
                return static_cast<size_t>(1) << micro_order;
            }
        }();
        static constexpr size_t padding = get_transpose_padding<F>();
        static_assert(padding > 0 && padding % hn::MaxLanes(hn::ScalableTag<F>()) == 0);
        const size_t micro_fft_size_padded = micro_fft_size + padding;
        const size_t first_shifted_row = first_shifted_hybrid_row(state.num_micro_ffts);

        static constexpr size_t kTransposeTileRows = kHybridTransposeTileRows;
        F* HWY_RESTRICT transpose_tile_r = scratch + 2 * state.macro_stride;
        F* HWY_RESTRICT transpose_tile_i = transpose_tile_r + state.transpose_tile_stride;
        F* HWY_RESTRICT micro_workspace = transpose_tile_i + state.transpose_tile_stride;
        const SoAPtr<F> tile{transpose_tile_r + padding, transpose_tile_i + padding};

        // process micro CFFTs one reusable transpose tile at a time
        for (size_t tile_row_begin = 0; tile_row_begin < state.num_micro_ffts; tile_row_begin += kTransposeTileRows) {
            const size_t tile_row_end = std::min<size_t>(tile_row_begin + kTransposeTileRows, state.num_micro_ffts);
            const size_t num_tile_rows = tile_row_end - tile_row_begin;

            // execute micro CFFTs in natural output-row order
            for (size_t tile_row = 0; tile_row < num_tile_rows; ++tile_row) {
                const size_t output_row = tile_row_begin + tile_row;
                execute_hybrid_leaf<micro_order>(state, scratch, micro_workspace, micro_fft_size, output_row,
                                                 first_shifted_row, tile.shift(tile_row * micro_fft_size_padded));
            }

            if constexpr (is_forward) {
                if (rfft_w != nullptr) {
                    HWY_DASSERT(num_tile_rows == state.num_micro_ffts);
                    transpose_rfft_single_tile<micro_order>(tile.real, tile.imag, out, micro_fft_size,
                                                            num_tile_rows, rfft_w);
                    return;
                }
            }
            transpose_hybrid_tile<is_forward>(state, tile.real, tile.imag, out, micro_fft_size,
                                              micro_fft_size_padded, tile_row_begin, num_tile_rows);
        }
    }

    // use paired bands only for the first hybrid size beyond a single transpose tile
    inline constexpr size_t kRFFTPairedRows = 256;

    /**
     * fuse the forward RFFT transpose and post-processing across two mirrored bands
     * retain one boundary row per band so each leaf runs only once
     * @tparam micro_order compile-time leaf order, or 0 for runtime dispatch
     * @tparam F
     * @tparam OutPtr
     * @param state CFFT state with P = kRFFTPairedRows leaves
     * @param out
     * @param scratch CFFT scratch containing the macro leaves and micro workspace
     * @param workspace split CFFT output buffer reused for two bands of kRFFTBandRows + 1 padded rows
     * @param w forward RFFT weights
     */
    template <size_t micro_order, typename F, typename OutPtr>
    HWY_NOINLINE void execute_rfft_paired_tail(const CFFTState<F>& state, OutPtr out, F* HWY_RESTRICT scratch,
                                              SoAPtr<F> workspace, const F* HWY_RESTRICT w) noexcept {
        constexpr size_t rows = kRFFTPairedRows;
        constexpr size_t height = kRFFTBandRows;
        constexpr size_t first_shifted_row = first_shifted_hybrid_row(rows);
        constexpr size_t padding = get_transpose_padding<F>();
        static_assert(rows % (2 * height) == 0);
        const size_t columns = size_t{1} << (micro_order == 0 ? state.micro_order : micro_order);
        const size_t stride = columns + padding;
        HWY_DASSERT(state.num_micro_ffts == rows && 2 * (height + 1) * stride <= state.cfft_size);
        const auto a = workspace.shift(padding);
        const auto b = a.shift((height + 1) * stride);
        F* HWY_RESTRICT micro_workspace = scratch + 2 * state.macro_stride + 2 * state.transpose_tile_stride;
        const auto leaf = [&](const size_t row, SoAPtr<F> dest) HWY_ATTR {
            execute_hybrid_leaf<micro_order>(state, scratch, micro_workspace, columns, row,
                                             first_shifted_row, dest);
        };
        const auto copy_half = [&](SoAPtr<F> dest, SoAPtr<F> src) HWY_ATTR {
            std::copy_n(src.real, columns / 2, dest.real);
            std::copy_n(src.imag, columns / 2, dest.imag);
        };

        leaf(0, a);
        common::store_scalar<true>(out, a.real[0] + a.imag[0], F{0});
        common::store_scalar<true>(out.advance_complex(state.cfft_size), a.real[0] - a.imag[0], F{0});
        // logical row P in b[height] takes bins 1 through columns / 2 of row 0, including the center bin
        copy_half(b.shift(height * stride), a.shift(1));

        for (size_t t = 0; t < rows / 2; t += height) {
            const size_t u = rows - t - height;
            // a[j] and b[j] hold global rows t + j and u + j
            // carry the high columns of a[height] and the low columns of b[0] into the next pair
            if (t != 0) {
                copy_half(a.shift(columns / 2), a.shift(height * stride + columns / 2));
                copy_half(b.shift(height * stride), b);
            }
            HWY_UNROLL(1)
            for (size_t j = 1; j <= height; ++j) {
                leaf(t + j, a.shift(j * stride));
            }
            const bool last = u == t + height;
            if (last) {
                // a[height] and b[0] share row P/2, so only the high columns need copying
                copy_half(b.shift(columns / 2), a.shift(height * stride + columns / 2));
            }
            HWY_UNROLL(1)
            for (size_t j = last ? 1 : 0; j < height; ++j) {
                leaf(u + j, b.shift(j * stride));
            }
            // each band supplies the low columns once and the mirrored high columns once
            transpose_rfft_band<micro_order>(a, b, t, out, columns, rows, w);
            transpose_rfft_band<micro_order>(b, a, u, out, columns, rows, w);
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
     * dispatch the hybrid tail by micro CFFT order
     * @tparam Func
     * @param micro_order
     * @param func callable specialized on the leaf order, or 0 for runtime dispatch
     */
    template <typename Func>
    HWY_INLINE void dispatch_hybrid_order(const size_t micro_order, Func&& func) noexcept {
        switch (micro_order) {
        case 8:
            return func.template operator()<8>();
        case 9:
            return func.template operator()<9>();
        case 10:
            return func.template operator()<10>();
        case 11:
            return func.template operator()<11>();
        default:
            return func.template operator()<0>();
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
     * @param rfft_w optional forward RFFT weights for the single-tile transpose
     */
    template <bool is_forward, typename F, typename OutPtr>
    HWY_INLINE void dispatch_hybrid_tail(const CFFTState<F>& state, OutPtr out, F* HWY_RESTRICT scratch,
                                        const F* rfft_w = nullptr) noexcept {
        dispatch_hybrid_order(state.micro_order, [&]<size_t micro_order>() HWY_ATTR {
            execute_hybrid_tail<micro_order, is_forward>(state, out, scratch, rfft_w);
        });
    }

    /**
     * select the forward RFFT transpose and post-processing after the hybrid macro pass
     * @tparam F
     * @tparam OutPtr
     * @param state
     * @param out spectrum buffer available for output reuse
     * @param scratch CFFT scratch containing the macro leaves
     * @param workspace split CFFT output buffer available for paired bands
     * @param rfft_w forward RFFT weights
     */
    template <typename F, typename OutPtr>
    HWY_INLINE void dispatch_hybrid_rfft_forward_tail(const CFFTState<F>& state, OutPtr out, F* scratch,
                                                     SoAPtr<F> workspace, const F* rfft_w) noexcept {
        if (state.num_micro_ffts <= kHybridTransposeTileRows) {
            dispatch_hybrid_tail<true>(state, out, scratch, rfft_w);
            return;
        }
        if (state.num_micro_ffts == kRFFTPairedRows) {
            // the fused transpose writes directly to out, leaving the split CFFT buffer free for both bands
            dispatch_hybrid_order(state.micro_order, [&]<size_t micro_order>() HWY_ATTR {
                execute_rfft_paired_tail<micro_order>(state, out, scratch, workspace, rfft_w);
            });
            return;
        }
        dispatch_hybrid_tail<true>(state, out, scratch);
        execute_rfft_forward_post_inplace(out, state.cfft_order, rfft_w);
    }
}

HWY_AFTER_NAMESPACE();

#endif
