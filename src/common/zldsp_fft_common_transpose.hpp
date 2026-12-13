#if defined(ZLDSP_FFT_COMMON_TRANSPOSE_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_TRANSPOSE_HPP_
#undef ZLDSP_FFT_COMMON_TRANSPOSE_HPP_
#else
#define ZLDSP_FFT_COMMON_TRANSPOSE_HPP_
#endif

#include <array>
#include <cstddef>
#include <type_traits>

#include <hwy/highway.h>

#include "zldsp_fft_common_init.hpp"
#include "zldsp_fft_common_structure.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * transpose one SIMD-lane-square tile and store it in column-major order
     * @tparam D
     * @tparam F
     * @param d
     * @param in
     * @param out
     * @param in_stride
     * @param out_stride
     */
    template <typename D, typename F>
    HWY_INLINE void transpose_square_component_to_soa(D d, const F* HWY_RESTRICT in, F* HWY_RESTRICT out,
                                                      const size_t in_stride, const size_t out_stride) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);
        static_assert(lanes == 2 || lanes == 4);

        if constexpr (lanes == 2) {
            const auto v0 = hn::Load(d, in);
            const auto v1 = hn::Load(d, in + in_stride);
            hn::StoreU(hn::InterleaveLower(d, v0, v1), d, out);
            hn::StoreU(hn::InterleaveUpper(d, v0, v1), d, out + out_stride);
        } else {
            const auto v0 = hn::Load(d, in);
            const auto v1 = hn::Load(d, in + in_stride);
            const auto v2 = hn::Load(d, in + 2 * in_stride);
            const auto v3 = hn::Load(d, in + 3 * in_stride);

            hn::Vec<decltype(d)> o0, o1, o2, o3;
            transpose_4x4(d, v0, v1, v2, v3, o0, o1, o2, o3);
            hn::StoreU(o0, d, out);
            hn::StoreU(o1, d, out + out_stride);
            hn::StoreU(o2, d, out + 2 * out_stride);
            hn::StoreU(o3, d, out + 3 * out_stride);
        }
    }

    /**
     * transpose 4x8 blocks and write output columns; each transposed vector holds
     * cols[c] = [row0..3 at c | row0..3 at c+4] and splits the halves only at the stores
     * @tparam is_forward
     * @tparam D
     * @tparam F
     * @tparam OutPtr
     * @param d
     * @param in_r
     * @param in_i
     * @param out
     * @param in_stride
     * @param out_stride
     * @param rows
     */
    template <bool is_forward, typename D, typename F, typename OutPtr>
    HWY_INLINE void transpose_store_4x8(D d, const F* HWY_RESTRICT in_r, const F* HWY_RESTRICT in_i, OutPtr out,
                                        const size_t in_stride, const size_t out_stride, const size_t rows) noexcept {
        static_assert(hn::MaxLanes(d) == 8);
        const F* const real = is_forward ? in_r : in_i;
        const F* const imag = is_forward ? in_i : in_r;

        const auto transpose_component = [&](const F* in) HWY_ATTR {
            std::array<hn::Vec<D>, 4> cols;
            transpose_4x4<true>(d, hn::Load(d, in), hn::Load(d, in + in_stride),
                                hn::Load(d, in + 2 * in_stride), hn::Load(d, in + 3 * in_stride),
                                cols[0], cols[1], cols[2], cols[3]);
            return cols;
        };

        if constexpr (std::is_same_v<OutPtr, SoAPtr<F>>) {
            const hn::Half<D> dh;
            const auto store_plane = [&](const F* in, F* dest) HWY_ATTR {
                for (size_t row = 0; row < rows; row += 4) {
                    const auto cols = transpose_component(in + row * in_stride);
                    HWY_UNROLL(4)
                    for (size_t col = 0; col < 4; ++col) {
                        F* const ptr = dest + row + col * out_stride;
                        hn::StoreU(hn::LowerHalf(dh, cols[col]), dh, ptr);
                        hn::StoreU(hn::UpperHalf(dh, cols[col]), dh, ptr + 4 * out_stride);
                    }
                }
            };
            store_plane(real, out.real);
            store_plane(imag, out.imag);
        } else {
            for (size_t row = 0; row < rows; row += 4) {
                const auto r = transpose_component(real + row * in_stride);
                const auto i = transpose_component(imag + row * in_stride);
                HWY_UNROLL(4)
                for (size_t col = 0; col < 4; ++col) {
                    const auto lo = hn::InterleaveLower(d, r[col], i[col]);
                    const auto hi = hn::InterleaveUpper(d, r[col], i[col]);
                    F* const ptr = out.interleaved + OutPtr::get_complex_offset(row + col * out_stride);
                    hn::StoreU(hn::ConcatLowerLower(d, hi, lo), d, ptr);
                    hn::StoreU(hn::ConcatUpperUpper(d, hi, lo), d, ptr + OutPtr::get_complex_offset(4 * out_stride));
                }
            }
        }
    }

    /**
     * transpose a 4x4 real/imaginary tile and immediately write AoS columns
     * @tparam is_forward
     * @tparam D
     * @tparam F
     * @tparam OutPtr
     * @param d
     * @param in_r
     * @param in_i
     * @param out
     * @param in_stride
     * @param out_stride
     */
    template <bool is_forward, typename D, typename F, typename OutPtr>
    HWY_INLINE void transpose_store_4x4_aos(D d, const F* HWY_RESTRICT in_r, const F* HWY_RESTRICT in_i, OutPtr out,
                                            const size_t in_stride, const size_t out_stride) noexcept {
        if constexpr (HWY_TARGET == HWY_AVX2 && std::is_same_v<F, double>) {
            static_assert(hn::MaxLanes(d) == 4);
            const F* const real = is_forward ? in_r : in_i;
            const F* const imag = is_forward ? in_i : in_r;
            const size_t column_stride = OutPtr::get_complex_offset(out_stride);

            const auto store_row_pair = [&](const size_t row) HWY_ATTR {
                const auto r0 = hn::Load(d, real + row * in_stride);
                const auto i0 = hn::Load(d, imag + row * in_stride);
                const auto r1 = hn::Load(d, real + (row + 1) * in_stride);
                const auto i1 = hn::Load(d, imag + (row + 1) * in_stride);

                const auto even0 = hn::InterleaveLower(d, r0, i0);
                const auto odd0 = hn::InterleaveUpper(d, r0, i0);
                const auto even1 = hn::InterleaveLower(d, r1, i1);
                const auto odd1 = hn::InterleaveUpper(d, r1, i1);

                F* const dest = out.interleaved + OutPtr::get_complex_offset(row);
                hn::StoreU(hn::ConcatLowerLower(d, even1, even0), d, dest);
                hn::StoreU(hn::ConcatLowerLower(d, odd1, odd0), d, dest + column_stride);
                hn::StoreU(hn::ConcatUpperUpper(d, even1, even0), d, dest + 2 * column_stride);
                hn::StoreU(hn::ConcatUpperUpper(d, odd1, odd0), d, dest + 3 * column_stride);
            };
            store_row_pair(0);
            store_row_pair(2);
            return;
        }

        const auto rr0 = hn::Load(d, in_r);
        const auto rr1 = hn::Load(d, in_r + in_stride);
        const auto rr2 = hn::Load(d, in_r + 2 * in_stride);
        const auto rr3 = hn::Load(d, in_r + 3 * in_stride);
        hn::Vec<D> r0, r1, r2, r3;
        transpose_4x4(d, rr0, rr1, rr2, rr3, r0, r1, r2, r3);

        const auto ii0 = hn::Load(d, in_i);
        const auto ii1 = hn::Load(d, in_i + in_stride);
        const auto ii2 = hn::Load(d, in_i + 2 * in_stride);
        const auto ii3 = hn::Load(d, in_i + 3 * in_stride);
        hn::Vec<D> i0, i1, i2, i3;
        transpose_4x4(d, ii0, ii1, ii2, ii3, i0, i1, i2, i3);

        common::store_complex<is_forward>(d, out, r0, i0);
        common::store_complex<is_forward>(d, out.advance_complex(out_stride), r1, i1);
        common::store_complex<is_forward>(d, out.advance_complex(2 * out_stride), r2, i2);
        common::store_complex<is_forward>(d, out.advance_complex(3 * out_stride), r3, i3);
    }

    /**
     * transpose a 2x2 real/imaginary tile and immediately write AoS columns
     * @tparam is_forward
     * @tparam D
     * @tparam F
     * @tparam OutPtr
     * @param d
     * @param in_r
     * @param in_i
     * @param out
     * @param in_stride
     * @param out_stride
     */
    template <bool is_forward, typename D, typename F, typename OutPtr>
    HWY_INLINE void transpose_store_2x2_aos(D d, const F* HWY_RESTRICT in_r, const F* HWY_RESTRICT in_i, OutPtr out,
                                            const size_t in_stride, const size_t out_stride) noexcept {
        const auto rr0 = hn::Load(d, in_r);
        const auto rr1 = hn::Load(d, in_r + in_stride);
        const auto r0 = hn::InterleaveLower(d, rr0, rr1);
        const auto r1 = hn::InterleaveUpper(d, rr0, rr1);

        const auto ii0 = hn::Load(d, in_i);
        const auto ii1 = hn::Load(d, in_i + in_stride);
        const auto i0 = hn::InterleaveLower(d, ii0, ii1);
        const auto i1 = hn::InterleaveUpper(d, ii0, ii1);

        common::store_complex<is_forward>(d, out, r0, i0);
        common::store_complex<is_forward>(d, out.advance_complex(out_stride), r1, i1);
    }

    /**
     * transpose one hybrid micro-FFT tile into the output buffer; tile [row, col] maps to
     * output bin col * num_micro_ffts + tile_row_begin + row
     * @tparam is_forward
     * @tparam F
     * @tparam OutPtr
     * @param state
     * @param transpose_tile_r
     * @param transpose_tile_i
     * @param out
     * @param micro_fft_size
     * @param micro_fft_size_padded
     * @param tile_row_begin
     * @param num_tile_rows
     */
    template <bool is_forward, typename F, typename OutPtr>
    HWY_NOINLINE void transpose_hybrid_tile(const CFFTState<F>& state,
                                            const F* HWY_RESTRICT transpose_tile_r,
                                            const F* HWY_RESTRICT transpose_tile_i, OutPtr out,
                                            const size_t micro_fft_size, const size_t micro_fft_size_padded,
                                            const size_t tile_row_begin, const size_t num_tile_rows) noexcept {
        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr bool is_soa = std::is_same_v<OutPtr, SoAPtr<F>>;
        static constexpr size_t block_rows = lanes == 8 ? 4 : lanes;

        HWY_ASSUME(num_tile_rows >= block_rows);
        HWY_ASSUME((num_tile_rows % block_rows) == 0);
        HWY_ASSUME(micro_fft_size >= lanes);
        HWY_ASSUME((micro_fft_size % lanes) == 0);

        const size_t out_stride = state.num_micro_ffts;
        if constexpr (lanes == 8) {
            for (size_t col = 0; col < micro_fft_size; col += lanes) {
                const auto dest = out.advance_complex(col * out_stride + tile_row_begin);
                common::transpose_store_4x8<is_forward>(d, transpose_tile_r + col, transpose_tile_i + col,
                                                        dest, micro_fft_size_padded, out_stride, num_tile_rows);
            }
        } else {
            static_assert(lanes == 2 || lanes == 4);
            for (size_t col = 0; col < micro_fft_size; col += lanes) {
                for (size_t row = 0; row < num_tile_rows; row += lanes) {
                    const size_t offset = row * micro_fft_size_padded + col;
                    const auto dest = out.advance_complex(col * out_stride + tile_row_begin + row);

                    if constexpr (is_soa) {
                        F* HWY_RESTRICT output_r = is_forward ? dest.real : dest.imag;
                        F* HWY_RESTRICT output_i = is_forward ? dest.imag : dest.real;
                        common::transpose_square_component_to_soa(d, transpose_tile_r + offset, output_r,
                                                                  micro_fft_size_padded, out_stride);
                        common::transpose_square_component_to_soa(d, transpose_tile_i + offset, output_i,
                                                                  micro_fft_size_padded, out_stride);
                    } else if constexpr (lanes == 4) {
                        common::transpose_store_4x4_aos<is_forward>(d, transpose_tile_r + offset,
                                                                    transpose_tile_i + offset, dest,
                                                                    micro_fft_size_padded, out_stride);
                    } else {
                        common::transpose_store_2x2_aos<is_forward>(d, transpose_tile_r + offset,
                                                                    transpose_tile_i + offset, dest,
                                                                    micro_fft_size_padded, out_stride);
                    }
                }
            }
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
