#if defined(ZLDSP_FFT_COMMON_STOCKHAM_RADIX8_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_STOCKHAM_RADIX8_HPP_
#undef ZLDSP_FFT_COMMON_STOCKHAM_RADIX8_HPP_
#else
#define ZLDSP_FFT_COMMON_STOCKHAM_RADIX8_HPP_
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "zldsp_fft_common_structure.hpp"
#include "zldsp_fft_common_twiddle_constants.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * finish one of the streamed 256-bit radix-8 transposes
     * @tparam D
     * @tparam F
     * @param d
     * @param out_shift
     * @param t0
     * @param t1
     * @param t2
     * @param t3
     * @param out_offset0
     * @param out_offset1
     * @param out_offset2
     * @param out_offset3
     */
    template <typename D, typename F>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_radix8_transpose(D d, F* HWY_RESTRICT out_shift,
                                                                hn::Vec<D> t0, hn::Vec<D> t1,
                                                                hn::Vec<D> t2, hn::Vec<D> t3,
                                                                const size_t out_offset0,
                                                                const size_t out_offset1,
                                                                const size_t out_offset2,
                                                                const size_t out_offset3) noexcept {
        static constexpr size_t vector_bytes = D{}.MaxBytes();
        static_assert(vector_bytes == 32, "radix-8 streamed transpose requires 256-bit vectors");
        if constexpr (sizeof(F) == 8) {
            hn::Store(hn::ConcatLowerLower(d, t1, t0), d, out_shift + out_offset0);
            hn::Store(hn::ConcatUpperUpper(d, t1, t0), d, out_shift + out_offset2);
            hn::Store(hn::ConcatLowerLower(d, t3, t2), d, out_shift + out_offset1);
            hn::Store(hn::ConcatUpperUpper(d, t3, t2), d, out_shift + out_offset3);
        } else {
            static_assert(sizeof(F) == 4);
            const hn::Repartition<uint64_t, D> d64;
            const auto sum01 = hn::BitCast(d64, t0);
            const auto sum23 = hn::BitCast(d64, t1);
            const auto diff01 = hn::BitCast(d64, t2);
            const auto diff23 = hn::BitCast(d64, t3);

            const auto sums0 = hn::BitCast(d, hn::InterleaveLower(d64, sum01, sum23));
            const auto diffs0 = hn::BitCast(d, hn::InterleaveLower(d64, diff01, diff23));
            hn::Store(hn::ConcatLowerLower(d, diffs0, sums0), d, out_shift + out_offset0);
            hn::Store(hn::ConcatUpperUpper(d, diffs0, sums0), d, out_shift + out_offset2);

            const auto sums1 = hn::BitCast(d, hn::InterleaveUpper(d64, sum01, sum23));
            const auto diffs1 = hn::BitCast(d, hn::InterleaveUpper(d64, diff01, diff23));
            hn::Store(hn::ConcatLowerLower(d, diffs1, sums1), d, out_shift + out_offset1);
            hn::Store(hn::ConcatUpperUpper(d, diffs1, sums1), d, out_shift + out_offset3);
        }
    }

    /**
     * combine one radix-8 component and transpose it a frequency pair at a time
     * @tparam local_aos exchange the middle two blocks to undo the lane-local input unpack
     * @tparam D
     * @tparam F
     * @param d
     * @param out_shift
     * @param y00
     * @param y01
     * @param y02
     * @param y03
     * @param y10
     * @param y11
     * @param y12
     * @param y13
     * @param component_offset
     */
    template <bool local_aos, typename D, typename F>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_radix8_first_pass_component(D d, F* HWY_RESTRICT out_shift,
                                                                           hn::Vec<D> y00, hn::Vec<D> y01,
                                                                           hn::Vec<D> y02, hn::Vec<D> y03,
                                                                           hn::Vec<D> y10, hn::Vec<D> y11,
                                                                           hn::Vec<D> y12, hn::Vec<D> y13,
                                                                           const size_t component_offset) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);

        using V = hn::Vec<D>;
        const auto interleave_pair = [&](V even0, V even1, V odd0, V odd1,
                                         V& sum_lo, V& sum_hi, V& diff_lo, V& diff_hi) HWY_ATTR {
            if constexpr (lanes == 8) {
                // start separate 4x4 transposes for the sums and differences in each 128-bit half
                const auto sum0 = hn::Add(even0, odd0);
                const auto sum1 = hn::Add(even1, odd1);
                sum_lo = hn::InterleaveLower(d, sum0, sum1);
                sum_hi = hn::InterleaveUpper(d, sum0, sum1);

                const auto diff0 = hn::Sub(even0, odd0);
                const auto diff1 = hn::Sub(even1, odd1);
                diff_lo = hn::InterleaveLower(d, diff0, diff1);
                diff_hi = hn::InterleaveUpper(d, diff0, diff1);
            } else {
                const auto sum0 = hn::Add(even0, odd0);
                const auto diff0 = hn::Sub(even0, odd0);
                const auto lower0 = hn::InterleaveLower(d, sum0, diff0);
                const auto upper0 = hn::InterleaveUpper(d, sum0, diff0);

                const auto sum1 = hn::Add(even1, odd1);
                const auto diff1 = hn::Sub(even1, odd1);
                const auto lower1 = hn::InterleaveLower(d, sum1, diff1);
                const auto upper1 = hn::InterleaveUpper(d, sum1, diff1);

                sum_lo = hn::InterleaveLower(d, lower0, lower1);
                diff_lo = hn::InterleaveUpper(d, lower0, lower1);
                sum_hi = hn::InterleaveLower(d, upper0, upper1);
                diff_hi = hn::InterleaveUpper(d, upper0, upper1);
            }
        };

        V sum01_lo, sum01_hi, diff01_lo, diff01_hi;
        interleave_pair(y00, y01, y10, y11, sum01_lo, sum01_hi, diff01_lo, diff01_hi);
        V sum23_lo, sum23_hi, diff23_lo, diff23_hi;
        interleave_pair(y02, y03, y12, y13, sum23_lo, sum23_hi, diff23_lo, diff23_hi);

        static constexpr size_t upper_half = (local_aos ? 4 : 8) * lanes;
        static constexpr size_t second_pair = (local_aos ? 8 : 4) * lanes;
        store_radix8_transpose(d, out_shift,
                               sum01_lo, sum23_lo, diff01_lo, diff23_lo,
                               component_offset, component_offset + 2 * lanes,
                               component_offset + upper_half, component_offset + upper_half + 2 * lanes);
        store_radix8_transpose(d, out_shift,
                               sum01_hi, sum23_hi, diff01_hi, diff23_hi,
                               component_offset + second_pair, component_offset + second_pair + 2 * lanes,
                               component_offset + 12 * lanes, component_offset + 14 * lanes);
    }

    /**
     * perform a 256-bit radix-8 first pass using bounded scratch and streamed transposes
     * @tparam local_aos keep the lane-local AoS unpack order until the stores
     * @tparam D
     * @tparam Load
     * @tparam F
     * @param d
     * @param load
     * @param out_shift
     * @param in_offset1
     * @param in_offset2
     * @param in_offset3
     * @param in_offset4
     * @param in_offset5
     * @param in_offset6
     * @param in_offset7
     */
    template <bool local_aos = false, typename D, typename Load, typename F>
    HWY_INLINE void radix8_first_pass_low_live(D d, Load&& load, F* HWY_RESTRICT out_shift,
                                               const size_t in_offset1, const size_t in_offset2,
                                               const size_t in_offset3, const size_t in_offset4,
                                               const size_t in_offset5, const size_t in_offset6,
                                               const size_t in_offset7) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr F kInvSqrt2 = static_cast<F>(detail::twiddle::kInvSqrt2);
        const auto inv_sqrt2 = hn::Set(d, kInvSqrt2);

        struct Butterfly {
            hn::Vec<D> r0, r1, r2, r3;
            hn::Vec<D> i0, i1, i2, i3;
        };
        const auto compute_even = [&]() HWY_ATTR {
            hn::Vec<D> a_r, a_i, b_r, b_i;
            load(0, a_r, a_i);
            load(in_offset4, b_r, b_i);
            const auto t0_r = hn::Add(a_r, b_r);
            const auto t0_i = hn::Add(a_i, b_i);
            const auto t1_r = hn::Sub(a_r, b_r);
            const auto t1_i = hn::Sub(a_i, b_i);

            load(in_offset2, a_r, a_i);
            load(in_offset6, b_r, b_i);
            const auto t2_r = hn::Add(a_r, b_r);
            const auto t2_i = hn::Add(a_i, b_i);
            const auto t3_r = hn::Sub(a_r, b_r);
            const auto t3_i = hn::Sub(a_i, b_i);

            Butterfly y;
            y.r0 = hn::Add(t0_r, t2_r);
            y.r1 = hn::Add(t1_r, t3_i);
            y.r2 = hn::Sub(t0_r, t2_r);
            y.r3 = hn::Sub(t1_r, t3_i);
            y.i0 = hn::Add(t0_i, t2_i);
            y.i1 = hn::Sub(t1_i, t3_r);
            y.i2 = hn::Sub(t0_i, t2_i);
            y.i3 = hn::Add(t1_i, t3_r);
            return y;
        };

        const auto compute_odd = [&]() HWY_ATTR {
            hn::Vec<D> a_r, a_i, b_r, b_i;
            load(in_offset1, a_r, a_i);
            load(in_offset5, b_r, b_i);
            const auto u0_r = hn::Add(a_r, b_r);
            const auto u0_i = hn::Add(a_i, b_i);
            const auto u1_r = hn::Sub(a_r, b_r);
            const auto u1_i = hn::Sub(a_i, b_i);

            load(in_offset3, a_r, a_i);
            load(in_offset7, b_r, b_i);
            const auto u2_r = hn::Add(a_r, b_r);
            const auto u2_i = hn::Add(a_i, b_i);
            const auto u3_r = hn::Sub(a_r, b_r);
            const auto u3_i = hn::Sub(a_i, b_i);

            Butterfly y;
            y.r0 = hn::Add(u0_r, u2_r);
            y.i0 = hn::Add(u0_i, u2_i);
            const auto raw1_r = hn::Add(u1_r, u3_i);
            const auto raw1_i = hn::Sub(u1_i, u3_r);
            y.r1 = hn::Mul(hn::Add(raw1_r, raw1_i), inv_sqrt2);
            y.i1 = hn::Mul(hn::Sub(raw1_i, raw1_r), inv_sqrt2);
            y.r2 = hn::Sub(u0_i, u2_i);
            y.i2 = hn::Neg(hn::Sub(u0_r, u2_r));
            const auto raw3_r = hn::Sub(u1_r, u3_i);
            const auto raw3_i = hn::Add(u1_i, u3_r);
            y.r3 = hn::Mul(hn::Sub(raw3_i, raw3_r), inv_sqrt2);
            y.i3 = hn::Mul(hn::Neg(hn::Add(raw3_r, raw3_i)), inv_sqrt2);
            return y;
        };

        // stage the first imaginary component while computing the other butterfly; on AVX2 float
        // doing the odd arm first keeps fewer vectors live across the streamed real stores
        static constexpr bool odd_first = HWY_TARGET == HWY_AVX2 && std::is_same_v<F, float>;
        auto first = odd_first ? compute_odd() : compute_even();
        HWY_ALIGN F first_imag[4 * lanes];
        hn::Store(first.i0, d, first_imag);
        hn::Store(first.i1, d, first_imag + lanes);
        hn::Store(first.i2, d, first_imag + 2 * lanes);
        hn::Store(first.i3, d, first_imag + 3 * lanes);
        HWY_FENCE;

        const auto second = odd_first ? compute_even() : compute_odd();
        const auto& even = odd_first ? second : first;
        const auto& odd = odd_first ? first : second;

        store_radix8_first_pass_component<local_aos>(d, out_shift,
                                                     even.r0, even.r1, even.r2, even.r3,
                                                     odd.r0, odd.r1, odd.r2, odd.r3,
                                                     0);

        first.i0 = hn::Load(d, first_imag);
        first.i1 = hn::Load(d, first_imag + lanes);
        first.i2 = hn::Load(d, first_imag + 2 * lanes);
        first.i3 = hn::Load(d, first_imag + 3 * lanes);
        store_radix8_first_pass_component<local_aos>(d, out_shift,
                                                     even.i0, even.i1, even.i2, even.i3,
                                                     odd.i0, odd.i1, odd.i2, odd.i3,
                                                     lanes);
    }

    /**
     * combine and transpose one radix-8 component for 128-bit vectors
     * @tparam D
     * @tparam F
     * @param d
     * @param out
     * @param y00
     * @param y01
     * @param y02
     * @param y03
     * @param y10
     * @param y11
     * @param y12
     * @param y13
     */
    template <typename D, typename F>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL
    store_radix8_component_128(D d, F* HWY_RESTRICT out,
                               hn::Vec<D> y00, hn::Vec<D> y01, hn::Vec<D> y02, hn::Vec<D> y03,
                               hn::Vec<D> y10, hn::Vec<D> y11, hn::Vec<D> y12, hn::Vec<D> y13) noexcept {
        static_assert(D{}.MaxBytes() == 16);
        static constexpr size_t lanes = hn::MaxLanes(d);
        using V = hn::Vec<D>;
        const auto transpose_store = [&](F* base, const size_t stride, V v0, V v1, V v2, V v3) HWY_ATTR {
            V r0, r1, r2, r3;
            transpose_4x4(d, v0, v1, v2, v3, r0, r1, r2, r3);
            hn::Store(r0, d, base);
            hn::Store(r1, d, base + stride);
            hn::Store(r2, d, base + 2 * stride);
            hn::Store(r3, d, base + 3 * stride);
        };

        if constexpr (lanes == 4) {
            const auto sum0 = hn::Add(y00, y10);
            const auto sum1 = hn::Add(y01, y11);
            const auto sum2 = hn::Add(y02, y12);
            const auto sum3 = hn::Add(y03, y13);
            const auto diff0 = hn::Sub(y00, y10);
            const auto diff1 = hn::Sub(y01, y11);
            const auto diff2 = hn::Sub(y02, y12);
            const auto diff3 = hn::Sub(y03, y13);

            transpose_store(out, 4 * lanes, sum0, sum1, sum2, sum3);
            transpose_store(out + 2 * lanes, 4 * lanes, diff0, diff1, diff2, diff3);
        } else {
            const auto lower = [&](V a, V b) HWY_ATTR {
                return hn::InterleaveLower(d, hn::Add(a, b), hn::Sub(a, b));
            };
            const auto upper = [&](V a, V b) HWY_ATTR {
                return hn::InterleaveUpper(d, hn::Add(a, b), hn::Sub(a, b));
            };
            transpose_store(out, 2 * lanes, lower(y00, y10), lower(y01, y11), lower(y02, y12), lower(y03, y13));
            transpose_store(out + 8 * lanes, 2 * lanes,
                            upper(y00, y10), upper(y01, y11), upper(y02, y12), upper(y03, y13));
        }
    }

    /**
     * perform a Stockham DIT radix-8 first pass and convert data from AoS/SoA to AoSoA
     * @tparam is_forward
     * @tparam F
     * @tparam Ptr
     * @param in
     * @param out_aosoa
     * @param n
     */
    template <bool is_forward, typename F, typename Ptr>
    inline void radix8_first_pass_fused_aosoa(Ptr in, F* HWY_RESTRICT out_aosoa, const size_t n) noexcept {
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t vector_bytes = d.MaxBytes();

        const size_t eighth_n = n >> 3;

        const size_t in_offset1 = Ptr::get_complex_offset(eighth_n);
        const size_t in_offset2 = Ptr::get_complex_offset(n >> 2);
        const size_t in_offset3 = in_offset1 + in_offset2;
        const size_t in_offset4 = Ptr::get_complex_offset(n >> 1);
        const size_t in_offset5 = in_offset1 + in_offset4;
        const size_t in_offset6 = in_offset2 + in_offset4;
        const size_t in_offset7 = in_offset1 + in_offset6;

        HWY_ASSUME(eighth_n >= lanes);
        HWY_ASSUME((eighth_n % lanes) == 0);
        if constexpr (vector_bytes == 32) {
            static constexpr bool local_aos = kUseLaneLocalAoS<F, Ptr>;
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const Ptr in_shift = in.advance_complex(j);
                auto load = [&](const size_t offset, auto& r, auto& i) HWY_ATTR {
                    load_first_pass_complex<is_forward, local_aos>(d, in_shift.shift(offset), r, i);
                };
                F* HWY_RESTRICT out_shift = out_aosoa + (j << 4);
                radix8_first_pass_low_live<local_aos>(d, load, out_shift,
                                                      in_offset1, in_offset2, in_offset3, in_offset4,
                                                      in_offset5, in_offset6, in_offset7);
            }
        } else {
            static constexpr F kInvSqrt2 = static_cast<F>(detail::twiddle::kInvSqrt2);
            const auto inv_sqrt2 = hn::Set(d, kInvSqrt2);
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const Ptr in_shift = in.advance_complex(j);

                hn::Vec<decltype(d)> y00_r, y00_i, y02_r, y02_i, y01_r, y01_i, y03_r, y03_i;
                {
                    hn::Vec<decltype(d)> a_r, a_i, b_r, b_i;

                    load_complex<is_forward>(d, in_shift, a_r, a_i);
                    load_complex<is_forward>(d, in_shift.shift(in_offset4), b_r, b_i);
                    const auto t0_r = hn::Add(a_r, b_r), t0_i = hn::Add(a_i, b_i);
                    const auto t1_r = hn::Sub(a_r, b_r), t1_i = hn::Sub(a_i, b_i);

                    load_complex<is_forward>(d, in_shift.shift(in_offset2), a_r, a_i);
                    load_complex<is_forward>(d, in_shift.shift(in_offset6), b_r, b_i);
                    const auto t2_r = hn::Add(a_r, b_r), t2_i = hn::Add(a_i, b_i);
                    const auto t3_r = hn::Sub(a_r, b_r), t3_i = hn::Sub(a_i, b_i);

                    y00_r = hn::Add(t0_r, t2_r);
                    y00_i = hn::Add(t0_i, t2_i);
                    y02_r = hn::Sub(t0_r, t2_r);
                    y02_i = hn::Sub(t0_i, t2_i);
                    y01_r = hn::Add(t1_r, t3_i);
                    y01_i = hn::Sub(t1_i, t3_r);
                    y03_r = hn::Sub(t1_r, t3_i);
                    y03_i = hn::Add(t1_i, t3_r);
                }

                hn::Vec<decltype(d)> y10_r, y10_i, y12_r, y12_i, y11_r, y11_i, y13_r, y13_i;
                {
                    hn::Vec<decltype(d)> a_r, a_i, b_r, b_i;

                    load_complex<is_forward>(d, in_shift.shift(in_offset1), a_r, a_i);
                    load_complex<is_forward>(d, in_shift.shift(in_offset5), b_r, b_i);
                    const auto u0_r = hn::Add(a_r, b_r), u0_i = hn::Add(a_i, b_i);
                    const auto u1_r = hn::Sub(a_r, b_r), u1_i = hn::Sub(a_i, b_i);

                    load_complex<is_forward>(d, in_shift.shift(in_offset3), a_r, a_i);
                    load_complex<is_forward>(d, in_shift.shift(in_offset7), b_r, b_i);
                    const auto u2_r = hn::Add(a_r, b_r), u2_i = hn::Add(a_i, b_i);
                    const auto u3_r = hn::Sub(a_r, b_r), u3_i = hn::Sub(a_i, b_i);

                    y10_r = hn::Add(u0_r, u2_r);
                    y10_i = hn::Add(u0_i, u2_i);
                    y12_r = hn::Sub(u0_r, u2_r);
                    y12_i = hn::Sub(u0_i, u2_i);
                    y11_r = hn::Add(u1_r, u3_i);
                    y11_i = hn::Sub(u1_i, u3_r);
                    y13_r = hn::Sub(u1_r, u3_i);
                    y13_i = hn::Add(u1_i, u3_r);
                }

                {
                    const auto v1_r = hn::Mul(hn::Add(y11_r, y11_i), inv_sqrt2);
                    const auto v1_i = hn::Mul(hn::Sub(y11_i, y11_r), inv_sqrt2);
                    y11_r = v1_r;
                    y11_i = v1_i;

                    const auto v2_r = y12_i;
                    const auto v2_i = hn::Neg(y12_r);
                    y12_r = v2_r;
                    y12_i = v2_i;

                    const auto v3_r = hn::Mul(hn::Sub(y13_i, y13_r), inv_sqrt2);
                    const auto v3_i = hn::Mul(hn::Neg(hn::Add(y13_r, y13_i)), inv_sqrt2);
                    y13_r = v3_r;
                    y13_i = v3_i;
                }

                F* HWY_RESTRICT out_shift = out_aosoa + (j << 4);
                store_radix8_component_128(d, out_shift,
                                           y00_r, y01_r, y02_r, y03_r, y10_r, y11_r, y12_r, y13_r);
                store_radix8_component_128(d, out_shift + lanes,
                                           y00_i, y01_i, y02_i, y03_i, y10_i, y11_i, y12_i, y13_i);
            }
        }
    }

    /**
     * perform a forward Stockham DIT radix-8 first pass on AoSoA
     * @tparam F
     * @param in_aosoa
     * @param out_aosoa
     * @param n
     */
    template <typename F>
    inline void radix8_first_pass_aosoa(const F* HWY_RESTRICT in_aosoa, F* HWY_RESTRICT out_aosoa,
                                        const size_t n) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t vector_bytes = d.MaxBytes();

        const size_t eighth_n = n >> 3;

        const size_t in_offset1 = n >> 2;
        const size_t in_offset2 = n >> 1;
        const size_t in_offset3 = in_offset1 + in_offset2;
        const size_t in_offset4 = n;
        const size_t in_offset5 = in_offset1 + in_offset4;
        const size_t in_offset6 = in_offset2 + in_offset4;
        const size_t in_offset7 = in_offset1 + in_offset6;

        HWY_ASSUME(eighth_n >= lanes);
        HWY_ASSUME((eighth_n % lanes) == 0);
        if constexpr (vector_bytes == 32) {
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const F* HWY_RESTRICT in_shift = in_aosoa + (j << 1);
                auto load = [&](const size_t offset, auto& r, auto& i) HWY_ATTR {
                    r = hn::Load(d, in_shift + offset);
                    i = hn::Load(d, in_shift + offset + lanes);
                };
                F* HWY_RESTRICT out_shift = out_aosoa + (j << 4);
                radix8_first_pass_low_live(d, load, out_shift,
                                           in_offset1, in_offset2, in_offset3, in_offset4,
                                           in_offset5, in_offset6, in_offset7);
            }
        } else {
            static constexpr F kInvSqrt2 = static_cast<F>(detail::twiddle::kInvSqrt2);
            const auto inv_sqrt2 = hn::Set(d, kInvSqrt2);
            for (size_t j = 0; j < eighth_n; j += lanes) {
                const F* HWY_RESTRICT in_shift = in_aosoa + (j << 1);

                hn::Vec<decltype(d)> y00_r, y00_i, y02_r, y02_i, y01_r, y01_i, y03_r, y03_i;
                {
                    hn::Vec<decltype(d)> a_r, a_i, b_r, b_i;

                    a_r = hn::Load(d, in_shift);
                    a_i = hn::Load(d, in_shift + lanes);
                    b_r = hn::Load(d, in_shift + in_offset4);
                    b_i = hn::Load(d, in_shift + in_offset4 + lanes);
                    const auto t0_r = hn::Add(a_r, b_r), t0_i = hn::Add(a_i, b_i);
                    const auto t1_r = hn::Sub(a_r, b_r), t1_i = hn::Sub(a_i, b_i);

                    a_r = hn::Load(d, in_shift + in_offset2);
                    a_i = hn::Load(d, in_shift + in_offset2 + lanes);
                    b_r = hn::Load(d, in_shift + in_offset6);
                    b_i = hn::Load(d, in_shift + in_offset6 + lanes);
                    const auto t2_r = hn::Add(a_r, b_r), t2_i = hn::Add(a_i, b_i);
                    const auto t3_r = hn::Sub(a_r, b_r), t3_i = hn::Sub(a_i, b_i);

                    y00_r = hn::Add(t0_r, t2_r);
                    y00_i = hn::Add(t0_i, t2_i);
                    y02_r = hn::Sub(t0_r, t2_r);
                    y02_i = hn::Sub(t0_i, t2_i);
                    y01_r = hn::Add(t1_r, t3_i);
                    y01_i = hn::Sub(t1_i, t3_r);
                    y03_r = hn::Sub(t1_r, t3_i);
                    y03_i = hn::Add(t1_i, t3_r);
                }

                hn::Vec<decltype(d)> y10_r, y10_i, y12_r, y12_i, y11_r, y11_i, y13_r, y13_i;
                {
                    hn::Vec<decltype(d)> a_r, a_i, b_r, b_i;

                    a_r = hn::Load(d, in_shift + in_offset1);
                    a_i = hn::Load(d, in_shift + in_offset1 + lanes);
                    b_r = hn::Load(d, in_shift + in_offset5);
                    b_i = hn::Load(d, in_shift + in_offset5 + lanes);
                    const auto u0_r = hn::Add(a_r, b_r), u0_i = hn::Add(a_i, b_i);
                    const auto u1_r = hn::Sub(a_r, b_r), u1_i = hn::Sub(a_i, b_i);

                    a_r = hn::Load(d, in_shift + in_offset3);
                    a_i = hn::Load(d, in_shift + in_offset3 + lanes);
                    b_r = hn::Load(d, in_shift + in_offset7);
                    b_i = hn::Load(d, in_shift + in_offset7 + lanes);
                    const auto u2_r = hn::Add(a_r, b_r), u2_i = hn::Add(a_i, b_i);
                    const auto u3_r = hn::Sub(a_r, b_r), u3_i = hn::Sub(a_i, b_i);

                    y10_r = hn::Add(u0_r, u2_r);
                    y10_i = hn::Add(u0_i, u2_i);
                    y12_r = hn::Sub(u0_r, u2_r);
                    y12_i = hn::Sub(u0_i, u2_i);
                    y11_r = hn::Add(u1_r, u3_i);
                    y11_i = hn::Sub(u1_i, u3_r);
                    y13_r = hn::Sub(u1_r, u3_i);
                    y13_i = hn::Add(u1_i, u3_r);
                }
                {
                    const auto v1_r = hn::Mul(hn::Add(y11_r, y11_i), inv_sqrt2);
                    const auto v1_i = hn::Mul(hn::Sub(y11_i, y11_r), inv_sqrt2);
                    y11_r = v1_r;
                    y11_i = v1_i;

                    const auto v2_r = y12_i;
                    const auto v2_i = hn::Neg(y12_r);
                    y12_r = v2_r;
                    y12_i = v2_i;

                    const auto v3_r = hn::Mul(hn::Sub(y13_i, y13_r), inv_sqrt2);
                    const auto v3_i = hn::Mul(hn::Neg(hn::Add(y13_r, y13_i)), inv_sqrt2);
                    y13_r = v3_r;
                    y13_i = v3_i;
                }
                F* HWY_RESTRICT out_shift = out_aosoa + (j << 4);
                store_radix8_component_128(d, out_shift,
                                           y00_r, y01_r, y02_r, y03_r, y10_r, y11_r, y12_r, y13_r);
                store_radix8_component_128(d, out_shift + lanes,
                                           y00_i, y01_i, y02_i, y03_i, y10_i, y11_i, y12_i, y13_i);
            }
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
