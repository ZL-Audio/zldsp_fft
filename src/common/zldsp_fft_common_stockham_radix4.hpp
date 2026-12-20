#if defined(ZLDSP_FFT_COMMON_STOCKHAM_RADIX4_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_STOCKHAM_RADIX4_HPP_
#undef ZLDSP_FFT_COMMON_STOCKHAM_RADIX4_HPP_
#else
#define ZLDSP_FFT_COMMON_STOCKHAM_RADIX4_HPP_
#endif

#include <cstddef>
#include <type_traits>

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "zldsp_fft_common_structure.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    /**
     * layout between the first pass and width 4 only; for eight floats, a vector holds
     * [four outputs of butterfly t | four outputs of t + distance]
     */
    enum class Radix4Layout : size_t {
        kNatural = 1,
        kPairedDistance2 = 2,
        kPairedDistance4 = 4,
    };

    /**
     * select the first-pass radix-4 layout for a compile-time even order
     * @tparam order
     * @tparam F
     * @tparam InPtr
     * @return radix-4 first-pass layout
     */
    template <size_t order, typename F, typename InPtr>
    [[nodiscard]] inline constexpr Radix4Layout fixed_radix4_layout() noexcept {
        static_assert(order >= 6 && order % 2 == 0);
        if constexpr (HWY_TARGET == HWY_AVX2 && std::is_same_v<F, float>) {
            // the lane-local AoS unpack pairs butterflies two positions apart
            if constexpr (kUseLaneLocalAoS<F, InPtr>) {
                return Radix4Layout::kPairedDistance2;
            } else if constexpr (order >= 8) {
                // order 6 has only two vectors per arm in the width-4 pass, too few for distance 4
                return Radix4Layout::kPairedDistance4;
            }
        }
        return Radix4Layout::kNatural;
    }

    /**
     * perform a Stockham DIT radix-4 first pass and convert data from AoS/SoA to AoSoA
     * @tparam is_forward
     * @tparam layout output layout consumed by the width-4 pass
     * @tparam F
     * @tparam Ptr
     * @param in
     * @param out_aosoa
     * @param n
     */
    template <bool is_forward, Radix4Layout layout, typename F, typename Ptr>
    inline void radix4_first_pass_fused_aosoa(Ptr in, F* HWY_RESTRICT out_aosoa, const size_t n) noexcept {
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        static constexpr bool paired = layout != Radix4Layout::kNatural;
        static_assert(layout != Radix4Layout::kPairedDistance2 || kUseLaneLocalAoS<F, Ptr>);
        // AVX2 double restores natural order here by exchanging the middle stores
        static constexpr bool swap_middle = kUseLaneLocalAoS<F, Ptr> && std::is_same_v<F, double>;
        static constexpr bool local_aos = swap_middle || layout == Radix4Layout::kPairedDistance2;
        static constexpr size_t out_offset1 = (swap_middle ? 4 : 2) * lanes;
        static constexpr size_t out_offset2 = (swap_middle ? 2 : 4) * lanes;

        const size_t quarter_n = n >> 2;
        const size_t in_offset1 = Ptr::get_complex_offset(n >> 2);
        const size_t in_offset2 = Ptr::get_complex_offset(n >> 1);
        const size_t in_offset3 = in_offset1 + in_offset2;

        HWY_ASSUME(quarter_n >= lanes);
        HWY_ASSUME((quarter_n % lanes) == 0);
        for (size_t j = 0; j < quarter_n; j += lanes) {
            const Ptr in_shift = in.advance_complex(j);
            hn::Vec<decltype(d)> t0_r, t0_i, t1_r, t1_i;
            {
                hn::Vec<decltype(d)> x0_r, x0_i, x2_r, x2_i;

                load_first_pass_complex<is_forward, local_aos>(d, in_shift, x0_r, x0_i);
                load_first_pass_complex<is_forward, local_aos>(d, in_shift.shift(in_offset2), x2_r, x2_i);

                t0_r = hn::Add(x0_r, x2_r);
                t0_i = hn::Add(x0_i, x2_i);
                t1_r = hn::Sub(x0_r, x2_r);
                t1_i = hn::Sub(x0_i, x2_i);
            }
            hn::Vec<decltype(d)> t2_r, t2_i, t3_r, t3_i;
            {
                hn::Vec<decltype(d)> x1_r, x1_i, x3_r, x3_i;
                load_first_pass_complex<is_forward, local_aos>(d, in_shift.shift(in_offset1), x1_r, x1_i);
                load_first_pass_complex<is_forward, local_aos>(d, in_shift.shift(in_offset3), x3_r, x3_i);

                t2_r = hn::Add(x1_r, x3_r);
                t2_i = hn::Add(x1_i, x3_i);
                t3_r = hn::Sub(x1_r, x3_r);
                t3_i = hn::Sub(x1_i, x3_i);
            }
            F* HWY_RESTRICT out_shift = out_aosoa + (j << 3);
            {
                const auto out0_r = hn::Add(t0_r, t2_r);
                const auto out2_r = hn::Sub(t0_r, t2_r);
                const auto out1_r = hn::Add(t1_r, t3_i);
                const auto out3_r = hn::Sub(t1_r, t3_i);

                hn::Vec<decltype(d)> r0, r1, r2, r3;
                transpose_4x4<paired>(d, out0_r, out1_r, out2_r, out3_r, r0, r1, r2, r3);

                hn::Store(r0, d, out_shift);
                hn::Store(r1, d, out_shift + out_offset1);
                hn::Store(r2, d, out_shift + out_offset2);
                hn::Store(r3, d, out_shift + 6 * lanes);
            }
            {
                const auto out0_i = hn::Add(t0_i, t2_i);
                const auto out2_i = hn::Sub(t0_i, t2_i);
                const auto out1_i = hn::Sub(t1_i, t3_r);
                const auto out3_i = hn::Add(t1_i, t3_r);

                hn::Vec<decltype(d)> i0, i1, i2, i3;
                transpose_4x4<paired>(d, out0_i, out1_i, out2_i, out3_i, i0, i1, i2, i3);

                hn::Store(i0, d, out_shift + lanes);
                hn::Store(i1, d, out_shift + out_offset1 + lanes);
                hn::Store(i2, d, out_shift + out_offset2 + lanes);
                hn::Store(i3, d, out_shift + 7 * lanes);
            }
        }
    }

    /**
     * perform a forward Stockham DIT radix-4 first pass on aligned AoSoA input
     * @tparam layout output layout consumed by the width-4 pass
     * @tparam F
     * @param in_aosoa
     * @param out_aosoa
     * @param n
     */
    template <Radix4Layout layout, typename F>
    inline void radix4_first_pass_aosoa(const F* HWY_RESTRICT in_aosoa, F* HWY_RESTRICT out_aosoa,
                                        const size_t n) noexcept {
        static_assert(layout != Radix4Layout::kPairedDistance2);
        static constexpr bool paired = layout == Radix4Layout::kPairedDistance4;
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        const size_t quarter_n = n >> 2;

        const size_t in_offset1 = n >> 1;
        const size_t in_offset2 = n;
        const size_t in_offset3 = in_offset1 + in_offset2;

        HWY_ASSUME(quarter_n >= lanes);
        HWY_ASSUME((quarter_n % lanes) == 0);

        for (size_t j = 0; j < quarter_n; j += lanes) {
            const F* HWY_RESTRICT in_shift = in_aosoa + (j << 1);

            const auto x0_r = hn::Load(d, in_shift);
            const auto x0_i = hn::Load(d, in_shift + lanes);
            const auto x2_r = hn::Load(d, in_shift + in_offset2);
            const auto x2_i = hn::Load(d, in_shift + in_offset2 + lanes);

            const auto t0_r = hn::Add(x0_r, x2_r);
            const auto t0_i = hn::Add(x0_i, x2_i);
            const auto t1_r = hn::Sub(x0_r, x2_r);
            const auto t1_i = hn::Sub(x0_i, x2_i);

            const auto x1_r = hn::Load(d, in_shift + in_offset1);
            const auto x1_i = hn::Load(d, in_shift + in_offset1 + lanes);
            const auto x3_r = hn::Load(d, in_shift + in_offset3);
            const auto x3_i = hn::Load(d, in_shift + in_offset3 + lanes);

            const auto t2_r = hn::Add(x1_r, x3_r);
            const auto t2_i = hn::Add(x1_i, x3_i);
            const auto t3_r = hn::Sub(x1_r, x3_r);
            const auto t3_i = hn::Sub(x1_i, x3_i);

            F* HWY_RESTRICT out_shift = out_aosoa + (j << 3);
            {
                const auto out0_r = hn::Add(t0_r, t2_r);
                const auto out2_r = hn::Sub(t0_r, t2_r);
                const auto out1_r = hn::Add(t1_r, t3_i);
                const auto out3_r = hn::Sub(t1_r, t3_i);

                hn::Vec<decltype(d)> r0, r1, r2, r3;
                transpose_4x4<paired>(d, out0_r, out1_r, out2_r, out3_r, r0, r1, r2, r3);

                hn::Store(r0, d, out_shift);
                hn::Store(r1, d, out_shift + 2 * lanes);
                hn::Store(r2, d, out_shift + 4 * lanes);
                hn::Store(r3, d, out_shift + 6 * lanes);
            }
            {
                const auto out0_i = hn::Add(t0_i, t2_i);
                const auto out2_i = hn::Sub(t0_i, t2_i);
                const auto out1_i = hn::Sub(t1_i, t3_r);
                const auto out3_i = hn::Add(t1_i, t3_r);

                hn::Vec<decltype(d)> i0, i1, i2, i3;
                transpose_4x4<paired>(d, out0_i, out1_i, out2_i, out3_i, i0, i1, i2, i3);

                hn::Store(i0, d, out_shift + lanes);
                hn::Store(i1, d, out_shift + 3 * lanes);
                hn::Store(i2, d, out_shift + 5 * lanes);
                hn::Store(i3, d, out_shift + 7 * lanes);
            }
        }
    }

    /**
     * perform a Stockham DIT radix-4 pass when width = 4, scattering paired halves back into natural AoSoA groups
     * @tparam layout input layout produced by the first pass
     * @tparam F
     * @param in_aosoa
     * @param out_aosoa
     * @param n
     * @param w
     */
    template <Radix4Layout layout, typename F>
    inline void radix4_width4_aosoa(const F* HWY_RESTRICT in_aosoa, F* HWY_RESTRICT out_aosoa,
                                    const size_t n, const F* HWY_RESTRICT w) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t step = (lanes > 4) ? lanes : 4;
        static constexpr size_t vectors_per_step = step / lanes;
        static constexpr size_t width4_size = step;
        static constexpr size_t group_scalars = 2 * 16;
        static constexpr size_t pair_stride = static_cast<size_t>(layout);

        const size_t quarter_n = n >> 2;
        const size_t half_n = n >> 1;
        const size_t three_quarter_n = quarter_n * 3;
        const auto three_over_two_n = three_quarter_n << 1;

        hn::Vec<decltype(d)> w1_r_hoist, w1_i_hoist, w2_r_hoist, w2_i_hoist, w3_r_hoist, w3_i_hoist;
        if constexpr (vectors_per_step == 1) {
            w1_r_hoist = hn::Load(d, w);
            w1_i_hoist = hn::Load(d, w + width4_size);
            w2_r_hoist = hn::Load(d, w + width4_size * 2);
            w2_i_hoist = hn::Load(d, w + width4_size * 3);
            w3_r_hoist = hn::Load(d, w + width4_size * 4);
            w3_i_hoist = hn::Load(d, w + width4_size * 5);
        }

        HWY_ASSUME(quarter_n >= step);
        HWY_ASSUME((quarter_n % step) == 0);
        const auto process_step = [&](const size_t i, const size_t out_offset) HWY_ATTR {
            HWY_UNROLL(2)
            for (size_t v = 0; v < vectors_per_step; ++v) {
                const size_t vector_index = i + v * lanes;
                const F* HWY_RESTRICT in_shift = in_aosoa + (vector_index << 1);
                hn::Vec<decltype(d)> w1_r, w1_i, w2_r, w2_i, w3_r, w3_i;
                if constexpr (vectors_per_step == 1) {
                    w1_r = w1_r_hoist;
                    w1_i = w1_i_hoist;
                    w2_r = w2_r_hoist;
                    w2_i = w2_i_hoist;
                    w3_r = w3_r_hoist;
                    w3_i = w3_i_hoist;
                } else {
                    const size_t k = (v * lanes) & 3;
                    w1_r = hn::Load(d, w + k);
                    w1_i = hn::Load(d, w + k + width4_size);
                    w2_r = hn::Load(d, w + k + width4_size * 2);
                    w2_i = hn::Load(d, w + k + width4_size * 3);
                    w3_r = hn::Load(d, w + k + width4_size * 4);
                    w3_i = hn::Load(d, w + k + width4_size * 5);
                }

                const auto r1 = hn::Load(d, in_shift + half_n);
                const auto i1 = hn::Load(d, in_shift + half_n + lanes);
                const auto t1_r = hn::NegMulAdd(i1, w1_i, hn::Mul(r1, w1_r));
                const auto t1_i = hn::MulAdd(i1, w1_r, hn::Mul(r1, w1_i));

                const auto r3 = hn::Load(d, in_shift + three_over_two_n);
                const auto i3 = hn::Load(d, in_shift + three_over_two_n + lanes);
                const auto t3_r = hn::NegMulAdd(i3, w3_i, hn::Mul(r3, w3_r));
                const auto t3_i = hn::MulAdd(i3, w3_r, hn::Mul(r3, w3_i));

                const auto s2_r = hn::Add(t1_r, t3_r);
                const auto s2_i = hn::Add(t1_i, t3_i);
                const auto s3_r = hn::Sub(t1_r, t3_r);
                const auto s3_i = hn::Sub(t1_i, t3_i);

                hn::Vec<decltype(d)> s0_r, s0_i, s1_r, s1_i;

                const auto r2 = hn::Load(d, in_shift + n);
                const auto i2 = hn::Load(d, in_shift + n + lanes);
                const auto t2_r = hn::NegMulAdd(i2, w2_i, hn::Mul(r2, w2_r));
                const auto t2_i = hn::MulAdd(i2, w2_r, hn::Mul(r2, w2_i));

                const auto r0 = hn::Load(d, in_shift);
                const auto i0 = hn::Load(d, in_shift + lanes);

                s0_r = hn::Add(r0, t2_r);
                s0_i = hn::Add(i0, t2_i);
                s1_r = hn::Sub(r0, t2_r);
                s1_i = hn::Sub(i0, t2_i);

                const auto out0_r = hn::Add(s0_r, s2_r);
                const auto out0_i = hn::Add(s0_i, s2_i);
                const auto out1_r = hn::Add(s1_r, s3_i);
                const auto out1_i = hn::Sub(s1_i, s3_r);
                const auto out2_r = hn::Sub(s0_r, s2_r);
                const auto out2_i = hn::Sub(s0_i, s2_i);
                const auto out3_r = hn::Sub(s1_r, s3_i);
                const auto out3_i = hn::Add(s1_i, s3_r);

                if constexpr (lanes > 4) {
                    static constexpr size_t upper = pair_stride * group_scalars;
                    F* HWY_RESTRICT out_shift = out_aosoa + out_offset;

                    const auto out01_r_lo = hn::ConcatLowerLower(d, out1_r, out0_r);
                    const auto out01_i_lo = hn::ConcatLowerLower(d, out1_i, out0_i);
                    const auto out23_r_lo = hn::ConcatLowerLower(d, out3_r, out2_r);
                    const auto out23_i_lo = hn::ConcatLowerLower(d, out3_i, out2_i);

                    const auto out01_r_hi = hn::ConcatUpperUpper(d, out1_r, out0_r);
                    const auto out01_i_hi = hn::ConcatUpperUpper(d, out1_i, out0_i);
                    const auto out23_r_hi = hn::ConcatUpperUpper(d, out3_r, out2_r);
                    const auto out23_i_hi = hn::ConcatUpperUpper(d, out3_i, out2_i);

                    hn::Store(out01_r_lo, d, out_shift);
                    hn::Store(out01_i_lo, d, out_shift + lanes);
                    hn::Store(out23_r_lo, d, out_shift + lanes * 2);
                    hn::Store(out23_i_lo, d, out_shift + lanes * 3);
                    hn::Store(out01_r_hi, d, out_shift + upper);
                    hn::Store(out01_i_hi, d, out_shift + upper + lanes);
                    hn::Store(out23_r_hi, d, out_shift + upper + lanes * 2);
                    hn::Store(out23_i_hi, d, out_shift + upper + lanes * 3);
                } else {
                    const size_t k = (v * lanes) & 3;
                    F* HWY_RESTRICT out_shift = out_aosoa + out_offset + k * 2;

                    hn::Store(out0_r, d, out_shift);
                    hn::Store(out0_i, d, out_shift + lanes);
                    hn::Store(out1_r, d, out_shift + 8);
                    hn::Store(out1_i, d, out_shift + 8 + lanes);
                    hn::Store(out2_r, d, out_shift + 16);
                    hn::Store(out2_i, d, out_shift + 16 + lanes);
                    hn::Store(out3_r, d, out_shift + 24);
                    hn::Store(out3_i, d, out_shift + 24 + lanes);
                }
            }
        };
        if constexpr (layout != Radix4Layout::kNatural) {
            static_assert(lanes == 8);
            HWY_ASSUME(quarter_n % (pair_stride * step) == 0);
            HWY_UNROLL(1)
            for (size_t start = 0; start < quarter_n; start += pair_stride * step) {
                if constexpr (layout == Radix4Layout::kPairedDistance2) {
                    process_step(start, start * 8);
                    process_step(start + step, start * 8 + group_scalars);
                } else {
                    HWY_UNROLL(1)
                    for (size_t t = 0; t < pair_stride; ++t) {
                        process_step(start + t * step, start * 8 + t * group_scalars);
                    }
                }
            }
        } else {
            for (size_t i = 0; i < quarter_n; i += step) {
                process_step(i, i * 8);
            }
        }
    }

    /**
     * perform a Stockham DIT radix-4 pass when width >= 8
     * @tparam F
     * @param in_aosoa
     * @param out_aosoa
     * @param n
     * @param width
     * @param w
     */
    template <typename F>
    inline void radix4_aosoa(const F* HWY_RESTRICT in_aosoa, F* HWY_RESTRICT out_aosoa,
                             const size_t n, const size_t width, const F* HWY_RESTRICT w) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));
        out_aosoa = static_cast<F*>(HWY_ASSUME_ALIGNED(out_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        const auto quarter_n = n >> 2;
        const auto half_n = n >> 1;
        const auto three_quarter_n = quarter_n + half_n;
        const auto three_over_two_n = three_quarter_n << 1;

        const auto double_width = width << 1;
        const auto triple_width = width * 3;
        const auto quad_width = width << 2;
        const auto sextuple_width = triple_width << 1;

        HWY_ASSUME(quarter_n >= lanes);
        HWY_ASSUME((quarter_n % lanes) == 0);
        HWY_ASSUME(width >= lanes);
        HWY_ASSUME((width % lanes) == 0);
        HWY_ASSUME((quarter_n % width) == 0);
        const F* HWY_RESTRICT in_block = in_aosoa;
        const F* HWY_RESTRICT in_end = in_aosoa + (quarter_n << 1);
        F* HWY_RESTRICT out_block = out_aosoa;
        HWY_UNROLL(1)
        for (; in_block < in_end; in_block += double_width, out_block += width << 3) {
            size_t offset = 0;
            const F* HWY_RESTRICT w_shift = w;
            HWY_UNROLL(1)
            for (; offset < double_width; offset += lanes << 1, w_shift += lanes * 6) {
                const F* HWY_RESTRICT in_shift = in_block + offset;

                hn::Vec<decltype(d)> s2_r, s2_i, s3_r, s3_i;
                {
                    const auto w1_r = hn::Load(d, w_shift);
                    const auto w1_i = hn::Load(d, w_shift + lanes);
                    const auto r1 = hn::Load(d, in_shift + half_n);
                    const auto i1 = hn::Load(d, in_shift + half_n + lanes);
                    const auto t1_r = hn::NegMulAdd(i1, w1_i, hn::Mul(r1, w1_r));
                    const auto t1_i = hn::MulAdd(i1, w1_r, hn::Mul(r1, w1_i));

                    const auto w3_r = hn::Load(d, w_shift + lanes * 4);
                    const auto w3_i = hn::Load(d, w_shift + lanes * 5);
                    const auto r3 = hn::Load(d, in_shift + three_over_two_n);
                    const auto i3 = hn::Load(d, in_shift + three_over_two_n + lanes);
                    const auto t3_r = hn::NegMulAdd(i3, w3_i, hn::Mul(r3, w3_r));
                    const auto t3_i = hn::MulAdd(i3, w3_r, hn::Mul(r3, w3_i));

                    s2_r = hn::Add(t1_r, t3_r);
                    s2_i = hn::Add(t1_i, t3_i);
                    s3_r = hn::Sub(t1_r, t3_r);
                    s3_i = hn::Sub(t1_i, t3_i);
                }

                hn::Vec<decltype(d)> s0_r, s0_i, s1_r, s1_i;

                const auto w2_r = hn::Load(d, w_shift + lanes * 2);
                const auto w2_i = hn::Load(d, w_shift + lanes * 3);
                const auto r2 = hn::Load(d, in_shift + n);
                const auto i2 = hn::Load(d, in_shift + n + lanes);
                const auto t2_r = hn::NegMulAdd(i2, w2_i, hn::Mul(r2, w2_r));
                const auto t2_i = hn::MulAdd(i2, w2_r, hn::Mul(r2, w2_i));

                const auto r0 = hn::Load(d, in_shift);
                const auto i0 = hn::Load(d, in_shift + lanes);

                s0_r = hn::Add(r0, t2_r);
                s0_i = hn::Add(i0, t2_i);
                s1_r = hn::Sub(r0, t2_r);
                s1_i = hn::Sub(i0, t2_i);

                F* HWY_RESTRICT out_shift = out_block + offset;

                hn::Store(hn::Add(s0_r, s2_r), d, out_shift);
                hn::Store(hn::Add(s0_i, s2_i), d, out_shift + lanes);
                hn::Store(hn::Add(s1_r, s3_i), d, out_shift + double_width);
                hn::Store(hn::Sub(s1_i, s3_r), d, out_shift + double_width + lanes);
                hn::Store(hn::Sub(s0_r, s2_r), d, out_shift + quad_width);
                hn::Store(hn::Sub(s0_i, s2_i), d, out_shift + quad_width + lanes);
                hn::Store(hn::Sub(s1_r, s3_i), d, out_shift + sextuple_width);
                hn::Store(hn::Add(s1_i, s3_r), d, out_shift + sextuple_width + lanes);
            }
        }
    }

    /**
     * store one complex vector in the Stockham last pass
     * @tparam is_forward
     * @tparam D
     * @tparam Ptr
     * @tparam V
     * @param d
     * @param out
     * @param r
     * @param i
     */
    template <bool is_forward, typename D, typename Ptr, typename V>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_last_pass(D d, Ptr out, const V r, const V i) noexcept {
        if constexpr (HWY_TARGET == HWY_AVX2 && std::is_same_v<Ptr, AoSPtr<double>>) {
            static_assert(hn::MaxLanes(d) == 4);
            const auto first = is_forward ? r : i;
            const auto second = is_forward ? i : r;
            const auto even = hn::InterleaveLower(d, first, second);
            const auto odd = hn::InterleaveUpper(d, first, second);

            const hn::Half<D> dh;
            hn::StoreU(hn::LowerHalf(dh, even), dh, out.interleaved);
            hn::StoreU(hn::LowerHalf(dh, odd), dh, out.interleaved + 2);
            hn::StoreU(hn::UpperHalf(dh, even), dh, out.interleaved + 4);
            hn::StoreU(hn::UpperHalf(dh, odd), dh, out.interleaved + 6);
        } else {
            store_complex<is_forward>(d, out, r, i);
        }
    }

    /**
     * perform a Stockham DIT radix-4 last pass and convert data from AoSoA to AoS/SoA
     * @tparam is_forward
     * @tparam F
     * @tparam Ptr
     * @param in_aosoa
     * @param out
     * @param n
     * @param width
     * @param w
     */
    template <bool is_forward, typename F, typename Ptr>
    inline void radix4_last_pass_fused_aosoa(const F* HWY_RESTRICT in_aosoa, Ptr out,
                                             const size_t n, const size_t width,
                                             const F* HWY_RESTRICT w) noexcept {
        in_aosoa = static_cast<const F*>(HWY_ASSUME_ALIGNED(in_aosoa, HWY_ALIGNMENT));

        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);

        const size_t quarter_n = n >> 2;
        const size_t half_n = n >> 1;
        const size_t three_quarter_n = quarter_n * 3;

        const size_t in_offset1 = quarter_n << 1;
        const size_t in_offset2 = half_n << 1;
        const size_t in_offset3 = three_quarter_n << 1;

        const size_t out_offset1 = Ptr::get_complex_offset(quarter_n);
        const size_t out_offset2 = Ptr::get_complex_offset(half_n);
        const size_t out_offset3 = out_offset1 + out_offset2;
        const size_t out_step = Ptr::get_complex_offset(lanes);

        const F* HWY_RESTRICT in_shift = in_aosoa;
        const F* HWY_RESTRICT const in_end = in_aosoa + in_offset1;
        const F* HWY_RESTRICT w_shift = w;
        Ptr out_shift = out;

        HWY_ASSUME(width == quarter_n);
        HWY_ASSUME(quarter_n >= lanes);
        HWY_ASSUME((quarter_n % lanes) == 0);
        for (; in_shift < in_end; in_shift += lanes << 1, w_shift += lanes * 6, out_shift = out_shift.shift(out_step)) {
            hn::Vec<decltype(d)> t1_r, t1_i;
            {
                const auto w1_r = hn::Load(d, w_shift);
                const auto w1_i = hn::Load(d, w_shift + lanes);
                const auto r1 = hn::Load(d, in_shift + in_offset1);
                const auto i1 = hn::Load(d, in_shift + in_offset1 + lanes);
                t1_r = hn::NegMulAdd(i1, w1_i, hn::Mul(r1, w1_r));
                t1_i = hn::MulAdd(i1, w1_r, hn::Mul(r1, w1_i));
            }
            hn::Vec<decltype(d)> t3_r, t3_i;
            {
                const auto w3_r = hn::Load(d, w_shift + lanes * 4);
                const auto w3_i = hn::Load(d, w_shift + lanes * 5);
                const auto r3 = hn::Load(d, in_shift + in_offset3);
                const auto i3 = hn::Load(d, in_shift + in_offset3 + lanes);
                t3_r = hn::NegMulAdd(i3, w3_i, hn::Mul(r3, w3_r));
                t3_i = hn::MulAdd(i3, w3_r, hn::Mul(r3, w3_i));
            }

            const auto s2_r = hn::Add(t1_r, t3_r);
            const auto s2_i = hn::Add(t1_i, t3_i);
            const auto s3_r = hn::Sub(t1_r, t3_r);
            const auto s3_i = hn::Sub(t1_i, t3_i);

            hn::Vec<decltype(d)> t2_r, t2_i;
            {
                const auto w2_r = hn::Load(d, w_shift + lanes * 2);
                const auto w2_i = hn::Load(d, w_shift + lanes * 3);
                const auto r2 = hn::Load(d, in_shift + in_offset2);
                const auto i2 = hn::Load(d, in_shift + in_offset2 + lanes);
                t2_r = hn::NegMulAdd(i2, w2_i, hn::Mul(r2, w2_r));
                t2_i = hn::MulAdd(i2, w2_r, hn::Mul(r2, w2_i));
            }

            const auto r0 = hn::Load(d, in_shift);
            const auto i0 = hn::Load(d, in_shift + lanes);
            const auto s0_r = hn::Add(r0, t2_r);
            const auto s0_i = hn::Add(i0, t2_i);
            const auto s1_r = hn::Sub(r0, t2_r);
            const auto s1_i = hn::Sub(i0, t2_i);

            store_last_pass<is_forward>(d, out_shift, hn::Add(s0_r, s2_r), hn::Add(s0_i, s2_i));
            store_last_pass<is_forward>(d, out_shift.shift(out_offset2), hn::Sub(s0_r, s2_r), hn::Sub(s0_i, s2_i));
            store_last_pass<is_forward>(d, out_shift.shift(out_offset1), hn::Add(s1_r, s3_i), hn::Sub(s1_i, s3_r));
            store_last_pass<is_forward>(d, out_shift.shift(out_offset3), hn::Sub(s1_r, s3_i), hn::Add(s1_i, s3_r));
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
