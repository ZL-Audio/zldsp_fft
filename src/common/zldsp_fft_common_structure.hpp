#if defined(ZLDSP_FFT_COMMON_STRUCTURE_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_STRUCTURE_HPP_
#undef ZLDSP_FFT_COMMON_STRUCTURE_HPP_
#else
#define ZLDSP_FFT_COMMON_STRUCTURE_HPP_
#endif

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <hwy/highway.h>

#ifndef ZLDSP_FFT_VECTORCALL
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64)) && !defined(_M_ARM64EC)
#define ZLDSP_FFT_VECTORCALL __vectorcall
#else
#define ZLDSP_FFT_VECTORCALL
#endif
#endif

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    // shift() takes a precomputed scalar offset; advance_complex() counts complex samples
    // AoS  [r0 i0 r1 i1 ...]       SoA  [r0 r1 ...] [i0 i1 ...]
    template <typename F>
    struct AoSPtr {
        F* HWY_RESTRICT interleaved;

        [[nodiscard]] HWY_INLINE constexpr AoSPtr shift(const size_t offset) const noexcept {
            return AoSPtr{interleaved + offset};
        }

        [[nodiscard]] HWY_INLINE constexpr AoSPtr advance_complex(const size_t count) const noexcept {
            return shift(get_complex_offset(count));
        }

        [[nodiscard]] static constexpr size_t get_complex_offset(const size_t offset) noexcept {
            return offset << 1;
        }
    };

    template <typename F>
    struct SoAPtr {
        F* HWY_RESTRICT real;
        F* HWY_RESTRICT imag;

        [[nodiscard]] HWY_INLINE constexpr SoAPtr shift(const size_t offset) const noexcept {
            return SoAPtr{real + offset, imag + offset};
        }

        [[nodiscard]] HWY_INLINE constexpr SoAPtr advance_complex(const size_t count) const noexcept {
            return shift(get_complex_offset(count));
        }

        [[nodiscard]] static constexpr size_t get_complex_offset(const size_t offset) noexcept {
            return offset;
        }
    };

    // AoSoA scratch alternates vectors [r0 ... rL-1] [i0 ... iL-1]
    // backward transforms exchange real and imaginary components on entry and exit

    /**
     * load complex numbers from a pointer wrapper into SIMD registers
     * @tparam is_forward
     * @tparam D
     * @tparam Ptr
     * @tparam V
     * @param d
     * @param ptr
     * @param r
     * @param i
     */
    template <bool is_forward, typename D, typename Ptr, typename V>
    HWY_INLINE void load_complex(D d, Ptr ptr, V& r, V& i) noexcept {
        using F = hn::TFromD<D>;
        if constexpr (std::is_same_v<Ptr, SoAPtr<F>> || std::is_same_v<Ptr, SoAPtr<const F>>) {
            if constexpr (is_forward) {
                r = hn::LoadU(d, ptr.real);
                i = hn::LoadU(d, ptr.imag);
            } else {
                i = hn::LoadU(d, ptr.real);
                r = hn::LoadU(d, ptr.imag);
            }
        } else {
            if constexpr (is_forward) {
                hn::LoadInterleaved2(d, ptr.interleaved, r, i);
            } else {
                hn::LoadInterleaved2(d, ptr.interleaved, i, r);
            }
        }
    }

    /**
     * store complex numbers from SIMD registers through a pointer wrapper
     * @tparam is_forward
     * @tparam D
     * @tparam Ptr
     * @tparam V
     * @param d
     * @param ptr
     * @param r
     * @param i
     */
    template <bool is_forward, typename D, typename Ptr, typename V>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL store_complex(D d, Ptr ptr, const V r, const V i) noexcept {
        using F = hn::TFromD<D>;
        if constexpr (std::is_same_v<Ptr, SoAPtr<F>>) {
            if constexpr (is_forward) {
                hn::StoreU(r, d, ptr.real);
                hn::StoreU(i, d, ptr.imag);
            } else {
                hn::StoreU(i, d, ptr.real);
                hn::StoreU(r, d, ptr.imag);
            }
        } else {
            if constexpr (is_forward) {
                hn::StoreInterleaved2(r, i, d, ptr.interleaved);
            } else {
                hn::StoreInterleaved2(i, r, d, ptr.interleaved);
            }
        }
    }

    /**
     * load a complex number from a pointer wrapper into scalars
     * @tparam is_forward
     * @tparam F
     * @tparam Ptr
     * @param ptr
     * @param r
     * @param i
     */
    template <bool is_forward, typename F, typename Ptr>
    HWY_INLINE void load_scalar(Ptr ptr, F& r, F& i) noexcept {
        if constexpr (std::is_same_v<Ptr, SoAPtr<F>> || std::is_same_v<Ptr, SoAPtr<const F>>) {
            r = is_forward ? ptr.real[0] : ptr.imag[0];
            i = is_forward ? ptr.imag[0] : ptr.real[0];
        } else {
            r = is_forward ? ptr.interleaved[0] : ptr.interleaved[1];
            i = is_forward ? ptr.interleaved[1] : ptr.interleaved[0];
        }
    }

    /**
     * store a complex number from scalars through a pointer wrapper
     * @tparam is_forward
     * @tparam F
     * @tparam Ptr
     * @param ptr
     * @param r
     * @param i
     */
    template <bool is_forward, typename F, typename Ptr>
    HWY_INLINE void store_scalar(Ptr ptr, const F r, const F i) noexcept {
        if constexpr (std::is_same_v<Ptr, SoAPtr<F>>) {
            ptr.real[0] = is_forward ? r : i;
            ptr.imag[0] = is_forward ? i : r;
        } else {
            ptr.interleaved[0] = is_forward ? r : i;
            ptr.interleaved[1] = is_forward ? i : r;
        }
    }

    /**
     * make an AoSPtr from a complex pointer
     * @tparam F
     * @param ptr
     * @return AoS pointer wrapper
     */
    template <typename F>
    [[nodiscard]] HWY_INLINE AoSPtr<F> make_aos(std::complex<F>* ptr) noexcept {
        return AoSPtr<F>{reinterpret_cast<F*>(ptr)};
    }

    /**
     * make an AoSPtr from a const complex pointer
     * @tparam F
     * @param ptr
     * @return AoS pointer wrapper
     */
    template <typename F>
    [[nodiscard]] HWY_INLINE AoSPtr<const F> make_aos(const std::complex<F>* ptr) noexcept {
        return AoSPtr<const F>{reinterpret_cast<const F*>(ptr)};
    }

    /**
     * make a SoAPtr from two real/imaginary pointers
     * @tparam F
     * @param ptr
     * @return SoA pointer wrapper
     */
    template <typename F>
    [[nodiscard]] HWY_INLINE SoAPtr<F> make_soa(std::array<F*, 2> ptr) noexcept {
        return SoAPtr<F>{ptr[0], ptr[1]};
    }

    /**
     * whether the first pass can use a lane-local AoS unpack and compensate in its stores or the width-4 pass
     * @tparam F
     * @tparam Ptr
     */
    template <typename F, typename Ptr>
    inline constexpr bool kUseLaneLocalAoS = HWY_TARGET == HWY_AVX2 && std::is_same_v<Ptr, AoSPtr<const F>>;

    /**
     * load complex numbers for the first pass, optionally using a lane-local AoS unpack
     * @tparam is_forward
     * @tparam local_aos
     * @tparam D
     * @tparam Ptr
     * @tparam V
     * @param d
     * @param in
     * @param real
     * @param imag
     */
    template <bool is_forward, bool local_aos, typename D, typename Ptr, typename V>
    HWY_INLINE void load_first_pass_complex(D d, Ptr in, V& real, V& imag) noexcept {
        if constexpr (!local_aos) {
            load_complex<is_forward>(d, in, real, imag);
        } else {
            auto& r = is_forward ? real : imag;
            auto& i = is_forward ? imag : real;
            const auto a = hn::LoadU(d, in.interleaved);
            const auto b = hn::LoadU(d, in.interleaved + hn::MaxLanes(d));
            const auto lo = hn::InterleaveLower(d, a, b);
            const auto hi = hn::InterleaveUpper(d, a, b);
            if constexpr (hn::MaxLanes(d) == 8) {
                r = hn::InterleaveLower(d, lo, hi);
                i = hn::InterleaveUpper(d, lo, hi);
            } else {
                r = lo;
                i = hi;
            }
        }
    }

    /**
     * perform a 4x4 matrix transpose
     * @tparam paired keep each 4x4 transpose in its original 128-bit half
     * @tparam D
     * @tparam V
     * @param d
     * @param v0
     * @param v1
     * @param v2
     * @param v3
     * @param r0
     * @param r1
     * @param r2
     * @param r3
     */
    template <bool paired = false, typename D, typename V>
    HWY_INLINE void ZLDSP_FFT_VECTORCALL
    transpose_4x4(D d, V v0, V v1, V v2, V v3, V& r0, V& r1, V& r2, V& r3) noexcept {
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t vector_bytes = D{}.MaxBytes();
        static_assert(!paired || lanes == 8);

        const auto t0 = hn::InterleaveLower(d, v0, v1);
        const auto t1 = hn::InterleaveLower(d, v2, v3);
        const auto t2 = hn::InterleaveUpper(d, v0, v1);
        const auto t3 = hn::InterleaveUpper(d, v2, v3);

        if constexpr (lanes == 2) {
            r0 = t0;
            r1 = t1;
            r2 = t2;
            r3 = t3;
        } else if constexpr (lanes == 4) {
            if constexpr (vector_bytes == 32) {
                r0 = hn::ConcatLowerLower(d, t1, t0);
                r1 = hn::ConcatLowerLower(d, t3, t2);
                r2 = hn::ConcatUpperUpper(d, t1, t0);
                r3 = hn::ConcatUpperUpper(d, t3, t2);
            } else {
                hn::Repartition<uint64_t, D> d64;
                r0 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
                r1 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
                r2 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
                r3 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
            }
        } else if constexpr (lanes == 8) {
            hn::Repartition<uint64_t, D> d64;
            const auto m0 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
            const auto m1 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1)));
            const auto m2 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
            const auto m3 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, t2), hn::BitCast(d64, t3)));
            if constexpr (paired) {
                r0 = m0;
                r1 = m1;
                r2 = m2;
                r3 = m3;
            } else {
                r0 = hn::ConcatLowerLower(d, m1, m0);
                r2 = hn::ConcatUpperUpper(d, m1, m0);
                r1 = hn::ConcatLowerLower(d, m3, m2);
                r3 = hn::ConcatUpperUpper(d, m3, m2);
            }
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
