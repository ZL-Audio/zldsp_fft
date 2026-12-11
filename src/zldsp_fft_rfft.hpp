#pragma once

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>

#include "zldsp_fft_rfft-inl.hpp"

namespace zldsp::fft {
    /**
     * Static-dispatch RFFT plan with caller-provided scratch disjoint from input, output, and spectrum.
     * Concurrent transforms need separate scratch and writable buffers. RFFT owns its scratch.
     */
    template <typename F>
    using RFFTPlan = HWY_STATIC_NAMESPACE::RFFTPlan<F>;

    template <typename F>
    class RFFT {
        using Complex = std::complex<F>;
        using SoA = std::array<F*, 2>;
        using ConstSoA = std::array<const F*, 2>;

        HWY_STATIC_NAMESPACE::RFFT<F> impl_;

    public:
        explicit RFFT(const size_t rfft_order) : impl_(rfft_order) {
        }

        [[nodiscard]] size_t get_size() const noexcept {
            return impl_.get_size();
        }

        [[nodiscard]] size_t get_order() const noexcept {
            return impl_.get_order();
        }

        /**
         * perform forward RFFT from real input to AoS output
         * @param in_buffer
         * @param out_buffer
         */
        void forward(const F* in_buffer, Complex* out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform forward RFFT from real input to SoA output
         * @param in_buffer
         * @param out_buffer
         */
        void forward(const F* in_buffer, SoA out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform backward RFFT from AoS input to real output
         * @param in_buffer
         * @param out_buffer
         */
        void backward(const Complex* in_buffer, F* out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform backward RFFT from SoA input to real output
         * @param in_buffer
         * @param out_buffer
         */
        void backward(ConstSoA in_buffer, F* out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform backward RFFT from mutable SoA input to real output
         * @param in_buffer
         * @param out_buffer
         */
        void backward(std::same_as<SoA> auto in_buffer, F* out_buffer) noexcept {
            // constrained auto keeps braced {re, im} resolving to ConstSoA
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform forward RFFT and write squared magnitudes
         * @param in_buffer
         * @param out_buffer
         */
        void forward_sqr_mag(const F* in_buffer, F* out_buffer) noexcept {
            impl_.forward_sqr_mag(in_buffer, out_buffer);
        }

        /**
         * perform RFFT convolution with AoS spectrum
         * @param in_buffer
         * @param spectrum
         * @param out_buffer
         */
        void convolve(const F* in_buffer, const Complex* spectrum, F* out_buffer) noexcept {
            impl_.convolve(in_buffer, spectrum, out_buffer);
        }

        /**
         * perform RFFT convolution with SoA spectrum
         * @param in_buffer
         * @param spectrum
         * @param out_buffer
         */
        void convolve(const F* in_buffer, ConstSoA spectrum, F* out_buffer) noexcept {
            impl_.convolve(in_buffer, spectrum, out_buffer);
        }

        /**
         * perform RFFT convolution with real spectrum
         * @param in_buffer
         * @param spectrum
         * @param out_buffer
         */
        void convolve(const F* in_buffer, const F* spectrum, F* out_buffer) noexcept {
            impl_.convolve(in_buffer, spectrum, out_buffer);
        }
    };
}
