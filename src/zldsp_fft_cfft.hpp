#pragma once

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>

#include "zldsp_fft_cfft-inl.hpp"

namespace zldsp::fft {
    /**
     * Static-dispatch CFFT plan with caller-provided scratch disjoint from input and output.
     * Concurrent transforms need separate scratch and writable buffers. CFFT owns its scratch.
     */
    template <typename F>
    using CFFTPlan = HWY_STATIC_NAMESPACE::CFFTPlan<F>;

    template <typename F>
    class CFFT {
        using Complex = std::complex<F>;
        using SoA = std::array<F*, 2>;
        using ConstSoA = std::array<const F*, 2>;

        HWY_STATIC_NAMESPACE::CFFT<F> impl_;

    public:
        explicit CFFT(const size_t cfft_order) : impl_(cfft_order) {
        }

        [[nodiscard]] size_t get_size() const noexcept {
            return impl_.get_size();
        }

        [[nodiscard]] size_t get_order() const noexcept {
            return impl_.get_order();
        }

        /**
         * perform forward CFFT from AoS input to AoS output
         * @param in_buffer
         * @param out_buffer
         */
        void forward(const Complex* in_buffer, Complex* out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform backward CFFT from AoS input to AoS output
         * @param in_buffer
         * @param out_buffer
         */
        void backward(const Complex* in_buffer, Complex* out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform forward CFFT from AoS input to SoA output
         * @param in_buffer
         * @param out_buffer
         */
        void forward(const Complex* in_buffer, SoA out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform backward CFFT from AoS input to SoA output
         * @param in_buffer
         * @param out_buffer
         */
        void backward(const Complex* in_buffer, SoA out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform forward CFFT from SoA input to AoS output
         * @param in_buffer
         * @param out_buffer
         */
        void forward(ConstSoA in_buffer, Complex* out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform forward CFFT from mutable SoA input to AoS output
         * @param in_buffer
         * @param out_buffer
         */
        void forward(std::same_as<SoA> auto in_buffer, Complex* out_buffer) noexcept {
            // constrained auto keeps braced {re, im} resolving to ConstSoA
            forward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform backward CFFT from SoA input to AoS output
         * @param in_buffer
         * @param out_buffer
         */
        void backward(ConstSoA in_buffer, Complex* out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform backward CFFT from mutable SoA input to AoS output
         * @param in_buffer
         * @param out_buffer
         */
        void backward(std::same_as<SoA> auto in_buffer, Complex* out_buffer) noexcept {
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform forward CFFT from SoA input to SoA output
         * @param in_buffer
         * @param out_buffer
         */
        void forward(ConstSoA in_buffer, SoA out_buffer) noexcept {
            impl_.forward(in_buffer, out_buffer);
        }

        /**
         * perform forward CFFT from mutable SoA input to SoA output
         * @param in_buffer
         * @param out_buffer
         */
        void forward(std::same_as<SoA> auto in_buffer, SoA out_buffer) noexcept {
            forward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }

        /**
         * perform backward CFFT from SoA input to SoA output
         * @param in_buffer
         * @param out_buffer
         */
        void backward(ConstSoA in_buffer, SoA out_buffer) noexcept {
            impl_.backward(in_buffer, out_buffer);
        }

        /**
         * perform backward CFFT from mutable SoA input to SoA output
         * @param in_buffer
         * @param out_buffer
         */
        void backward(std::same_as<SoA> auto in_buffer, SoA out_buffer) noexcept {
            backward(ConstSoA{in_buffer[0], in_buffer[1]}, out_buffer);
        }
    };
}
