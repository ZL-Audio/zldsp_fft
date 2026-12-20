#if defined(ZLDSP_FFT_COMMON_INIT_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_INIT_HPP_
#undef ZLDSP_FFT_COMMON_INIT_HPP_
#else
#define ZLDSP_FFT_COMMON_INIT_HPP_
#endif

#include <algorithm>
#include <bit>
#include <complex>
#include <cstddef>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "zldsp_fft_common_system.hpp"
#include "zldsp_fft_common_twiddle.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    namespace hn = hwy::HWY_NAMESPACE;

    // signed radix-4 DIF uses digits 0, 1, 2, -1 and shares the first harmonic between the odd arms
    inline constexpr size_t kMacroTwiddleHarmonics = 2;
    inline constexpr size_t kMacroTwiddleScalars = 2 * kMacroTwiddleHarmonics;

    struct MacroTwiddleStage {
        size_t w_stride = 0;
        // use zero for a dense table, otherwise store two fine roots per position
        // in SIMD blocks followed by two complex coarse roots per tile
        size_t tile_width = 0;
    };

    /**
     * get the SIMD-aligned macro twiddle tile width from the L1 data-cache budget
     * @tparam F
     * @return power-of-two tile width, capped at 256 butterfly positions
     */
    template <typename F>
    [[nodiscard]] inline size_t get_macro_twiddle_tile_width() {
        // budget one sixth of L1 for the fine factors
        const size_t max_tile_width = get_l1d_cache_size() / (6 * kMacroTwiddleScalars * sizeof(F));
        static constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        return std::max(lanes, std::min<size_t>(256, std::bit_floor(max_tile_width)));
    }

    /**
     * allocate aligned storage for count elements, or nullptr when count is zero
     * @tparam T
     * @param count
     * @return aligned unique pointer
     */
    template <typename T>
    [[nodiscard]] inline hwy::AlignedFreeUniquePtr<T[]> allocate_aligned(const size_t count) {
        // Highway aborts on an empty allocation
        if (count == 0) {
            return nullptr;
        }
        auto ptr = hwy::AllocateAligned<T>(count);
        if (!ptr) {
            throw std::bad_alloc{};
        }
        return ptr;
    }

    /**
     * byte alignment of caller-provided scratch: the Highway alignment the kernels assume on every buffer
     */
    inline constexpr size_t kScratchAlignment = HWY_ALIGNMENT;

    /**
     * round a scratch element count up to the scratch alignment
     * @tparam F
     * @param count
     * @return aligned element count
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t align_scratch_count(const size_t count) noexcept {
        constexpr size_t alignment = kScratchAlignment / sizeof(F);
        return (count + alignment - 1) / alignment * alignment;
    }

    /**
     * read-only CFFT plan; transform workspace lives in caller-provided scratch
     */
    template <typename F>
    struct CFFTState {
        size_t cfft_size = 0;
        size_t cfft_order = 0;

        size_t micro_order = 0;
        hwy::AlignedFreeUniquePtr<const F[]> micro_w;
        size_t micro_stride = 0;

        size_t num_macro_stages = 0;
        hwy::AlignedFreeUniquePtr<const F[]> macro_w;
        std::vector<MacroTwiddleStage> macro_stages;
        size_t macro_stride = 0;

        size_t num_micro_ffts = 0;
        size_t transpose_tile_stride = 0;
        std::vector<size_t> radix4_digit_reversal;

        // scratch layout, in F elements
        size_t scratch_size = 0;
    };

    inline constexpr size_t kHybridTransposeTileRows = 64;

    /**
     * get cache-line color padding while retaining Highway alignment
     * @tparam F
     * @return padding in scalar elements
     */
    template <typename F>
    [[nodiscard]] inline size_t get_cache_color_padding() {
        const size_t line_size = std::max<size_t>(get_cache_line_size(), HWY_ALIGNMENT);
        const size_t aligned_size = ((line_size + HWY_ALIGNMENT - 1) / HWY_ALIGNMENT) * HWY_ALIGNMENT;
        return aligned_size / sizeof(F);
    }

    /**
     * get padded workspace stride for one CFFT component
     * @tparam F
     * @param cfft_size
     * @return stride in scalar elements
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t get_cfft_stride(const size_t cfft_size) noexcept {
        return cfft_size + (64 / sizeof(F)) + 16;
    }

    /**
     * get padding for each terminal-transpose row
     * @tparam F
     * @return padding in scalar elements
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t get_transpose_padding() noexcept {
        return 64 / sizeof(std::complex<F>);
    }

    /**
     * generate twiddle factors for order = 4 or order = 5, storing all real twiddles followed by all imaginary twiddles
     * @tparam F
     * @param order
     * @return aligned twiddle buffer
     */
    template <typename F>
    [[nodiscard]] inline hwy::AlignedFreeUniquePtr<F[]> generate_order_4_5_w(const size_t order) {
        const size_t n = size_t{1} << order;
        const size_t width = n / 4;
        const size_t component_size = 3 * width;
        auto w = allocate_aligned<F>(2 * component_size);
        F* HWY_RESTRICT w_r = w.get();
        F* HWY_RESTRICT w_i = w.get() + component_size;

        twiddle::generate_radix4<F>(n, [&](const size_t m, const size_t k, const twiddle::Pair<F> p) {
            w_r[m * width + k] = p.c;
            w_i[m * width + k] = p.s;
        });
        return w;
    }

    /**
     * generate dense radix-4 twiddle factors directly into SIMD blocks
     * @tparam F
     * @tparam lanes
     * @tparam harmonics number of roots per position (2 for macro DIF, 3 for Stockham)
     * @param width
     * @param w
     */
    template <typename F, size_t lanes, size_t harmonics = 3>
    inline void generate_dense_radix4_w(const size_t width, F* const w) {
        const auto write = [&](const size_t m, const size_t k, const twiddle::Pair<F> p) {
            const size_t offset = ((k / lanes) * harmonics + m) * 2 * lanes + k % lanes;
            w[offset] = p.c;
            w[offset + lanes] = p.s;
        };
        twiddle::generate_radix4<F, harmonics>(width << 2, write);
        // repeat small stages to fill SIMD lanes
        for (size_t k = width; k < lanes; ++k) {
            for (size_t m = 0; m < harmonics; ++m) {
                w[2 * m * lanes + k] = w[2 * m * lanes + (k & (width - 1))];
                w[(2 * m + 1) * lanes + k] = w[(2 * m + 1) * lanes + (k & (width - 1))];
            }
        }
    }

    /**
     * get the first twiddle-free radix (4 or 8) for Stockham orders >= 6
     * @param order
     * @return first-pass radix
     */
    [[nodiscard]] inline constexpr size_t stockham_first_radix(const size_t order) noexcept {
        return order % 2 == 0 ? 4 : 8;
    }

    /**
     * get the number of Stockham passes for orders >= 6
     * @param order
     * @return pass count
     */
    [[nodiscard]] inline constexpr size_t stockham_num_passes(const size_t order) noexcept {
        return order / 2;
    }

    /**
     * get the twiddle stride for one Stockham radix-4 pass
     * @tparam F
     * @param width
     * @return twiddle stride in scalar elements
     */
    template <typename F>
    [[nodiscard]] inline constexpr size_t stockham_w_stride(const size_t width) noexcept {
        constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        return 6 * std::max(width, lanes);
    }

    /**
     * generate Stockham stage twiddle factors for order >= 6; each radix-4 pass after the first multiplies width by four, ending at n / 4
     * @tparam F
     * @param order
     * @return aligned twiddle buffer
     */
    template <typename F>
    [[nodiscard]] inline hwy::AlignedFreeUniquePtr<F[]> generate_stockham_w(const size_t order) {
        constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        const size_t first_width = stockham_first_radix(order);
        const size_t last_width = (size_t{1} << order) / 4;
        size_t count = 0;
        for (size_t width = first_width; width <= last_width; width *= 4) {
            count += stockham_w_stride<F>(width);
        }

        auto w = allocate_aligned<F>(count);
        F* stage = w.get();
        for (size_t width = first_width; width <= last_width; width *= 4) {
            if (width == 4) {
                // the width-4 kernel consumes a full group even with two double lanes
                generate_dense_radix4_w<F, std::max<size_t>(4, lanes)>(width, stage);
            } else {
                generate_dense_radix4_w<F, lanes>(width, stage);
            }
            stage += stockham_w_stride<F>(width);
        }
        return w;
    }

    /**
     * initialize twiddle factors for macro Cooley-Tukey DIF CFFT
     * @tparam F
     * @param order
     * @param num_stages
     * @param w
     * @param stages
     * @return stride size
     */
    template <typename F>
    inline size_t init_cooley_tukey_cfft_state(const size_t order, const size_t num_stages,
                                               hwy::AlignedFreeUniquePtr<F[]>& w,
                                               std::vector<MacroTwiddleStage>& stages) {
        static constexpr hn::ScalableTag<F> d;
        static constexpr size_t lanes = hn::MaxLanes(d);
        static constexpr size_t vector_bytes = d.MaxBytes();
        const size_t n = static_cast<size_t>(1) << order;
        stages.resize(num_stages);
        size_t tile_width = 0;
        size_t min_compact_order = 0;
        if constexpr (vector_bytes == 32) {
            tile_width = get_macro_twiddle_tile_width<F>();
            min_compact_order = get_hybrid_order_thresholds<F>().second;
        }
        // use compact 256-bit tables for nodes at or above the hybrid switching order
        {
            for (size_t i = 0; i < num_stages; ++i) {
                const size_t sub_n = n >> (2 * i);
                const size_t width = sub_n >> 2;
                const size_t num_blocks = std::max<size_t>(1, width / lanes);
                auto& stage = stages[i];
                stage = {num_blocks * kMacroTwiddleScalars * lanes, 0};
                if constexpr (vector_bytes == 32) {
                    if (order - 2 * i >= min_compact_order) {
                        const size_t stage_tile_width = std::min(tile_width, width);
                        const size_t coarse_scalars = kMacroTwiddleScalars * (width / stage_tile_width);
                        // keep every subsequent stage aligned for SIMD loads
                        const size_t compact_stride = kMacroTwiddleScalars * stage_tile_width +
                            ((coarse_scalars + lanes - 1) / lanes) * lanes;
                        stage = {compact_stride, stage_tile_width};
                    }
                }
            }
        }
        // allocate twiddle storage
        {
            size_t w_size = 0;
            for (const auto& stage : stages) {
                w_size += stage.w_stride;
            }
            w = common::allocate_aligned<F>(w_size);
        }
        // calculate twiddle values
        {
            size_t offset = 0;
            for (size_t i = 0; i < num_stages; ++i) {
                const size_t sub_n = n >> (2 * i);
                const size_t width = sub_n >> 2;
                const auto& stage = stages[i];
                if (stage.tile_width == 0) {
                    generate_dense_radix4_w<F, lanes, kMacroTwiddleHarmonics>(width, w.get() + offset);
                } else {
                    const size_t num_blocks = std::max<size_t>(1, stage.tile_width / lanes);
                    const twiddle::Stage<F> roots(sub_n, kMacroTwiddleHarmonics * (stage.tile_width - 1));
                    for (size_t b = 0; b < num_blocks; ++b) {
                        F* const block = w.get() + offset + b * kMacroTwiddleScalars * lanes;
                        for (size_t l = 0; l < lanes; ++l) {
                            const size_t index = (b * lanes + l) & (width - 1);
                            for (size_t m = 0; m < kMacroTwiddleHarmonics; ++m) {
                                const auto p = roots.forward(index * (m + 1));
                                block[2 * m * lanes + l] = p.c;
                                block[(2 * m + 1) * lanes + l] = p.s;
                            }
                        }
                    }
                    // use the roots at the first position of each tile as its coarse factors
                    F* coarse = w.get() + offset + kMacroTwiddleScalars * stage.tile_width;
                    generate_dense_radix4_w<F, 1, kMacroTwiddleHarmonics>(width / stage.tile_width, coarse);
                }
                offset += stage.w_stride;
            }
        }
        return get_cfft_stride<F>(static_cast<size_t>(1) << order);
    }

    /**
     * map natural output rows to physical DIF leaves by reversing signed radix-4 digits
     * @param num_micro_ffts
     * @param num_macro_stages
     * @param radix4_digit_reversal
     */
    inline void init_radix4_digit_reversal(const size_t num_micro_ffts, const size_t num_macro_stages,
                                           std::vector<size_t>& radix4_digit_reversal) {
        radix4_digit_reversal.resize(num_micro_ffts);
        for (size_t i = 0; i < num_micro_ffts; ++i) {
            size_t reversed_index = 0;
            size_t index = i;
            for (size_t digit_index = 0; digit_index < num_macro_stages; ++digit_index) {
                const size_t digit = index & 3;
                // arm 3 uses digit -1, so rewrite 4*j + 3 as 4*(j + 1) - 1
                // the hybrid tail applies the final carry as a one-bin rotation
                index = (index >> 2) + (digit == 3);
                reversed_index = (reversed_index << 2) | digit;
            }
            radix4_digit_reversal[i] = reversed_index;
        }
    }

    /**
     * initialize twiddle factors and the scratch layout for CFFT
     * @tparam F
     * @param cfft_order
     * @return initialized CFFT state
     */
    template <typename F>
    [[nodiscard]] inline CFFTState<F> make_cfft_state(const size_t cfft_order) {
        CFFTState<F> state;
        state.cfft_order = cfft_order;
        state.cfft_size = size_t{1} << cfft_order;
        state.micro_order = cfft_order;
        const auto [max_l1_order, hybrid_switch_order] = get_hybrid_order_thresholds<F>();
        if (cfft_order >= hybrid_switch_order) {
            // each macro radix-4 stage consumes two bits; keep the leaf order at or below the L1 limit
            state.micro_order = max_l1_order - ((cfft_order - max_l1_order) % 2);
            state.num_macro_stages = (cfft_order - state.micro_order) / 2;
        }

        const size_t micro_fft_size = size_t{1} << state.micro_order;
        if (state.micro_order >= 6) {
            state.micro_stride = get_cfft_stride<F>(micro_fft_size);
            state.micro_w = generate_stockham_w<F>(state.micro_order);
        } else if (state.micro_order >= 4) {
            state.micro_w = generate_order_4_5_w<F>(state.micro_order);
        }

        if (state.num_macro_stages == 0) {
            // two alternating buffers, each holding a real and an imaginary component
            state.scratch_size = 4 * state.micro_stride;
            return state;
        }

        hwy::AlignedFreeUniquePtr<F[]> macro_w;
        state.macro_stride = init_cooley_tukey_cfft_state(cfft_order, state.num_macro_stages,
                                                          macro_w, state.macro_stages);
        state.macro_w = std::move(macro_w);
        state.num_micro_ffts = size_t{1} << (cfft_order - state.micro_order);
        const size_t tile_rows = std::min(kHybridTransposeTileRows, state.num_micro_ffts);
        state.transpose_tile_stride =
            tile_rows * (micro_fft_size + get_transpose_padding<F>()) + get_cache_color_padding<F>();

        // hybrid scratch holds the macro leaves, both tile planes, and one reusable micro buffer
        state.scratch_size = 2 * state.macro_stride + 2 * state.transpose_tile_stride + 2 * state.micro_stride;
        init_radix4_digit_reversal(state.num_micro_ffts, state.num_macro_stages, state.radix4_digit_reversal);
        return state;
    }

    /**
     * dispatch RFFT pre-processing, post-processing, and weight packing with the matching SIMD tag
     * @tparam F
     * @tparam Func
     * @param cfft_order
     * @param func
     * @return result of func(tag)
     */
    template <typename F, typename Func>
    HWY_INLINE auto dispatch_rfft_tag(const size_t cfft_order, Func&& func) noexcept {
        switch (cfft_order) {
        case 0:
        case 1:
            return func(hn::CappedTag<F, 1>());
        case 2:
            return func(hn::CappedTag<F, 2>());
        case 3:
            return func(hn::CappedTag<F, 4>());
        case 4:
            return func(hn::CappedTag<F, 8>());
        default:
            return func(hn::ScalableTag<F>());
        }
    }

    /**
     * generate RFFT pre/post-processing twiddle factors
     * @tparam F
     * @param cfft_order
     * @param w
     */
    template <typename F>
    inline void generate_rfft_pre_post_w(const size_t cfft_order, hwy::AlignedFreeUniquePtr<F[]>& w) {
        const size_t lanes = dispatch_rfft_tag<F>(cfft_order, [](auto d) HWY_ATTR {
            return hn::Lanes(d);
        });
        const size_t cfft_size = static_cast<size_t>(1) << cfft_order;
        const size_t rfft_size = cfft_size << 1;
        const size_t num_elements = cfft_size / 2;
        if (num_elements == 0) {
            return;
        }
        const size_t num_blocks = (num_elements + lanes - 1) / lanes;
        const size_t w_size = num_blocks * lanes * 2;
        w = common::allocate_aligned<F>(w_size);

        const auto write = [&](const size_t index, const twiddle::Pair<F> p) {
            const size_t i = index - 1;
            // map into alternating real and imaginary vectors; lanes is a power of two
            const size_t offset = i + (i & (size_t{0} - lanes));
            w[offset] = p.c;
            w[offset + lanes] = p.s;
        };
        const twiddle::SplitTable roots(rfft_size, num_elements / 2, std::is_same_v<F, float>);
        for (size_t k = 0; k <= num_elements / 2; ++k) {
            const auto a = roots.octant<F>(k);
            if (k != 0) {
                write(k, twiddle::rfft_weights(a));
            }
            if (k != num_elements - k) {
                write(num_elements - k, twiddle::rfft_weights(decltype(a){a.s, a.c}));
            }
        }
        for (size_t k = num_elements + 1; k <= num_blocks * lanes; ++k) {
            write(k, {F{0}, F{0.5}});
        }
    }
}

HWY_AFTER_NAMESPACE();

#endif
