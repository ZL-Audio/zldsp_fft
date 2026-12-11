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
#include <numeric>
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

    enum class StageType {
        kRadix8FirstPass,
        kRadix4FirstPass,
        kRadix4Width4,
        kRadix4,
        kRadix4LastPass,
    };

    struct MacroTwiddleStage {
        size_t w_stride = 0;
        // use zero for dense SIMD-block tables, otherwise store
        // 6 * tile_width fine factors followed by six scalar factors per tile
        size_t tile_width = 0;
    };

    /**
     * get the SIMD-aligned macro twiddle tile width from the L1 data-cache budget
     * @tparam F
     * @return power-of-two tile width, capped at 256 butterfly positions
     */
    template <typename F>
    [[nodiscard]] inline size_t get_macro_twiddle_tile_width() {
        // budget a quarter of L1 for the fine factors
        const size_t max_tile_width = get_l1d_cache_size() / (24 * sizeof(F));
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
        std::vector<StageType> micro_stages;
        hwy::AlignedFreeUniquePtr<const F[]> micro_w;
        std::vector<size_t> micro_w_strides;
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
     * generate twiddle factors for order = 4 or order = 5
     * @tparam F
     * @param order
     * @param w
     */
    template <typename F>
    inline void generate_order_4_5_w(const size_t order, hwy::AlignedFreeUniquePtr<F[]>& w) {
        const size_t n = size_t{1} << order;
        const size_t width = n / 4;
        const size_t component_size = 3 * width;
        w = common::allocate_aligned<F>(2 * component_size);
        F* HWY_RESTRICT w_r = w.get();
        F* HWY_RESTRICT w_i = w.get() + component_size;

        twiddle::generate_radix4<F>(n, [&](const size_t m, const size_t k, const twiddle::Pair<F> p) {
            w_r[m * width + k] = p.c;
            w_i[m * width + k] = p.s;
        });
    }

    /**
     * generate dense radix-4 twiddle factors directly into SIMD blocks
     * @tparam F
     * @tparam lanes
     * @param width
     * @param w
     */
    template <typename F, size_t lanes>
    inline void generate_dense_radix4_w(const size_t width, F* const w) {
        twiddle::generate_radix4<F>(width << 2, [&](const size_t m, const size_t k, const twiddle::Pair<F> p) {
            const size_t offset = (k / lanes) * 6 * lanes + 2 * m * lanes + k % lanes;
            w[offset] = p.c;
            w[offset + lanes] = p.s;
        });
        // repeat small stages to fill SIMD lanes
        for (size_t k = width; k < lanes; ++k) {
            for (size_t m = 0; m < 3; ++m) {
                w[2 * m * lanes + k] = w[2 * m * lanes + (k & (width - 1))];
                w[(2 * m + 1) * lanes + k] = w[(2 * m + 1) * lanes + (k & (width - 1))];
            }
        }
    }

    /**
     * generate Stockham stage twiddle factors for order > 5
     * @tparam F
     * @param stages
     * @param w
     * @param w_strides
     */
    template <typename F>
    inline void generate_stockham_w(const std::vector<StageType>& stages, hwy::AlignedFreeUniquePtr<F[]>& w,
                                    std::vector<size_t>& w_strides) {
        static constexpr size_t lanes = hn::MaxLanes(hn::ScalableTag<F>());
        static constexpr size_t width4_size = std::max<size_t>(4, lanes);
        // calculate twiddle stride for each stage
        {
            size_t width = (stages[0] == StageType::kRadix4FirstPass) ? 4 : 8;
            for (size_t i = 1; i < stages.size(); ++i) {
                const auto stage = stages[i];
                if (stage == StageType::kRadix4Width4) {
                    w_strides[i] = 6 * width4_size;
                    width <<= 2;
                } else if (stage == StageType::kRadix4 || stage == StageType::kRadix4LastPass) {
                    const size_t num_blocks = std::max<size_t>(1, width / lanes);
                    w_strides[i] = num_blocks * 6 * lanes;
                    width <<= 2;
                }
            }
        }
        // allocate twiddle storage
        {
            const auto w_size = std::accumulate(w_strides.begin(), w_strides.end(), static_cast<size_t>(0));
            w = common::allocate_aligned<F>(w_size);
        }
        // calculate twiddle values
        {
            size_t offset = 0;
            size_t width = (stages[0] == StageType::kRadix4FirstPass) ? 4 : 8;
            for (size_t i = 1; i < stages.size(); ++i) {
                const auto stage = stages[i];
                if (stage == StageType::kRadix4Width4) {
                    generate_dense_radix4_w<F, width4_size>(width, w.get() + offset);
                    offset += w_strides[i];
                    width <<= 2;
                } else if (stage == StageType::kRadix4 || stage == StageType::kRadix4LastPass) {
                    generate_dense_radix4_w<F, lanes>(width, w.get() + offset);
                    offset += w_strides[i];
                    width <<= 2;
                }
            }
        }
    }

    /**
     * initialize twiddle factors for Stockham DIT CFFT
     * @tparam F
     * @param order
     * @param stages
     * @param w
     * @param w_strides
     * @return stride size
     */
    template <typename F>
    inline size_t init_stockham_cfft_state(const size_t order, std::vector<StageType>& stages,
                                           hwy::AlignedFreeUniquePtr<F[]>& w, std::vector<size_t>& w_strides) {
        if (order < 4) {
            return 0;
        } else if (order < 6) {
            common::generate_order_4_5_w(order, w);
            return 0;
        } else {
            const bool is_odd_order = (order % 2) != 0;
            if (is_odd_order) {
                stages.emplace_back(StageType::kRadix8FirstPass);
                for (size_t i = 3; i < order - 2; i += 2) {
                    stages.emplace_back(StageType::kRadix4);
                }
            } else {
                stages.emplace_back(StageType::kRadix4FirstPass);
                stages.emplace_back(StageType::kRadix4Width4);
                for (size_t i = 4; i < order - 2; i += 2) {
                    stages.emplace_back(StageType::kRadix4);
                }
            }
            stages.emplace_back(StageType::kRadix4LastPass);

            w_strides.resize(stages.size());
            w_strides[0] = 0;

            common::generate_stockham_w(stages, w, w_strides);

            return get_cfft_stride<F>(static_cast<size_t>(1) << order);
        }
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
                stage = {num_blocks * 6 * lanes, 0};
                if constexpr (vector_bytes == 32) {
                    if (order - 2 * i >= min_compact_order) {
                        const size_t stage_tile_width = std::min(tile_width, width);
                        const size_t coarse_scalars = 6 * (width / stage_tile_width);
                        // keep every subsequent stage aligned for SIMD loads
                        const size_t compact_stride = 6 * stage_tile_width +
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
                    generate_dense_radix4_w<F, lanes>(width, w.get() + offset);
                } else {
                    const size_t num_blocks = std::max<size_t>(1, stage.tile_width / lanes);
                    const twiddle::Stage<F> roots(sub_n, 3 * (stage.tile_width - 1));
                    for (size_t b = 0; b < num_blocks; ++b) {
                        for (size_t l = 0; l < lanes; ++l) {
                            const size_t index = (b * lanes + l) & (width - 1);
                            for (size_t m = 0; m < 3; ++m) {
                                const auto p = roots.forward(index * (m + 1));
                                w[offset + b * 6 * lanes + 2 * m * lanes + l] = p.c;
                                w[offset + b * 6 * lanes + (2 * m + 1) * lanes + l] = p.s;
                            }
                        }
                    }
                    F* coarse = w.get() + offset + 6 * stage.tile_width;
                    generate_dense_radix4_w<F, 1>(width / stage.tile_width, coarse);
                }
                offset += stage.w_stride;
            }
        }
        return get_cfft_stride<F>(static_cast<size_t>(1) << order);
    }

    /**
     * initialize radix-4 digit-reversal table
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
                index >>= 2;
                reversed_index = (reversed_index << 2) | digit;
            }
            radix4_digit_reversal[i] = reversed_index;
        }
    }

    /**
     * initialize twiddle factors and the scratch layout for CFFT
     * @tparam F
     * @param cfft_order
     * @param state
     */
    template <typename F>
    inline void init_cfft_state(const size_t cfft_order, CFFTState<F>& state) {
        hwy::AlignedFreeUniquePtr<F[]> micro_w;
        const auto [max_l1_order, hybrid_switch_order] = common::get_hybrid_order_thresholds<F>();
        if (cfft_order < hybrid_switch_order) {
            state.micro_order = cfft_order;
            state.num_macro_stages = 0;
            state.micro_stride = common::init_stockham_cfft_state(state.micro_order, state.micro_stages,
                                                                  micro_w, state.micro_w_strides);
            state.scratch_size = 4 * state.micro_stride;
        } else {
            if ((cfft_order - max_l1_order) % 2 != 0) {
                state.micro_order = max_l1_order - 1;
            } else {
                state.micro_order = max_l1_order;
            }
            state.num_macro_stages = (cfft_order - state.micro_order) / 2;

            state.micro_stride = common::init_stockham_cfft_state(state.micro_order, state.micro_stages,
                                                                  micro_w, state.micro_w_strides);

            hwy::AlignedFreeUniquePtr<F[]> macro_w;
            state.macro_stride = common::init_cooley_tukey_cfft_state(state.cfft_order, state.num_macro_stages,
                                                                      macro_w, state.macro_stages);
            state.macro_w = std::move(macro_w);
            state.num_micro_ffts = static_cast<size_t>(1) << (state.cfft_order - state.micro_order);
            const size_t micro_fft_size = static_cast<size_t>(1) << state.micro_order;
            const size_t transpose_tile_rows = std::min<size_t>(kHybridTransposeTileRows, state.num_micro_ffts);
            state.transpose_tile_stride =
                transpose_tile_rows * (micro_fft_size + get_transpose_padding<F>()) + get_cache_color_padding<F>();

            state.scratch_size =
                2 * state.macro_stride + 2 * state.transpose_tile_stride + 2 * state.micro_stride;

            common::init_radix4_digit_reversal(state.num_micro_ffts, state.num_macro_stages,
                                               state.radix4_digit_reversal);
        }
        state.micro_w = std::move(micro_w);
    }

    /**
     * generate RFFT pre/post-processing twiddle factors
     * @tparam F
     * @param cfft_order
     * @param w
     */
    template <typename F>
    inline void generate_rfft_pre_post_w(const size_t cfft_order, hwy::AlignedFreeUniquePtr<F[]>& w) {
        size_t lanes = hn::Lanes(hn::ScalableTag<F>());
        if (cfft_order == 0 || cfft_order == 1) {
            const auto d = hn::CappedTag<F, 1>();
            lanes = hn::Lanes(d);
        } else if (cfft_order == 2) {
            const auto d = hn::CappedTag<F, 2>();
            lanes = hn::Lanes(d);
        } else if (cfft_order == 3) {
            const auto d = hn::CappedTag<F, 4>();
            lanes = hn::Lanes(d);
        } else if (cfft_order == 4) {
            const auto d = hn::CappedTag<F, 8>();
            lanes = hn::Lanes(d);
        }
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
            // map into blocked real/imaginary storage; lanes is a power of two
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
