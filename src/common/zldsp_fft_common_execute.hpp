#if defined(ZLDSP_FFT_COMMON_EXECUTE_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef ZLDSP_FFT_COMMON_EXECUTE_HPP_
#undef ZLDSP_FFT_COMMON_EXECUTE_HPP_
#else
#define ZLDSP_FFT_COMMON_EXECUTE_HPP_
#endif

#include <hwy/highway.h>

#include "zldsp_fft_common_hybrid.hpp"
#include "zldsp_fft_common_stockham.hpp"

HWY_BEFORE_NAMESPACE();

namespace zldsp::fft::HWY_NAMESPACE::common {
    /**
     * execute CFFT
     * @tparam is_forward
     * @tparam F
     * @tparam InPtr
     * @tparam OutPtr
     * @param state
     * @param in
     * @param out
     * @param scratch aligned scratch of at least state.scratch_size elements (may be null when state.scratch_size == 0)
     */
    template <bool is_forward, typename F, typename InPtr, typename OutPtr>
    HWY_INLINE void execute_cfft(const CFFTState<F>& state, InPtr in, OutPtr out, F* scratch) noexcept {
        if (state.num_macro_stages == 0) {
            execute_stockham_cfft<is_forward>(state, in, out, scratch);
            return;
        }
        execute_hybrid_macro<is_forward>(state, in, scratch);
        dispatch_hybrid_tail<is_forward>(state, out, scratch);
    }
}

HWY_AFTER_NAMESPACE();

#endif
