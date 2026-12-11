# zldsp::fft

`zldsp::fft` is a header-only C++ Fast Fourier Transform (FFT) library built with [Google Highway](https://github.com/google/highway).

If you want to develop `zldsp::fft`, please refer to [zldsp_fft_develop](https://github.com/ZL-Audio/zldsp_fft_develop).

## Key Features

- Header-Only: This library does not require any CMake target or external binary (for static dispatch).
- Cross-Platform SIMD: This library supports fixed-width 128-bit and 256-bit SIMD targets (e.g., SSE2/SSE4/AVX2/NEON).
- Flexible Data Layouts: This library supports AoS/SoA for complex numbers.

## Requirements

1. C++ Standard: C++20 or higher
2. Google Highway: You must include and link Google Highway in your project. The headers in this library expect the following includes to be resolvable:
```cpp
#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>
```

## Usage

`zldsp::fft` is a C++20 header-only library built on Google Highway (`hwy`), supporting fixed-width 128-bit and 256-bit SIMD targets on **Clang** (`clang++`, `AppleClang`, `clang-cl`), **GCC**, and **MSVC**. It offers two orthogonal choices:

- **Scratch ownership**:
  - `CFFT<F>` / `RFFT<F>`: Own their scratch buffer; one instance transforms on one thread at a time.
  - `CFFTPlan<F>` / `RFFTPlan<F>`: Read-only plans with `const` transform methods and caller-provided scratch; shareable across threads with the same layouts and bit-identical results.
- **SIMD dispatch**:
  - **Static dispatch**: Compile for a single fixed SIMD target with direct calls.
  - **Dynamic dispatch**: Compile multiple SIMD targets in one wrapper translation unit via `<hwy/foreach_target.h>` and select the backend at plan creation (recommended for **GCC** and **Clang**).

> [!IMPORTANT]
> Twiddle initialization relies on scoped pragmas to preserve intermediate IEEE 754 rounding. On **Clang**, do not use plain `-ffp-contract=fast` (or `-ffast-math` / `/fp:fast` without override), which can fuse operations in the LLVM backend despite local pragmas; use `-ffp-contract=fast-honor-pragmas` (or `/clang:-ffp-contract=fast-honor-pragmas` on `clang-cl`) instead. See [`tools/twiddle/README.md`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/tools/twiddle/README.md#compiler-settings) for details.

### Static Dispatch

Include [`zldsp_fft_cfft.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_cfft.hpp) / [`zldsp_fft_rfft.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_rfft.hpp), define `HWY_COMPILE_ONLY_STATIC`, and select the target ISA with compiler flags:

```cmake
target_compile_definitions(my_static_target PRIVATE HWY_COMPILE_ONLY_STATIC)
```

| SIMD Target | GCC / Clang                       | MSVC             |
| ----------- | --------------------------------- | ---------------- |
| SSE2        | `-march=x86-64`                   | no flag required |
| SSE4        | `-march=x86-64-v2 -maes -mpclmul` | not supported    |
| AVX2        | `-march=x86-64-v3 -maes -mpclmul` | `/arch:AVX2`     |
| NEON        | `-march=armv8-a+simd`             | `/arch:armv8.0`  |

```cpp
#include <hwy/aligned_allocator.h>
#include "zldsp_fft_rfft.hpp"

// Scratch-owning single-thread API
zldsp::fft::RFFT<float> rfft(order);
rfft.forward(input, output);

// Shared read-only plan with caller-provided scratch
const zldsp::fft::RFFTPlan<float> plan(order);
hwy::AlignedVector<float> scratch(plan.get_scratch_size());
plan.forward(input, output, scratch);
```

See [`static_dispatch_caller.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/static_dispatch_caller.cpp) for complete examples of `CFFT`, `RFFT`, `CFFTPlan`, and `RFFTPlan`.

### Dynamic Dispatch

Re-include [`zldsp_fft_cfft-inl.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_cfft-inl.hpp) and [`zldsp_fft_rfft-inl.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/zldsp_fft/zldsp_fft_rfft-inl.hpp) with `<hwy/foreach_target.h>` in a wrapper translation unit to instantiate `zldsp::fft::HWY_NAMESPACE::CFFT<F>` / `RFFT<F>` (and/or `CFFTPlan<F>` / `RFFTPlan<F>`) per target, then select the target at creation via `HWY_DYNAMIC_DISPATCH`.

Because `zldsp::fft` only supports 128-bit and 256-bit fixed-width SIMD, define `HWY_DISABLED_TARGETS` to disable unsupported targets (such as AVX-512 or SVE) and compile for your oldest supported baseline (e.g., `-march=x86-64` for SSE2):

```cmake
target_compile_definitions(my_dynamic_target PRIVATE "HWY_DISABLED_TARGETS=~(HWY_SSE2|HWY_AVX2)")
```

```cpp
#include <hwy/aligned_allocator.h>
#include "dynamic_dispatch_wrapper.hpp"

// Scratch-owning single-thread API
auto cfft = zldsp_fft_example::prepare_cfft<float>(order);
cfft->forward(input, output);

// Shared read-only plan with caller-provided scratch
const auto plan = zldsp_fft_example::prepare_cfft_plan<float>(order);
hwy::AlignedVector<float> scratch(plan->get_scratch_size());
plan->forward(input, output, scratch);
```

See [`dynamic_dispatch_wrapper.hpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_wrapper.hpp), [`dynamic_dispatch_wrapper.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_wrapper.cpp), and [`dynamic_dispatch_caller.cpp`](https://github.com/ZL-Audio/zldsp_fft_develop/blob/main/examples/dynamic_dispatch_caller.cpp) for complete wrappers covering both scratch-owning transforms and shared plans.

> [!IMPORTANT]
> MSVC **may** cause **severe performance degradation** when the dispatch target is AVX2 and the baseline is SSE2. Benchmark throughput before using MSVC dynamic dispatch, or use `clang-cl` instead.

### Shared Plans and Scratch Requirements

`CFFTPlan` and `RFFTPlan` share twiddle and stage tables safely across concurrent `const` calls as long as each transform uses its own scratch and writable output buffers:

- **Size**: `get_scratch_size()` returns the minimum number of `F` elements and can depend on the SIMD target and runtime cache sizes. Pass an empty span when `get_scratch_size()` is `0`.
- **Alignment**: `hwy::AlignedVector<F>` satisfies alignment automatically. For custom or stack storage, align the buffer to `Plan::kScratchAlignment` bytes (or `plan->get_scratch_alignment()` in the dynamic interface) whenever the scratch size is nonzero.
- **Disjointness**: The entire scratch span must be disjoint from input, output, and any convolution spectrum (separate slices of one allocation are valid). In-place transforms may share input and output under the same scratch rule.
- **Per-worker slab**: Align the slab base to `alignment` bytes and pad each worker's byte stride to `((bytes + alignment - 1) / alignment) * alignment`, where `bytes = get_scratch_size() * sizeof(F)`. Each worker passes a span of `get_scratch_size()` elements at its offset.
- **Debug checks**: Debug builds validate scratch size and alignment via assertions.

## License

zldsp::fft is licensed under Apache-2.0 license, as found in the [LICENSE.md](LICENSE.md) file.

## Reference:

- Van Loan, Charles. Computational frameworks for the fast Fourier transform. Society for Industrial and Applied Mathematics, 1992.
- [Notes on FFTs: for implementers](https://fgiesen.wordpress.com/2023/03/19/notes-on-ffts-for-implementers/)
- [OTFFT documentation](http://wwwa.pikara.ne.jp/okojisan/otfft-en/stockham1.html)
- [FFTL](https://github.com/JuliaMath/FFTL.jl)
