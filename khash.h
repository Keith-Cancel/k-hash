/*
MIT License

Copyright (c) 2021 Keith-Cancel

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the “Software”), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef KEITHS_HASH_H
#define KEITHS_HASH_H

#include <stddef.h>
#include <stdint.h>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

#define ROTR32(x,n) ((((uint32_t)(x)) >> ((n) & 31U)) | (((uint32_t)(x)) << ((-(unsigned)(n)) & 31U)))
#define ROTR64(x,n) ((((uint64_t)(x)) >> ((n) & 63U)) | (((uint64_t)(x)) << ((-(unsigned)(n)) & 63U)))

// Just initialize with the fractional part of sqrt(2)
#define khash64(input) khash64_fn(input, 0x6a09e667f3bcc908ULL)
#define khash32(input) khash32_fn(input, 0x6a09e667U, 0xf3bcc908U)

static inline uint64_t khash64_fn(uint64_t input, uint64_t func) {
    uint64_t h = func;
    h ^= input - 7;
    h ^= ROTR64(h, 31);
    h -= ROTR64(h, 11);
    h -= ROTR64(h, 17);

    h ^= input - 13;
    h ^= ROTR64(h, 23);
    h += ROTR64(h, 31);
    h -= ROTR64(h, 13);

    h ^= input - 2;
    h -= ROTR64(h, 19);
    h += ROTR64(h, 5);
    h -= ROTR64(h, 31);
    return h;
}

static inline uint32_t khash32_fn(uint32_t input, uint32_t func1, uint32_t func2) {
	uint32_t h = input;
	h  = ROTR32(h, 16);
	h ^= func2;
	h -= 5;
	h  = ROTR32(h, 17);
	h += func1;
	h  = ROTR32(h, 1);

	h += ROTR32(h, 27);
	h ^= ROTR32(h, 3);
	h -= ROTR32(h, 17);
	h -= ROTR32(h, 27);

	h ^= input - 107;
	h -= ROTR32(h, 11);
	h ^= ROTR32(h, 7);
	h -= ROTR32(h, 5);
    return h;
}

#if defined(__AVX512F__)
static inline __m512i khash64_avx512_vec(__m512i x, __m512i vfunc) {
    __m512i h = _mm512_xor_si512(vfunc, _mm512_sub_epi64(x, _mm512_set1_epi64(7)));
    h = _mm512_xor_si512(h, _mm512_ror_epi64(h, 31));
    h = _mm512_sub_epi64(h, _mm512_ror_epi64(h, 11));
    h = _mm512_sub_epi64(h, _mm512_ror_epi64(h, 17));

    h = _mm512_xor_si512(h, _mm512_sub_epi64(x, _mm512_set1_epi64(13)));
    h = _mm512_xor_si512(h, _mm512_ror_epi64(h, 23));
    h = _mm512_add_epi64(h, _mm512_ror_epi64(h, 31));
    h = _mm512_sub_epi64(h, _mm512_ror_epi64(h, 13));

    h = _mm512_xor_si512(h, _mm512_sub_epi64(x, _mm512_set1_epi64(2)));
    h = _mm512_sub_epi64(h, _mm512_ror_epi64(h, 19));
    h = _mm512_add_epi64(h, _mm512_ror_epi64(h, 5));
    h = _mm512_sub_epi64(h, _mm512_ror_epi64(h, 31));
    return h;
}

static inline __m512i khash32_avx512_vec(__m512i x, __m512i vfunc1, __m512i vfunc2) {
    __m512i h = _mm512_ror_epi32(x, 16);
    h = _mm512_xor_si512(h, vfunc2);
    h = _mm512_sub_epi32(h, _mm512_set1_epi32(5));
    h = _mm512_ror_epi32(h, 17);
    h = _mm512_add_epi32(h, vfunc1);
    h = _mm512_ror_epi32(h, 1);

    h = _mm512_add_epi32(h, _mm512_ror_epi32(h, 27));
    h = _mm512_xor_si512(h, _mm512_ror_epi32(h, 3));
    h = _mm512_sub_epi32(h, _mm512_ror_epi32(h, 17));
    h = _mm512_sub_epi32(h, _mm512_ror_epi32(h, 27));

    h = _mm512_xor_si512(h, _mm512_sub_epi32(x, _mm512_set1_epi32(107)));
    h = _mm512_sub_epi32(h, _mm512_ror_epi32(h, 11));
    h = _mm512_xor_si512(h, _mm512_ror_epi32(h, 7));
    h = _mm512_sub_epi32(h, _mm512_ror_epi32(h, 5));
    return h;
}
#elif defined(__AVX2__)
#define KHASH_ROTR64_AVX2(v, n) \
    _mm256_or_si256(_mm256_srli_epi64((v), (n)), _mm256_slli_epi64((v), 64 - (n)))
#define KHASH_ROTR32_AVX2(v, n) \
    _mm256_or_si256(_mm256_srli_epi32((v), (n)), _mm256_slli_epi32((v), 32 - (n)))

static inline __m256i khash64_avx2_vec(__m256i x, __m256i vfunc) {
    __m256i h = _mm256_xor_si256(vfunc, _mm256_sub_epi64(x, _mm256_set1_epi64x(7)));
    h = _mm256_xor_si256(h, KHASH_ROTR64_AVX2(h, 31));
    h = _mm256_sub_epi64(h, KHASH_ROTR64_AVX2(h, 11));
    h = _mm256_sub_epi64(h, KHASH_ROTR64_AVX2(h, 17));

    h = _mm256_xor_si256(h, _mm256_sub_epi64(x, _mm256_set1_epi64x(13)));
    h = _mm256_xor_si256(h, KHASH_ROTR64_AVX2(h, 23));
    h = _mm256_add_epi64(h, KHASH_ROTR64_AVX2(h, 31));
    h = _mm256_sub_epi64(h, KHASH_ROTR64_AVX2(h, 13));

    h = _mm256_xor_si256(h, _mm256_sub_epi64(x, _mm256_set1_epi64x(2)));
    h = _mm256_sub_epi64(h, KHASH_ROTR64_AVX2(h, 19));
    h = _mm256_add_epi64(h, KHASH_ROTR64_AVX2(h, 5));
    h = _mm256_sub_epi64(h, KHASH_ROTR64_AVX2(h, 31));
    return h;
}

static inline __m256i khash32_avx2_vec(__m256i x, __m256i vfunc1, __m256i vfunc2) {
    __m256i h = KHASH_ROTR32_AVX2(x, 16);
    h = _mm256_xor_si256(h, vfunc2);
    h = _mm256_sub_epi32(h, _mm256_set1_epi32(5));
    h = KHASH_ROTR32_AVX2(h, 17);
    h = _mm256_add_epi32(h, vfunc1);
    h = KHASH_ROTR32_AVX2(h, 1);

    h = _mm256_add_epi32(h, KHASH_ROTR32_AVX2(h, 27));
    h = _mm256_xor_si256(h, KHASH_ROTR32_AVX2(h, 3));
    h = _mm256_sub_epi32(h, KHASH_ROTR32_AVX2(h, 17));
    h = _mm256_sub_epi32(h, KHASH_ROTR32_AVX2(h, 27));

    h = _mm256_xor_si256(h, _mm256_sub_epi32(x, _mm256_set1_epi32(107)));
    h = _mm256_sub_epi32(h, KHASH_ROTR32_AVX2(h, 11));
    h = _mm256_xor_si256(h, KHASH_ROTR32_AVX2(h, 7));
    h = _mm256_sub_epi32(h, KHASH_ROTR32_AVX2(h, 5));
    return h;
}
#undef KHASH_ROTR64_AVX2
#undef KHASH_ROTR32_AVX2
#elif defined(__SSE2__)
#define KHASH_ROTR64_SSE2(v, n) \
    _mm_or_si128(_mm_srli_epi64((v), (n)), _mm_slli_epi64((v), 64 - (n)))
#define KHASH_ROTR32_SSE2(v, n) \
    _mm_or_si128(_mm_srli_epi32((v), (n)), _mm_slli_epi32((v), 32 - (n)))

static inline __m128i khash64_sse2_vec(__m128i x, __m128i vfunc) {
    __m128i h = _mm_xor_si128(vfunc, _mm_sub_epi64(x, _mm_set1_epi64x(7)));
    h = _mm_xor_si128(h, KHASH_ROTR64_SSE2(h, 31));
    h = _mm_sub_epi64(h, KHASH_ROTR64_SSE2(h, 11));
    h = _mm_sub_epi64(h, KHASH_ROTR64_SSE2(h, 17));

    h = _mm_xor_si128(h, _mm_sub_epi64(x, _mm_set1_epi64x(13)));
    h = _mm_xor_si128(h, KHASH_ROTR64_SSE2(h, 23));
    h = _mm_add_epi64(h, KHASH_ROTR64_SSE2(h, 31));
    h = _mm_sub_epi64(h, KHASH_ROTR64_SSE2(h, 13));

    h = _mm_xor_si128(h, _mm_sub_epi64(x, _mm_set1_epi64x(2)));
    h = _mm_sub_epi64(h, KHASH_ROTR64_SSE2(h, 19));
    h = _mm_add_epi64(h, KHASH_ROTR64_SSE2(h, 5));
    h = _mm_sub_epi64(h, KHASH_ROTR64_SSE2(h, 31));
    return h;
}

static inline __m128i khash32_sse2_vec(__m128i x, __m128i vfunc1, __m128i vfunc2) {
    __m128i h = KHASH_ROTR32_SSE2(x, 16);
    h = _mm_xor_si128(h, vfunc2);
    h = _mm_sub_epi32(h, _mm_set1_epi32(5));
    h = KHASH_ROTR32_SSE2(h, 17);
    h = _mm_add_epi32(h, vfunc1);
    h = KHASH_ROTR32_SSE2(h, 1);

    h = _mm_add_epi32(h, KHASH_ROTR32_SSE2(h, 27));
    h = _mm_xor_si128(h, KHASH_ROTR32_SSE2(h, 3));
    h = _mm_sub_epi32(h, KHASH_ROTR32_SSE2(h, 17));
    h = _mm_sub_epi32(h, KHASH_ROTR32_SSE2(h, 27));

    h = _mm_xor_si128(h, _mm_sub_epi32(x, _mm_set1_epi32(107)));
    h = _mm_sub_epi32(h, KHASH_ROTR32_SSE2(h, 11));
    h = _mm_xor_si128(h, KHASH_ROTR32_SSE2(h, 7));
    h = _mm_sub_epi32(h, KHASH_ROTR32_SSE2(h, 5));
    return h;
}
#undef KHASH_ROTR64_SSE2
#undef KHASH_ROTR32_SSE2
#endif

static inline void khash64_fn_batch(const uint64_t *inputs, uint64_t *outputs,
                                    size_t count, uint64_t func) {
    size_t i = 0;
#if defined(__AVX512F__)
    __m512i vfunc = _mm512_set1_epi64((long long)func);
    for (; i + 16 <= count; i += 16) {
        __m512i x0 = _mm512_loadu_si512((const void *)(inputs + i));
        __m512i x1 = _mm512_loadu_si512((const void *)(inputs + i + 8));
        __m512i h0 = khash64_avx512_vec(x0, vfunc);
        __m512i h1 = khash64_avx512_vec(x1, vfunc);
        _mm512_storeu_si512((void *)(outputs + i), h0);
        _mm512_storeu_si512((void *)(outputs + i + 8), h1);
    }
    for (; i + 8 <= count; i += 8) {
        __m512i x0 = _mm512_loadu_si512((const void *)(inputs + i));
        _mm512_storeu_si512((void *)(outputs + i), khash64_avx512_vec(x0, vfunc));
    }
#elif defined(__AVX2__)
    __m256i vfunc = _mm256_set1_epi64x((long long)func);
    for (; i + 8 <= count; i += 8) {
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(inputs + i));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(inputs + i + 4));
        __m256i h0 = khash64_avx2_vec(x0, vfunc);
        __m256i h1 = khash64_avx2_vec(x1, vfunc);
        _mm256_storeu_si256((__m256i *)(outputs + i), h0);
        _mm256_storeu_si256((__m256i *)(outputs + i + 4), h1);
    }
    for (; i + 4 <= count; i += 4) {
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(inputs + i));
        _mm256_storeu_si256((__m256i *)(outputs + i), khash64_avx2_vec(x0, vfunc));
    }
#elif defined(__SSE2__)
    __m128i vfunc = _mm_set1_epi64x((long long)func);
    for (; i + 4 <= count; i += 4) {
        __m128i x0 = _mm_loadu_si128((const __m128i *)(inputs + i));
        __m128i x1 = _mm_loadu_si128((const __m128i *)(inputs + i + 2));
        __m128i h0 = khash64_sse2_vec(x0, vfunc);
        __m128i h1 = khash64_sse2_vec(x1, vfunc);
        _mm_storeu_si128((__m128i *)(outputs + i), h0);
        _mm_storeu_si128((__m128i *)(outputs + i + 2), h1);
    }
    for (; i + 2 <= count; i += 2) {
        __m128i x0 = _mm_loadu_si128((const __m128i *)(inputs + i));
        _mm_storeu_si128((__m128i *)(outputs + i), khash64_sse2_vec(x0, vfunc));
    }
#else
    for (; i + 4 <= count; i += 4) {
        uint64_t x0 = inputs[i];
        uint64_t x1 = inputs[i + 1];
        uint64_t x2 = inputs[i + 2];
        uint64_t x3 = inputs[i + 3];
        outputs[i] = khash64_fn(x0, func);
        outputs[i + 1] = khash64_fn(x1, func);
        outputs[i + 2] = khash64_fn(x2, func);
        outputs[i + 3] = khash64_fn(x3, func);
    }
#endif
    for (; i < count; i++) {
        outputs[i] = khash64_fn(inputs[i], func);
    }
}

static inline void khash64_batch(const uint64_t *inputs, uint64_t *outputs, size_t count) {
    khash64_fn_batch(inputs, outputs, count, 0x6a09e667f3bcc908ULL);
}

static inline void khash32_fn_batch(const uint32_t *inputs, uint32_t *outputs,
                                    size_t count, uint32_t func1, uint32_t func2) {
    size_t i = 0;
#if defined(__AVX512F__)
    __m512i vf1 = _mm512_set1_epi32((int)func1);
    __m512i vf2 = _mm512_set1_epi32((int)func2);
    for (; i + 32 <= count; i += 32) {
        __m512i x0 = _mm512_loadu_si512((const void *)(inputs + i));
        __m512i x1 = _mm512_loadu_si512((const void *)(inputs + i + 16));
        __m512i h0 = khash32_avx512_vec(x0, vf1, vf2);
        __m512i h1 = khash32_avx512_vec(x1, vf1, vf2);
        _mm512_storeu_si512((void *)(outputs + i), h0);
        _mm512_storeu_si512((void *)(outputs + i + 16), h1);
    }
    for (; i + 16 <= count; i += 16) {
        __m512i x0 = _mm512_loadu_si512((const void *)(inputs + i));
        _mm512_storeu_si512((void *)(outputs + i), khash32_avx512_vec(x0, vf1, vf2));
    }
#elif defined(__AVX2__)
    __m256i vf1 = _mm256_set1_epi32((int)func1);
    __m256i vf2 = _mm256_set1_epi32((int)func2);
    for (; i + 16 <= count; i += 16) {
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(inputs + i));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(inputs + i + 8));
        __m256i h0 = khash32_avx2_vec(x0, vf1, vf2);
        __m256i h1 = khash32_avx2_vec(x1, vf1, vf2);
        _mm256_storeu_si256((__m256i *)(outputs + i), h0);
        _mm256_storeu_si256((__m256i *)(outputs + i + 8), h1);
    }
    for (; i + 8 <= count; i += 8) {
        __m256i x0 = _mm256_loadu_si256((const __m256i *)(inputs + i));
        _mm256_storeu_si256((__m256i *)(outputs + i), khash32_avx2_vec(x0, vf1, vf2));
    }
#elif defined(__SSE2__)
    __m128i vf1 = _mm_set1_epi32((int)func1);
    __m128i vf2 = _mm_set1_epi32((int)func2);
    for (; i + 8 <= count; i += 8) {
        __m128i x0 = _mm_loadu_si128((const __m128i *)(inputs + i));
        __m128i x1 = _mm_loadu_si128((const __m128i *)(inputs + i + 4));
        __m128i h0 = khash32_sse2_vec(x0, vf1, vf2);
        __m128i h1 = khash32_sse2_vec(x1, vf1, vf2);
        _mm_storeu_si128((__m128i *)(outputs + i), h0);
        _mm_storeu_si128((__m128i *)(outputs + i + 4), h1);
    }
    for (; i + 4 <= count; i += 4) {
        __m128i x0 = _mm_loadu_si128((const __m128i *)(inputs + i));
        _mm_storeu_si128((__m128i *)(outputs + i), khash32_sse2_vec(x0, vf1, vf2));
    }
#else
    for (; i + 4 <= count; i += 4) {
        uint32_t x0 = inputs[i];
        uint32_t x1 = inputs[i + 1];
        uint32_t x2 = inputs[i + 2];
        uint32_t x3 = inputs[i + 3];
        outputs[i] = khash32_fn(x0, func1, func2);
        outputs[i + 1] = khash32_fn(x1, func1, func2);
        outputs[i + 2] = khash32_fn(x2, func1, func2);
        outputs[i + 3] = khash32_fn(x3, func1, func2);
    }
#endif
    for (; i < count; i++) {
        outputs[i] = khash32_fn(inputs[i], func1, func2);
    }
}

static inline void khash32_batch(const uint32_t *inputs, uint32_t *outputs, size_t count) {
    khash32_fn_batch(inputs, outputs, count, 0x6a09e667U, 0xf3bcc908U);
}

#endif