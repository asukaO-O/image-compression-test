/* Exhaustive fixed-size RGB SSE, rounded signed increments duplicated per channel.
   Windows x64, AVX2. Python partitions query rows across threads. */
#include <immintrin.h>
#include <stdint.h>
__declspec(dllexport)
void search(int n, int m, const int16_t *x, const int16_t *p, const int16_t *v, int32_t *out) {
    const __m256i zero=_mm256_setzero_si256(), hi=_mm256_set1_epi16(255);
    for(int i=0;i<n;i++) {
        int best=out[2*i], id=-1;
        for(int j=0;j<m;j++) {
            __m256i acc=zero;
            for(int k=0;k<3072;k+=16) {
                __m256i a=_mm256_loadu_si256((const __m256i*)(p+k));
                __m256i b=_mm256_loadu_si256((const __m256i*)(v+3072*j+k));
                __m256i c=_mm256_loadu_si256((const __m256i*)(x+k));
                __m256i y=_mm256_min_epi16(hi,_mm256_max_epi16(zero,_mm256_add_epi16(a,b)));
                __m256i d=_mm256_sub_epi16(y,c);
                acc=_mm256_add_epi32(acc,_mm256_madd_epi16(d,d));
            }
            int32_t lane[8], s=0;
            _mm256_storeu_si256((__m256i*)lane,acc);
            for(int k=0;k<8;k++) s+=lane[k];
            if(s<best) {best=s; id=j;}
        }
        out[2*i]=best; out[2*i+1]=id;
        x+=3072; p+=3072;
    }
}
