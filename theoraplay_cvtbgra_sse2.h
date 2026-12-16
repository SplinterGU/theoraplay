/**
 * Cambio de BennuGD sobre TheoraPlay (marcado como version alterada, ver LICENSE.txt):
 * conversion YCbCr 4:2:0 -> BGRA con SSE2. Da byte a byte lo mismo que ConvertVideoFrame420ToBGRA
 * (theoraplay_cvtrgb.h); en PS4 la conversion en C era casi la mitad del tiempo de decodificar.
 *
 * Con y = Y - 16, pb = Cb - 128, pr = Cr - 128, la version en C hace (>> aritmetico):
 *   yf = (y * 149) >> 7 = y + ((y * 21) >> 7)
 *   rf = (pr * 204) >> 7,  bf = (pb * 258) >> 7 = 2 * pb + ((2 * pb) >> 7),  gf = (104 * pr + 50 * pb) >> 7
 * y todos los productos intermedios caben en 16 bits.
 */

#include <emmintrin.h>

static unsigned char *ConvertVideoFrame420ToBGRA_SSE2(const THEORAPLAY_Allocator *allocator, const th_info *tinfo, const th_ycbcr_buffer ycbcr)
{
    const int w = tinfo->pic_width;
    const int h = tinfo->pic_height;
    const int halfw = w / 2;
    const int ystride = ycbcr[0].stride;
    const int cstride = ycbcr[1].stride;
    unsigned char *pixels = (unsigned char *) allocator->allocate(allocator, w * h * 4);
    const unsigned char *py, *pcb, *pcr;
    unsigned char *dst, *dst2;
    int posy;

    if (!pixels)
        return NULL;

    py = ycbcr[0].data + (tinfo->pic_x & ~1) + ystride * (tinfo->pic_y & ~1);
    pcb = ycbcr[1].data + (tinfo->pic_x / 2) + cstride * (tinfo->pic_y / 2);
    pcr = ycbcr[2].data + (tinfo->pic_x / 2) + cstride * (tinfo->pic_y / 2);
    dst = pixels;
    dst2 = pixels + w * 4;

    for (posy = 0; posy < h; posy += 2)
    {
        int x = 0;   /* indice de croma; 2 * x en luma */

        for (; x + 8 <= halfw; x += 8)
        {
            const __m128i zero = _mm_setzero_si128();
            const __m128i c128 = _mm_set1_epi16(128);
            const __m128i pb = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *) (pcb + x)), zero), c128);
            const __m128i pr = _mm_sub_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *) (pcr + x)), zero), c128);
            const __m128i pb2 = _mm_add_epi16(pb, pb);
            const __m128i rf = _mm_srai_epi16(_mm_mullo_epi16(pr, _mm_set1_epi16(204)), 7);
            const __m128i bf = _mm_add_epi16(pb2, _mm_srai_epi16(pb2, 7));
            const __m128i gf = _mm_srai_epi16(_mm_add_epi16(_mm_mullo_epi16(pr, _mm_set1_epi16(104)),
                                                            _mm_mullo_epi16(pb, _mm_set1_epi16(50))), 7);
            /* cada croma vale para dos pixeles en horizontal */
            const __m128i rlo = _mm_unpacklo_epi16(rf, rf), rhi = _mm_unpackhi_epi16(rf, rf);
            const __m128i glo = _mm_unpacklo_epi16(gf, gf), ghi = _mm_unpackhi_epi16(gf, gf);
            const __m128i blo = _mm_unpacklo_epi16(bf, bf), bhi = _mm_unpackhi_epi16(bf, bf);
            int row;

            for (row = 0; row < 2; row++)
            {
                const __m128i yy = _mm_loadu_si128((const __m128i *) (py + row * ystride + 2 * x));
                __m128i lo = _mm_sub_epi16(_mm_unpacklo_epi8(yy, zero), _mm_set1_epi16(16));
                __m128i hi = _mm_sub_epi16(_mm_unpackhi_epi8(yy, zero), _mm_set1_epi16(16));
                __m128i r, g, b, bg, ra;
                __m128i *out = (__m128i *) ((row ? dst2 : dst) + 8 * x);

                lo = _mm_add_epi16(lo, _mm_srai_epi16(_mm_mullo_epi16(lo, _mm_set1_epi16(21)), 7));
                hi = _mm_add_epi16(hi, _mm_srai_epi16(_mm_mullo_epi16(hi, _mm_set1_epi16(21)), 7));
                r = _mm_packus_epi16(_mm_add_epi16(lo, rlo), _mm_add_epi16(hi, rhi));   /* satura a 0..255 */
                g = _mm_packus_epi16(_mm_sub_epi16(lo, glo), _mm_sub_epi16(hi, ghi));
                b = _mm_packus_epi16(_mm_add_epi16(lo, blo), _mm_add_epi16(hi, bhi));

                bg = _mm_unpacklo_epi8(b, g);
                ra = _mm_unpacklo_epi8(r, _mm_set1_epi8(-1));
                _mm_storeu_si128(out, _mm_unpacklo_epi16(bg, ra));
                _mm_storeu_si128(out + 1, _mm_unpackhi_epi16(bg, ra));
                bg = _mm_unpackhi_epi8(b, g);
                ra = _mm_unpackhi_epi8(r, _mm_set1_epi8(-1));
                _mm_storeu_si128(out + 2, _mm_unpacklo_epi16(bg, ra));
                _mm_storeu_si128(out + 3, _mm_unpackhi_epi16(bg, ra));
            }
        }

        for (; x < halfw; x++)   /* resto, en C */
        {
            const int pb = pcb[x] - 128;
            const int pr = pcr[x] - 128;
            const int bf = (pb * 258) >> 7;
            const int rf = (pr * 204) >> 7;
            const int gf = (104 * pr + 50 * pb) >> 7;
            int k;

            for (k = 0; k < 4; k++)
            {
                const int col = 2 * x + (k & 1);
                const int y = ((py[(k / 2) * ystride + col] - 16) * 149) >> 7;
                unsigned char *out = ((k / 2) ? dst2 : dst) + 4 * col;
                const int b = y + bf, g = y - gf, r = y + rf;
                out[0] = (unsigned char) ((b < 0) ? 0 : (b > 255) ? 255 : b);
                out[1] = (unsigned char) ((g < 0) ? 0 : (g > 255) ? 255 : g);
                out[2] = (unsigned char) ((r < 0) ? 0 : (r > 255) ? 255 : r);
                out[3] = 0xFF;
            }
        }

        dst += w * 8;
        dst2 += w * 8;
        py += ystride * 2;
        pcb += cstride;
        pcr += cstride;
    }

    return pixels;
}
