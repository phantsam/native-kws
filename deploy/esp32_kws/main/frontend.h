// 40-band log-mel, matching kws/data.py's LogMel (torchaudio MelSpectrogram defaults):
// 16 kHz, n_fft 512, periodic Hann 480 centred in 512, hop 160, reflect padding, power 2,
// HTK mel 0-8000 Hz, no norm, log(x + 1e-6). 16000 samples in, 40 x 101 mel-major out.
// Plain C++ so scripts/test_frontend.py can compile it on the PC and compare with torchaudio.
#pragma once
#include <cmath>

namespace frontend {
constexpr int SR = 16000, N = 512, WIN = 480, HOP = 160, MELS = 40, FRAMES = 101, BINS = N / 2 + 1;

static float s_win[N], s_cos[N / 2], s_sin[N / 2], s_re[N], s_im[N];
static int s_rev[N], s_start[MELS], s_len[MELS], s_off[MELS];
static float s_w[2 * BINS];  // each FFT bin belongs to at most two triangles

inline void init()
{
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < N; i++) s_win[i] = 0;
    for (int i = 0; i < WIN; i++) s_win[i + (N - WIN) / 2] = (float)(0.5 - 0.5 * cos(2 * pi * i / WIN));
    for (int i = 0; i < N / 2; i++) {
        s_cos[i] = (float)cos(2 * pi * i / N);
        s_sin[i] = (float)-sin(2 * pi * i / N);
    }
    for (int i = 0; i < N; i++) {
        int r = 0;
        for (int b = 0; b < 9; b++) r |= ((i >> b) & 1) << (8 - b);
        s_rev[i] = r;
    }
    double pts[MELS + 2], top = 2595.0 * log10(1.0 + 8000.0 / 700.0);
    for (int m = 0; m < MELS + 2; m++) pts[m] = 700.0 * (pow(10.0, top * m / (MELS + 1) / 2595.0) - 1.0);
    int n = 0;
    for (int m = 0; m < MELS; m++) {
        s_start[m] = 0; s_len[m] = 0; s_off[m] = n;
        for (int k = 0; k < BINS; k++) {
            double f = 8000.0 * k / (BINS - 1);
            double up = (f - pts[m]) / (pts[m + 1] - pts[m]), dn = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
            double w = up < dn ? up : dn;
            if (w > 0) {
                if (!s_len[m]) s_start[m] = k;
                s_w[n++] = (float)w;
                s_len[m]++;
            }
        }
    }
}

inline void fft()
{
    for (int len = 2; len <= N; len <<= 1) {
        int half = len / 2, step = N / len;
        for (int i = 0; i < N; i += len)
            for (int j = 0; j < half; j++) {
                float c = s_cos[j * step], s = s_sin[j * step];
                int a = i + j, b = a + half;
                float r = s_re[b] * c - s_im[b] * s, q = s_re[b] * s + s_im[b] * c;
                s_re[b] = s_re[a] - r; s_im[b] = s_im[a] - q;
                s_re[a] += r; s_im[a] += q;
            }
    }
}

inline void compute(const float *x, float *out)
{
    for (int t = 0; t < FRAMES; t++) {
        for (int i = 0; i < N; i++) {
            int p = t * HOP - N / 2 + i;
            if (p < 0) p = -p;
            if (p >= SR) p = 2 * (SR - 1) - p;
            s_re[s_rev[i]] = x[p] * s_win[i];
            s_im[i] = 0;
        }
        fft();
        for (int m = 0; m < MELS; m++) {
            float e = 0;
            const float *w = s_w + s_off[m];
            for (int k = 0; k < s_len[m]; k++) {
                int b = s_start[m] + k;
                e += w[k] * (s_re[b] * s_re[b] + s_im[b] * s_im[b]);
            }
            out[m * FRAMES + t] = logf(e + 1e-6f);
        }
    }
}
}  // namespace frontend
