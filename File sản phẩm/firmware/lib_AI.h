#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include "parameter.h"

#define INPUT_LEN 200
#define INPUT_CH 2
#define KERNEL_SIZE 5
#define CONV1_OUT 8
#define CONV2_OUT 8
#define POOL_SIZE 2
#define POOL1_LEN (INPUT_LEN/POOL_SIZE)
#define POOL2_LEN (POOL1_LEN/POOL_SIZE)
#define FLATTEN_SIZE (POOL2_LEN * CONV2_OUT)  // expecting 400
#define DENSE1_UNITS 16
#define OUTPUT_UNITS 3
#define EPSILON 1e-5f

static inline float relu_f(float x) { return x > 0.0f ? x : 0.0f; }

// ===================== CONFIG =====================
#define FS        150.0f
#define LOWCUT    0.007f
#define HIGHCUT   10.0f
#define N_SECTIONS 4   // b?c 4 => 2 biquad
// ==================================================

// SOS coefficients (t? scipy.signal.butter(..., output='sos'))
// B?n nn dng Python in ra b?ng: print(sos.tolist()) r?i copy vo y

// ====== H? S? SOS T? PYTHON ======
static const float sos[N_SECTIONS][6] = {
    {0.0011749869f, 0.0023499738f, 0.0011749869f, 1.0f, -1.3281189f, 0.45377612f},
    {1.0f,          2.0f,          1.0f,          1.0f, -1.5810401f, 0.73065746f},
    {1.0f,         -2.0f,          1.0f,          1.0f, -1.9999458f, 0.9999458f},
    {1.0f,         -2.0f,          1.0f,          1.0f, -1.9999776f, 0.9999776f}
};

// ====== �p d?ng SOS 1 chi?u ======
void sos_filter_forward(const float *input, float *output, int length)
{
    float z[N_SECTIONS][2] = {0};

    for (int n = 0; n < length; n++) {
        float y = input[n];
        for (int i = 0; i < N_SECTIONS; i++) {
            float b0 = sos[i][0];
            float b1 = sos[i][1];
            float b2 = sos[i][2];
            float a1 = sos[i][4];
            float a2 = sos[i][5];

            float tmp = y - a1 * z[i][0] - a2 * z[i][1];
            y = b0 * tmp + b1 * z[i][0] + b2 * z[i][1];

            z[i][1] = z[i][0];
            z[i][0] = tmp;
        }
        output[n] = y;
    }
}

// ====== Phi�n b?n t��ng ���ng sosfiltfilt ======
void sosfiltfilt(const float *input, float *output, int length)
{
    float temp[length];

    // Forward
    sos_filter_forward(input, temp, length);

    // Reverse (l?c ng�?c)
    float reversed[length];
    for (int i = 0; i < length; i++)
        reversed[i] = temp[length - 1 - i];

    float reversed_filtered[length];
    sos_filter_forward(reversed, reversed_filtered, length);

    // Reverse l?i l?n n?a �? ��ng th? t?
    for (int i = 0; i < length; i++)
        output[i] = reversed_filtered[length - 1 - i];

    // Lo?i b? DC offset (t��ng ���ng filtered -= mean)
    float mean = 0.0f;
    for (int i = 0; i < length; i++)
        mean += output[i];
    mean /= length;

    for (int i = 0; i < length; i++)
        output[i] -= mean;
}

void softmax(float *x, int n) {
    float maxv = x[0];
    for (int i=1;i<n;i++) if (x[i] > maxv) maxv = x[i];
    float s = 0.0f;
    for (int i=0;i<n;i++) { x[i] = expf(x[i] - maxv); s += x[i]; }
    for (int i=0;i<n;i++) x[i] /= s + 1e-12f;
}

int ktt=0;
/* Conv1D: padding='same', stride=1 */
void conv1d_forward(const float input[INPUT_LEN][INPUT_CH],
                    float output[INPUT_LEN][CONV1_OUT],
                    const float kernel[KERNEL_SIZE][INPUT_CH][CONV1_OUT],
                    const float bias[CONV1_OUT]) {
    int pad = KERNEL_SIZE / 2;
    for (int f=0; f<CONV1_OUT; f++) {
        for (int i=0; i<INPUT_LEN; i++) {
            float sum = bias[f];
            for (int k=0; k<KERNEL_SIZE; k++) {
                int idx = i + k - pad;
                if (idx < 0 || idx >= INPUT_LEN) continue;
                for (int c=0; c<INPUT_CH; c++) {
                    sum += input[idx][c] * kernel[k][c][f];
                }
            }
            output[i][f] = sum;
        }
    }
}

void preprocess_signal(const float *arr, float X_proc[][2], int n)
{
    float mean = 0.0f, std = 0.0f;

    // ===== T�nh mean =====
    for (int i = 0; i < n; i++)
        mean += arr[i];
    mean /= n;

    // ===== T�nh std =====
    for (int i = 0; i < n; i++)
        std += (arr[i] - mean) * (arr[i] - mean);
    std = sqrtf(std / n);

    // Tr�nh chia cho 0
    if (std < 1e-8f)
        std = 1e-8f;

    // ===== T?o d? li?u chu?n h�a v� �?o h�m =====
    for (int i = 0; i < n; i++) {
        float norm = (arr[i] - mean) / std;  // chu?n h�a
        float diff;
        if (i == 0)
            diff = 0.0f;                     // diff[0] = 0 ho?c arr[1] - arr[0]
        else
            diff = norm - (arr[i - 1] - mean) / std;

        X_proc[i][0] = norm;  // k�nh 1: t�n hi?u chu?n h�a
        X_proc[i][1] = diff;  // k�nh 2: �?o h�m
    }
}

/* BatchNorm: y = gamma * (x - mean) / sqrt(var + eps) + beta */
void batchnorm_forward(float data[][CONV1_OUT], int length,
                       const float gamma[], const float beta[],
                       const float mean[], const float var[], int channels) {
    for (int i=0;i<length;i++) {
        for (int c=0;c<channels;c++) {
            float x = data[i][c];
            float norm = (x - mean[c]) / sqrtf(var[c] + EPSILON);
            data[i][c] = gamma[c] * norm + beta[c];
        }
    }
}

/* Apply ReLU inplace */
void relu_inplace(float data[][CONV1_OUT], int length, int channels) {
    for (int i=0;i<length;i++)
        for (int c=0;c<channels;c++)
            data[i][c] = relu_f(data[i][c]);
}

/* MaxPool1D with pool size 2 and stride 2 */
void maxpool1d_forward(const float in[][CONV1_OUT], int in_len,
                       float out[][CONV1_OUT], int pool_size) {
    int out_len = in_len / pool_size;
    for (int f=0; f<CONV1_OUT; f++) {
        for (int i=0;i<out_len;i++) {
            float m = in[i*pool_size][f];
            for (int k=1;k<pool_size;k++) {
                float v = in[i*pool_size + k][f];
                if (v > m) m = v;
            }
            out[i][f] = m;
        }
    }
}

/* Dense: out[o] = bias[o] + sum_i weight[o][i] * in[i] */
void dense_forward(const float *in, float *out, int in_size, int out_size, const float weight[][400], const float bias[]) {
    for (int o=0;o<out_size;o++) {
        float s = bias[o];
        for (int i=0;i<in_size;i++) s += weight[o][i] * in[i];
        out[o] = s;
    }
}

void dense_forward1(const float *in, float *out, int in_size, int out_size, const float weight[][16], const float bias[]) {
    for (int o=0;o<out_size;o++) {
        float s = bias[o];
        for (int i=0;i<in_size;i++) s += weight[o][i] * in[i];
        out[o] = s;
    }
}
/* Adaptive threshold stateful (EMA). We update mean & std incrementally. */
typedef struct {
    float mean_ema;
    float std_ema;
    float alpha;
    float k;
} AdaptiveState;

void adaptive_init(AdaptiveState *st) {
    st->mean_ema = 0.0f;
    st->std_ema = 1.0f;
    st->alpha = 0.0008f;
    st->k = 2.5f;
}

/* Given new diff_mean value, compute thresholds */
void adaptive_update(AdaptiveState *st, float diff_val, float *th_pos, float *th_neg) {
    st->mean_ema = (1.0f - st->alpha) * st->mean_ema + st->alpha * diff_val;
    st->std_ema  = (1.0f - st->alpha) * st->std_ema  + st->alpha * fabsf(diff_val - st->mean_ema);
    *th_pos = st->mean_ema + st->k * st->std_ema;
    *th_neg = -st->mean_ema - st->k * st->std_ema;
}

/* Forward pass for one window */
void model_forward(const float input[INPUT_LEN][INPUT_CH], float out_probs[OUTPUT_UNITS]) {
    static float conv1_out[INPUT_LEN][CONV1_OUT];
    static float conv1_bn[INPUT_LEN][CONV1_OUT];
    static float pool1_out[POOL1_LEN][CONV1_OUT];

    static float conv2_out[POOL1_LEN][CONV2_OUT];
    static float conv2_bn[POOL1_LEN][CONV2_OUT];
    static float pool2_out[POOL2_LEN][CONV2_OUT];

    /* conv1 */
    conv1d_forward(input, conv1_out, conv1_kernel, conv1_bias);
    /* batchnorm1 */
    for (int i=0;i<INPUT_LEN;i++) for (int c=0;c<CONV1_OUT;c++) conv1_bn[i][c] = conv1_out[i][c];
    relu_inplace(conv1_bn, INPUT_LEN, CONV1_OUT);
    batchnorm_forward(conv1_bn, INPUT_LEN, bn1_gamma, bn1_beta, bn1_mean, bn1_var, CONV1_OUT);
    maxpool1d_forward(conv1_bn, INPUT_LEN, pool1_out, POOL_SIZE);

    /* conv2 (input length = POOL1_LEN) */
    // conv2 expects INPUT len = POOL1_LEN and input channels = CONV1_OUT
    // We'll adapt conv1d_forward by temporarily casting types (conv2_kernel declared with K x CONV1_OUT x CONV2_OUT)
    {
        for (int f=0; f<CONV2_OUT; f++) {
            for (int i=0; i<POOL1_LEN; i++) {
                float sum = conv2_bias[f];
                int pad = KERNEL_SIZE / 2;
                for (int k=0; k<KERNEL_SIZE; k++) {
                    int idx = i + k - pad;
                    if (idx < 0 || idx >= POOL1_LEN) continue;
                    for (int c=0; c<CONV1_OUT; c++) {
                        sum += pool1_out[idx][c] * conv2_kernel[k][c][f];
                    }
                }
                conv2_out[i][f] = sum;
            }
        }
    }
    /* batchnorm2, relu, pool2 */
    for (int i=0;i<POOL1_LEN;i++) for (int c=0;c<CONV2_OUT;c++) conv2_bn[i][c] = conv2_out[i][c];
    relu_inplace(conv2_bn, POOL1_LEN, CONV2_OUT);
    batchnorm_forward(conv2_bn, POOL1_LEN, bn2_gamma, bn2_beta, bn2_mean, bn2_var, CONV2_OUT);
    maxpool1d_forward(conv2_bn, POOL1_LEN, pool2_out, POOL_SIZE);

    /* flatten */
    static float flat[FLATTEN_SIZE];
    int idx = 0;
    for (int i=0;i<POOL2_LEN;i++) for (int c=0;c<CONV2_OUT;c++) flat[idx++] = pool2_out[i][c];

    /* dense1 */
    static float d1_out[DENSE1_UNITS];
    dense_forward(flat, d1_out, FLATTEN_SIZE, DENSE1_UNITS, dense1_weight, dense1_bias);
    for (int i=0;i<DENSE1_UNITS;i++) d1_out[i] = relu_f(d1_out[i]);

    /* dense2 */
    dense_forward1(d1_out, out_probs, DENSE1_UNITS, OUTPUT_UNITS, dense2_weight, dense2_bias);
    softmax(out_probs, OUTPUT_UNITS);
}

int forward(float arr[INPUT_LEN]) {
    float input[INPUT_LEN][INPUT_CH];
    float filtered[INPUT_LEN];
    int label; // Label vẫn là số nguyên (0, 1, hoặc 2)
    sosfiltfilt(arr, filtered, INPUT_LEN);
    preprocess_signal(arr, input, INPUT_LEN);
    float probs[OUTPUT_UNITS];
    model_forward(input, probs);

    /* compute diff_mean for window (mean of channel 1) */
    float diff_mean = 0.0f;
    for (int i=0;i<INPUT_LEN;i++) diff_mean += input[i][1];
    diff_mean /= INPUT_LEN;

    /* adaptive threshold check */
    static AdaptiveState ast;
    adaptive_init(&ast); /* in real streaming scenario, keep ast persistent across windows */
    float th_pos, th_neg;
    adaptive_update(&ast, diff_mean, &th_pos, &th_neg);

    /* decide final label with threshold override */
    float maxp = probs[0];
    int pred = 0;
    for (int i=1;i<OUTPUT_UNITS;i++) {
        if (probs[i] > maxp) { maxp = probs[i]; pred = i; }
    }

    float threshold_prob = 0.6f;
    if (maxp < threshold_prob) {
        if (diff_mean > th_pos) pred = 2;  /* rising */
        else if (diff_mean < th_neg) pred = 1; /* falling */
        else pred = 0;
    }
    return pred;
}

