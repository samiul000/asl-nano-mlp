#pragma once
/*
 * Thin layer-wise partition runner for the Singh replication.
 *
 * The pinned NeuralNetworks library (92ae611) cannot host four one-layer
 * submodels with four different activation functions: ACTIVATION__PER_LAYER is
 * indexed from layer 0 in every NeuralNetwork object, so four separate objects
 * would all read activations[0]. It also applies one global quantisation range,
 * not per-layer scales. Both limitations are documented in REPORT.md; this
 * engine implements only the missing pieces (per-layer staging + per-layer
 * scale) and keeps the layer maths identical.
 *
 * Required before including: NN_IN, NN_OUT, NLAYERS, MAX_WIDTH,
 * MAX_LAYER_WEIGHTS, BATCH, PRECISION (0 fp32, 1 int16, 2 int8),
 * STAGE_RAM (0 flash-resident, 1 load the active layer into SRAM as fp32).
 */
#include <Arduino.h>

#define ACT_ELU 0
#define ACT_SIGMOID 1
#define ACT_RELU 2
#define ACT_LINEAR 3

struct LayerDesc {
    uint16_t nin;
    uint16_t nout;
    uint8_t  act;
    const void *w;
    const void *b;
    const float *scale;   // PROGMEM, per-output weight scale (NULL for fp32)
    const float *bscale;  // PROGMEM, per-output bias scale; NULL = bias stored as float
    uint8_t bshared;      // 1 = one bias for the whole layer (Singh), 0 = per-neuron
};

extern const LayerDesc LAYERS[NLAYERS];

static inline float act_apply(uint8_t a, float z) {
    if (a == ACT_ELU) return z > 0.0f ? z : (exp(z) - 1.0f);
    if (a == ACT_SIGMOID) return 1.0f / (1.0f + exp(-z));
    if (a == ACT_RELU) return z > 0.0f ? z : 0.0f;
    return z;
}

static inline float wval(const LayerDesc &L, uint16_t idx, uint16_t o) {
#if PRECISION == 0
    return pgm_read_float((const float *)L.w + idx);
#elif PRECISION == 1
    return (float)(int16_t)pgm_read_word((const int16_t *)L.w + idx)
           * pgm_read_float(&L.scale[o]);
#else
    return (float)(int8_t)pgm_read_byte((const int8_t *)L.w + idx)
           * pgm_read_float(&L.scale[o]);
#endif
}

static inline float bval(const LayerDesc &L, uint16_t o) {
    uint16_t bi = L.bshared ? 0 : o;
    if (!L.bscale) return pgm_read_float((const float *)L.b + bi);
#if PRECISION == 0
    return pgm_read_float((const float *)L.b + bi);
#elif PRECISION == 1
    return (float)(int16_t)pgm_read_word((const int16_t *)L.b + bi)
           * pgm_read_float(&L.bscale[bi]);
#else
    return (float)(int8_t)pgm_read_byte((const int8_t *)L.b + bi)
           * pgm_read_float(&L.bscale[bi]);
#endif
}

#if STAGE_RAM
static float wram[MAX_LAYER_WEIGHTS];
static float bram[MAX_WIDTH];

static void stage_layer(const LayerDesc &L) {
    for (uint16_t o = 0; o < L.nout; o++) {
        bram[o] = bval(L, o);
        for (uint16_t i = 0; i < L.nin; i++)
            wram[(uint16_t)o * L.nin + i] = wval(L, (uint16_t)o * L.nin + i, o);
    }
}
#endif

static float actbuf[2][BATCH][MAX_WIDTH];
static unsigned long layer_us[NLAYERS];

// in: BATCH*NN_IN floats. labels: BATCH. probs may be NULL.
void infer_batch(const float *in, float *probs, uint8_t *labels) {
    for (uint8_t b = 0; b < BATCH; b++)
        for (uint8_t i = 0; i < NN_IN; i++)
            actbuf[0][b][i] = in[(uint16_t)b * NN_IN + i];

    uint8_t src = 0;
    for (uint8_t l = 0; l < NLAYERS; l++) {
        const LayerDesc &L = LAYERS[l];
        unsigned long t0 = micros();
#if STAGE_RAM
        stage_layer(L);
#endif
        for (uint8_t b = 0; b < BATCH; b++) {
            for (uint16_t o = 0; o < L.nout; o++) {
                float acc = bval(L, o);
#if STAGE_RAM
                for (uint16_t i = 0; i < L.nin; i++)
                    acc += actbuf[src][b][i] * wram[(uint16_t)o * L.nin + i];
#else
                for (uint16_t i = 0; i < L.nin; i++)
                    acc += actbuf[src][b][i] * wval(L, (uint16_t)o * L.nin + i, o);
#endif
                actbuf[1 - src][b][o] = act_apply(L.act, acc);
            }
        }
        src = 1 - src;
        layer_us[l] = micros() - t0;
    }

    for (uint8_t b = 0; b < BATCH; b++) {
        float best = actbuf[src][b][0];
        uint8_t bi = 0;
        for (uint8_t o = 1; o < NN_OUT; o++) {
            if (actbuf[src][b][o] > best) { best = actbuf[src][b][o]; bi = o; }
        }
        labels[b] = bi;
        if (probs)
            for (uint8_t o = 0; o < NN_OUT; o++)
                probs[(uint16_t)b * NN_OUT + o] = actbuf[src][b][o];
    }
}
