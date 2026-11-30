/*
 * Singh partitioning applied to the deployed 42-32-16-5 ASL model.
 *
 * Build knobs:
 *   -DPRECISION=0|1|2   fp32 / int16 / int8
 *   -DPERLAYER=0|1      per-neuron scales (weights as shipped) or one
 *                       symmetric scale per layer (Singh's assumption)
 *   -DSTAGE_RAM=0|1     flash-resident weights, or stage the active layer in SRAM
 *
 * Text protocol matches the int16 reference: <v1,...,v42,cs>, cs = sum % 100.
 * Response:
 *   {sign,conf,infer_us,l0_us,l1_us,l2_us,sm_us,peak_stack,free_ram,t1_infer,t1_sm}
 * Inference = three dense layers + softmax; l0..l2 include the RAM staging cost
 * of that layer. t1 values are 0.5 us Timer1 ticks.
 */

#include <Arduino.h>
#include "timer1.h"
#include "stackpaint.h"
#include "model_config.h"

#define BATCH 1
#ifndef PRECISION
#define PRECISION 0
#endif
#ifndef PERLAYER
#define PERLAYER 0
#endif
#ifndef STAGE_RAM
#define STAGE_RAM 0
#endif

#include "layer_engine.h"

#if PRECISION == 0
#include "model_fp32.h"
#elif PRECISION == 1
#if PERLAYER
#include "model_int16_perlayer.h"
#else
#include "model_int16.h"
#endif
#elif PRECISION == 2
#if PERLAYER
#include "model_int8_perlayer.h"
#else
#include "model_int8.h"
#endif
#else
#error "PRECISION must be 0, 1 or 2"
#endif

#define PKT_BUF 240
#define PKT_TIMEOUT_MS 500

char pktBuf[PKT_BUF];
uint8_t pktIdx = 0;
unsigned long pktStart = 0;
bool pktReady = false;

float in[NN_IN];
float logits[NN_OUT];
uint8_t label = 0;
float conf = 0.0f;
uint32_t t1_infer = 0, t1_sm = 0;
unsigned long inferUs = 0, smUs = 0;
uint16_t peakStack = 0, freeRam = 0;

void softmax_argmax() {
    float mx = logits[0];
    for (uint8_t i = 1; i < NN_OUT; i++) if (logits[i] > mx) mx = logits[i];
    float sum = 0.0f;
    for (uint8_t i = 0; i < NN_OUT; i++) {
        logits[i] = exp(logits[i] - mx);
        sum += logits[i];
    }
    uint8_t best = 0;
    for (uint8_t i = 0; i < NN_OUT; i++) {
        logits[i] /= sum;
        if (logits[i] > logits[best]) best = i;
    }
    label = best;
    conf = logits[best] * 100.0f;
}

void parse_packet() {
    char *start = strchr(pktBuf, '<');
    char *end = strchr(pktBuf, '>');
    if (!start || !end || end <= start) return;
    start++;
    char *csSep = strrchr(start, ',');
    if (!csSep || csSep == start) return;
    int csVal = atoi(csSep + 1);
    *csSep = '\0';

    int idx = 0;
    long sum = 0;
    char *tok = start;
    while (tok && idx < NN_IN) {
        char *next = strchr(tok, ',');
        if (next) *next = '\0';
        long v = atol(tok);
        sum += v;
        if (v < 0) v = 0;
        if (v > 1000) v = 1000;
        in[idx++] = (float)v;
        tok = next ? next + 1 : NULL;
    }
    if (idx != NN_IN || (sum % 100) != csVal) return;

    unsigned long t0 = micros();
    t1_begin();
    infer_batch(in, logits, &label);
    t1_infer = t1_end();

    unsigned long t1 = micros();
    t1_begin();
    softmax_argmax();
    t1_sm = t1_end();
    smUs = micros() - t1;
    inferUs = micros() - t0;

    peakStack = measure_stack();
    freeRam = free_ram();

    Serial.print('{');
    Serial.print((char)('A' + label));
    Serial.print(',');
    Serial.print(conf, 1);
    Serial.print(',');
    Serial.print(inferUs);
    Serial.print(',');
    for (uint8_t i = 0; i < NLAYERS; i++) {
        Serial.print(layer_us[i]);
        Serial.print(',');
    }
    Serial.print(smUs);
    Serial.print(',');
    Serial.print(peakStack);
    Serial.print(',');
    Serial.print(freeRam);
    Serial.print(',');
    Serial.print(t1_infer + t1_sm);
    Serial.print(',');
    Serial.print(t1_sm);
    Serial.println('}');
}

void serial_recv() {
    while (Serial.available()) {
        char c = Serial.read();
        if (c == '<') { pktIdx = 0; pktStart = millis(); }
        if (pktIdx < PKT_BUF - 1) { pktBuf[pktIdx++] = c; pktBuf[pktIdx] = '\0'; }
        if (c == '>' || c == '\n') {
            if (strchr(pktBuf, '>')) pktReady = true;
        }
    }
    if (pktIdx > 0 && millis() - pktStart > PKT_TIMEOUT_MS) {
        pktIdx = 0;
        pktBuf[0] = '\0';
    }
}

void setup() {
    Serial.begin(115200);
    paint_stack();
    Serial.println(F("{boot}"));
}

void loop() {
    serial_recv();
    if (!pktReady) return;
    pktReady = false;
    parse_packet();
    pktIdx = 0;
    pktBuf[0] = '\0';
}
