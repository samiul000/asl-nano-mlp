/*
 * LogNNet on the 42-feature ASL task, adapted from Izotov et al.
 * (github.com/izotov93/LogNNet_Arduino, pinned in THIRD_PARTY.md).
 *
 * Variants (-DLOGNNET_VARIANT=0..3):
 *   L0 faithful: per-neuron recomputation of the generated reservoir weights
 *   L1 restructured: one sine per input, reservoir grown across neurons
 *   L2 sine table: L1 with A*sin(i/S*pi/B) read from PROGMEM
 *   L3 stored reservoir: int16 W1 matrix + single symmetric scale, int32 MAC
 *
 * Input mapping (documented, primary): byte = round(feature * 255 / 1000).
 * Serial protocol matches the int16 reference:
 *   in :  <v1,...,v42,cs>  cs = sum % 100
 *   out:  {sign,conf,infer_us,l0_us,l1_us,l2_us,sm_us,peak_stack,free_ram,
 *          t1_infer,t1_l0,t1_l1,t1_l2}
 *   l0 = hidden/reservoir stage, l1 = normalisation, l2 = output layer.
 *   There is no softmax stage in LogNNet (per-class sigmoid + argmax), so sm_us=0.
 */

#include <Arduino.h>
#include "timer1.h"
#include "stackpaint.h"

#ifndef LOGNNET_VARIANT
#define LOGNNET_VARIANT 0
#endif
#ifndef LOGNNET_P_SEL
#define LOGNNET_P_SEL 20
#endif

#if LOGNNET_P_SEL == 10
#include "lognnet_P10.h"
#elif LOGNNET_P_SEL == 20
#include "lognnet_P20.h"
#elif LOGNNET_P_SEL == 30
#include "lognnet_P30.h"
#else
#error "LOGNNET_P_SEL must be 10, 20 or 30"
#endif

#include "lognnet_sine.h"

#define S LOGNNET_S
#define P LOGNNET_P
#define M LOGNNET_M
#define PI_F 3.14159265358979323846f

#ifndef PKT_BUF
#define PKT_BUF 240
#endif
#define PKT_TIMEOUT_MS 500

uint8_t Y[S + 1];
float   Sh[P + 1];
float   Sout[M];

unsigned long t_hidden = 0, t_norm = 0, t_out = 0, t_sm = 0;
uint32_t t1_hidden = 0, t1_norm = 0, t1_out = 0;
unsigned long inferUs = 0;

char pktBuf[PKT_BUF];
uint8_t pktIdx = 0;
unsigned long pktStart = 0;
bool pktReady = false;

char lastSign = '?';
float lastConf = 0;
unsigned long frameCount = 0, fpsStart = 0;
float fps = 0;
uint16_t freeRam = 0, peakStack = 0;

// ---------------------------------------------------------------- stages
void stage_hidden() {
#if LOGNNET_VARIANT == 3
    for (int j = 1; j <= P; j++) {
        int32_t acc = 0;
        for (int i = 0; i <= S; i++)
            acc += (int32_t)Y[i] * (int16_t)pgm_read_word(&LOGNNET_W1Q[i * P + (j - 1)]);
        Sh[j] = (float)acc * LOGNNET_W1_SCALE / 255.0f;
    }
    Sh[0] = 1.0f;
#elif LOGNNET_VARIANT == 2
    Sh[0] = 1.0f;
    for (int j = 1; j <= P; j++) Sh[j] = 0.0f;
    for (int i = 0; i <= S; i++) {
        float w = pgm_read_float(&LOGNNET_SINE[i]);
        float c = (float)Y[i] / 255.0f;
        Sh[1] += c * w;
        for (int j = 2; j <= P; j++) {
            w = 1.0f - LOGNNET_R * w * w;
            Sh[j] += c * w;
        }
    }
#elif LOGNNET_VARIANT == 1
    Sh[0] = 1.0f;
    for (int j = 1; j <= P; j++) Sh[j] = 0.0f;
    for (int i = 0; i <= S; i++) {
        float w = LOGNNET_A * sin((float)i / (float)S * PI_F / LOGNNET_B);
        float c = (float)Y[i] / 255.0f;
        Sh[1] += c * w;
        for (int j = 2; j <= P; j++) {
            w = 1.0f - LOGNNET_R * w * w;
            Sh[j] += c * w;
        }
    }
#else
    Sh[0] = 1.0f;
    for (int j = 1; j <= P; j++) {
        float s = 0.0f;
        for (int i = 0; i <= S; i++) {
            float w = LOGNNET_A * sin((float)i / (float)S * PI_F / LOGNNET_B);
            for (int k = 2; k <= j; k++)
                w = 1.0f - LOGNNET_R * w * w;
            s += (float)Y[i] / 255.0f * w;
        }
        Sh[j] = s;
    }
#endif
}

void stage_norm() {
    for (int j = 1; j <= P; j++) {
        // pgm_read_dword returns uint32_t; cast through int32_t so negatives
        // keep their sign instead of becoming ~4.29e9.
        float lo   = (float)(int32_t)pgm_read_dword(&LOGNNET_MINH[j - 1]) / 100.0f;
        float hi   = (float)(int32_t)pgm_read_dword(&LOGNNET_MAXH[j - 1]) / 100.0f;
        float mean = (float)(int32_t)pgm_read_dword(&LOGNNET_MEANH[j - 1]) / 10000.0f;
        Sh[j] = ((Sh[j] - lo) / (hi - lo)) - 0.5f - mean;
    }
}

void stage_out() {
    for (int j = 0; j < M; j++) {
        float acc = 0.0f;
        for (int i = 0; i <= P; i++)
            acc += Sh[i] * (float)(int32_t)pgm_read_dword(&LOGNNET_W2[i][j]) / 100.0f;
        Sout[j] = 1.0f / (1.0f + exp(-acc));
    }
}

char infer() {
    unsigned long t0 = micros();
    t1_begin(); stage_hidden(); t_hidden = micros() - t0; t1_hidden = t1_end();
    unsigned long t1 = micros();
    t1_begin(); stage_norm(); t_norm = micros() - t1; t1_norm = t1_end();
    unsigned long t2 = micros();
    t1_begin(); stage_out(); t_out = micros() - t2; t1_out = t1_end();
    inferUs = micros() - t0;
    t_sm = 0;

    int best = 0;
    for (int j = 1; j < M; j++) if (Sout[j] > Sout[best]) best = j;
    lastConf = Sout[best] * 100.0f;
    return 'A' + best;
}

// ---------------------------------------------------------------- serial
bool parse_packet() {
    char *start = strchr(pktBuf, '<');
    char *end = strchr(pktBuf, '>');
    if (!start || !end || end <= start) return false;
    start++;
    if (end - start < 3) return false;

    char *csSep = strrchr(start, ',');
    if (!csSep || csSep == start) return false;
    int csVal = atoi(csSep + 1);
    *csSep = '\0';

    int idx = 0;
    long sum = 0;
    char *tok = start;
    while (tok && idx < S) {
        char *next = strchr(tok, ',');
        if (next) *next = '\0';
        long v = atol(tok);
        sum += v;
        if (v < 0) v = 0;
        if (v > 1000) v = 1000;
        Y[idx + 1] = (uint8_t)((v * 255L + 500L) / 1000L);
        idx++;
        tok = next ? next + 1 : NULL;
    }
    if (idx != S) return false;
    Y[0] = 255;
    return (sum % 100) == csVal;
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
    fpsStart = millis();
    Serial.println("{boot}");
}

void loop() {
    serial_recv();
    if (!pktReady) return;
    pktReady = false;

    if (parse_packet()) {
        lastSign = infer();
        frameCount++;
        peakStack = measure_stack();
        unsigned long now = millis();
        if (now - fpsStart >= 1000) {
            fps = (float)frameCount * 1000.0f / (now - fpsStart);
            frameCount = 0;
            fpsStart = now;
            freeRam = free_ram();
        }
        uint32_t t1_infer = t1_hidden + t1_norm + t1_out;
        Serial.print('{');
        Serial.print(lastSign);   Serial.print(',');
        Serial.print(lastConf, 1); Serial.print(',');
        Serial.print(inferUs);    Serial.print(',');
        Serial.print(t_hidden);   Serial.print(',');
        Serial.print(t_norm);     Serial.print(',');
        Serial.print(t_out);      Serial.print(',');
        Serial.print(t_sm);       Serial.print(',');
        Serial.print(peakStack);  Serial.print(',');
        Serial.print(freeRam);    Serial.print(',');
        Serial.print(t1_infer);   Serial.print(',');
        Serial.print(t1_hidden);  Serial.print(',');
        Serial.print(t1_norm);    Serial.print(',');
        Serial.print(t1_out);
        Serial.println('}');
    }
    pktIdx = 0;
    pktBuf[0] = '\0';
}
