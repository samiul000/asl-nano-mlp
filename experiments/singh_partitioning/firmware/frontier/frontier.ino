/*
 * Singh feasibility frontier: how many weights can a single staged layer hold in
 * SRAM on the ATmega328P?
 *
 * Build with:
 *   -DMAXW=N          number of weights in the synthetic layer
 *   -DSTAGE_BITS=32   FP32 RAM copy (Singh's RAM mode)
 *   -DSTAGE_BITS=16   int16 RAM copy with one scale (conventional staging)
 *   -DSTAGE_BITS=8    int8 RAM copy with one scale
 *
 * The board replies to any serial byte with the checksum of a dense layer so a
 * flashed build can be confirmed to return the right number, not just to link.
 */
#include <Arduino.h>
#include "stackpaint.h"

#ifndef MAXW
#define MAXW 128
#endif
#ifndef STAGE_BITS
#define STAGE_BITS 32
#endif

#if STAGE_BITS == 32
float wbuf[MAXW];
#elif STAGE_BITS == 16
int16_t wbuf[MAXW];
#else
int8_t wbuf[MAXW];
#endif

float in[42];
volatile float sink;
const float WSCALE = 0.001f;

void setup() {
    Serial.begin(115200);
    paint_stack();
    for (uint8_t i = 0; i < 42; i++) in[i] = (float)(i * 17 % 101) - 50.0f;
    for (uint16_t i = 0; i < MAXW; i++) {
        float v = (float)((int16_t)(i * 37u) - 1000) * WSCALE;
#if STAGE_BITS == 32
        wbuf[i] = v;
#elif STAGE_BITS == 16
        wbuf[i] = (int16_t)round(v / WSCALE);
#else
        wbuf[i] = (int8_t)constrain((long)round(v / (WSCALE * 16.0f)), -127, 127);
#endif
    }
    Serial.print(F("{boot,maxw="));
    Serial.print(MAXW);
    Serial.print(F(",stage_bits="));
    Serial.print(STAGE_BITS);
    Serial.print(F(",free="));
    Serial.print(free_ram());
    Serial.println(F("}"));
}

float weight_at(uint16_t i) {
#if STAGE_BITS == 32
    return wbuf[i];
#elif STAGE_BITS == 16
    return (float)wbuf[i] * WSCALE;
#else
    return (float)wbuf[i] * (WSCALE * 16.0f);
#endif
}

void loop() {
    if (!Serial.available()) return;
    while (Serial.available()) Serial.read();
    float acc = 0.0f;
    for (uint16_t i = 0; i < MAXW; i++) acc += weight_at(i) * in[i % 42];
    sink = acc;
    Serial.print(F("{selftest,maxw="));
    Serial.print(MAXW);
    Serial.print(F(",stage_bits="));
    Serial.print(STAGE_BITS);
    Serial.print(F(",checksum="));
    Serial.print(acc, 4);
    Serial.print(F(",free="));
    Serial.print(free_ram());
    Serial.print(F(",peak_stack="));
    Serial.println(measure_stack());
}
