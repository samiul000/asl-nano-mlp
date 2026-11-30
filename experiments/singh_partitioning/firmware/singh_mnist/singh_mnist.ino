/*
 * Singh replication: 16-12-12-10 MNIST model, executed as four layer-wise
 * submodels. Build-time knobs:
 *
 *   -DPRECISION=0|1|2    fp32 / int16 / int8 weights and biases (flash)
 *   -DSTAGE_RAM=0|1      read weights from flash per MAC, or load the active
 *                        layer into SRAM as fp32 once per layer
 *   -DBATCH=1|2|3        images per request
 *
 * Wire format (host -> board), binary:
 *   0xAA 0x55 <BATCH> <BATCH*16 float32 LE> <sum of payload bytes mod 256>
 * Board -> host, text:
 *   {label_0,label_1,label_2,infer_us,t1_ticks,layer0_us,...,layer3_us,
 *    peak_stack,free_ram,heap_peak}
 * Unused label slots are -1.
 *
 * Inference timing starts after the checksum byte is accepted and ends after
 * the argmax, so serial reception is excluded. t1_ticks are 0.5 us Timer1 ticks.
 */

#include <Arduino.h>
#include "timer1.h"
#include "stackpaint.h"
#include "model_config.h"

#ifndef BATCH
#define BATCH 1
#endif
#ifndef PRECISION
#define PRECISION 0
#endif
#ifndef STAGE_RAM
#define STAGE_RAM 0
#endif

#include "layer_engine.h"

#if PRECISION == 0
#include "model_fp32.h"
#elif PRECISION == 1
#include "model_int16.h"
#elif PRECISION == 2
#include "model_int8.h"
#else
#error "PRECISION must be 0, 1 or 2"
#endif

#define PAYLOAD_BYTES (BATCH * NN_IN * 4)

union {
    uint8_t b[PAYLOAD_BYTES];
    float f[BATCH * NN_IN];
} inp;

uint8_t rxState = 0, rxCount = 0, rxSum = 0;
uint16_t rxGot = 0;
bool frameReady = false;

uint8_t labels[BATCH];
uint16_t peakStack = 0, freeRam = 0, heapPeak = 0;

uint16_t heap_peak() {
    extern uint16_t __heap_start, *__brkval;
    if (__brkval == 0) return 0;
    return (uint16_t)__brkval - (uint16_t)&__heap_start;
}

void poll_rx() {
    while (Serial.available()) {
        uint8_t c = Serial.read();
        switch (rxState) {
            case 0: if (c == 0xAA) rxState = 1; break;
            case 1: rxState = (c == 0x55) ? 2 : 0; break;
            case 2:
                rxCount = c; rxGot = 0; rxSum = 0;
                rxState = (c == BATCH) ? 3 : 0;
                break;
            case 3:
                inp.b[rxGot++] = c;
                rxSum += c;
                if (rxGot == PAYLOAD_BYTES) rxState = 4;
                break;
            case 4:
                if (c == rxSum) frameReady = true;
                rxState = 0;
                break;
        }
    }
}

void setup() {
    Serial.begin(115200);
    paint_stack();
    Serial.print(F("{boot,batch="));
    Serial.print(BATCH);
    Serial.print(F(",precision="));
    Serial.print(PRECISION);
    Serial.print(F(",stage_ram="));
    Serial.print(STAGE_RAM);
    Serial.println(F("}"));
}

void loop() {
    poll_rx();
    if (!frameReady) return;
    frameReady = false;

    unsigned long t0 = micros();
    t1_begin();
    infer_batch(inp.f, NULL, labels);
    uint32_t t1 = t1_end();
    unsigned long us = micros() - t0;

    peakStack = measure_stack();
    freeRam = free_ram();
    heapPeak = heap_peak();

    Serial.print('{');
    for (uint8_t b = 0; b < BATCH; b++) {
        Serial.print(labels[b]);
        Serial.print(',');
    }
    for (uint8_t b = BATCH; b < 3; b++) Serial.print(F("-1,"));
    Serial.print(us);
    Serial.print(',');
    Serial.print(t1);
    Serial.print(',');
    for (uint8_t l = 0; l < NLAYERS; l++) {
        Serial.print(layer_us[l]);
        Serial.print(',');
    }
    Serial.print(peakStack);
    Serial.print(',');
    Serial.print(freeRam);
    Serial.print(',');
    Serial.print(heapPeak);
    Serial.println('}');
}
