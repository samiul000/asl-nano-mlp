/*
 * Baseline C - block-buffered weight loading, ATmega328P ASL MLP.
 *
 * Same int16 model, same arithmetic, same serial protocol and timing boundary as
 * the direct-flash reference (experiments/firmware/sign_language_nano_timing).
 * The only change is the weight-access strategy: instead of reading every weight
 * from PROGMEM inside the multiply loop, a bounded block of BLOCK_K
 * output-neuron rows is copied from flash into an SRAM buffer with memcpy_P,
 * then the MAC runs against the SRAM copy. The copy time is inside the timed
 * region.
 *
 * Build with -DBLOCK_K=<1|2|4|8> (default 1).
 *
 *   in :  <v1,...,v42,cs>   cs = (sum of v1..v42) % 100
 *   out:  {sign,infer_us,total_us,l0_us,l1_us,l2_us,sm_us,conf,fps,free_ram,
 *          peak_stack,copy_us,block_k,alloc_bytes}
 *   total_us = prep_us + infer_us; the int16 input is parsed directly, so
 *   prep_us is 0. Stack paint high-water is measured every inference.
 */

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "model.h"

#define SCREEN_W 128
#define SCREEN_H 64
#define OLED_ADDR 0x3C

Adafruit_SSD1306 display(SCREEN_W, SCREEN_H, &Wire, -1);
bool hasOLED = false;

// ---- layer sizes ----
#define L0_IN  42
#define L0_OUT 32
#define L1_OUT 16
#define L2_OUT 5

// ---- block size: output-neuron rows buffered at once ----
#ifndef BLOCK_K
#define BLOCK_K 1
#endif
static int16_t wbuf[BLOCK_K * L0_IN];   // widest N_in is L0_IN (42)

// ---- serial protocol ----
#define PKT_BUF 240
#define PKT_TIMEOUT_MS 500
#define START_CHAR '<'
#define END_CHAR   '>'

// ---- inference buffers ----
int16_t  input[L0_IN];
int16_t  hidden1[L0_OUT];
int16_t  hidden2[L1_OUT];
float    output[L2_OUT];

// ---- per-layer timings + copy time ----
unsigned long t_l0 = 0, t_l1 = 0, t_l2 = 0, t_sm = 0, t_copy = 0;

// ---- serial state machine ----
char     pktBuf[PKT_BUF];
uint8_t  pktIdx = 0;
unsigned long pktStart = 0;
bool     pktReady = false;

// ---- stats ----
char     lastSign = '?';
float    lastConf = 0.0;
unsigned long lastInferUs = 0, lastTotalUs = 0;
unsigned long prepUs = 0;              // int16 input, parsed directly: empty
unsigned long frameCount = 0;
unsigned long fpsStart = 0;
float    fps = 0;
uint16_t freeRam = 0, peakStack = 0;

// ---- stack painting: fill [heap_top, SP) with sentinel at boot ----
void paint_stack() {
    extern uint16_t __heap_start, *__brkval;
    uint8_t marker;
    uint8_t *p = (__brkval == 0 ? (uint8_t*)&__heap_start : (uint8_t*)__brkval);
    uint8_t *top = (uint8_t*)&marker;
    while (p < top - 32) *p++ = 0xCD;   // 32 B guard for this frame
}
// deepest address overwritten since painting -> true peak bytes above heap
uint16_t measure_stack() {
    extern uint16_t __heap_start, *__brkval;
    uint8_t *p = (__brkval == 0 ? (uint8_t*)&__heap_start : (uint8_t*)__brkval);
    while (p < (uint8_t*)RAMEND && *p == 0xCD) p++;
    return (uint16_t)((uint8_t*)RAMEND - p);
}

float pgm_read_float_p(const void* addr) {
    float f;
    memcpy_P(&f, addr, sizeof(float));
    return f;
}

// Block-buffered fully connected layer.
// out_i16 (ReLU, int16) and out_f32 (linear, float) are mutually exclusive.
static void fc_forward(const int16_t* in, int n_in, int n_out,
                       const int16_t* w, const float* ws, const float* b,
                       int16_t* out_i16, float* out_f32) {
    for (int base = 0; base < n_out; base += BLOCK_K) {
        int rows = BLOCK_K;
        if (base + rows > n_out) rows = n_out - base;
        unsigned long c0 = micros();
        memcpy_P(wbuf, &w[base * n_in], (size_t)rows * n_in * sizeof(int16_t));
        t_copy += micros() - c0;
        for (int j = 0; j < rows; j++) {
            int32_t acc = 0;
            const int16_t* wrow = &wbuf[j * n_in];
            for (int i = 0; i < n_in; i++) acc += (int32_t)in[i] * wrow[i];
            float z = (float)acc * pgm_read_float_p(&ws[base + j]) + pgm_read_float_p(&b[base + j]);
            if (out_i16) out_i16[base + j] = z > 0 ? (int16_t)min(z, 32767.0f) : 0;
            else         out_f32[base + j] = z;
        }
    }
}

void mlp_infer() {
    unsigned long t0 = micros();
    t_copy = 0;

    unsigned long t1 = micros();
    fc_forward(input,   L0_IN,  L0_OUT, W0, W0_scale, bias0, hidden1, NULL);
    t_l0 = micros() - t1;

    t1 = micros();
    fc_forward(hidden1, L0_OUT, L1_OUT, W1, W1_scale, bias1, hidden2, NULL);
    t_l1 = micros() - t1;

    t1 = micros();
    fc_forward(hidden2, L1_OUT, L2_OUT, W2, W2_scale, bias2, NULL, output);
    t_l2 = micros() - t1;

    lastInferUs = micros() - t0;
}

void softmax() {
    float mx = output[0];
    for (int i = 1; i < L2_OUT; i++) if (output[i] > mx) mx = output[i];
    float sum = 0;
    for (int i = 0; i < L2_OUT; i++) { output[i] = exp(output[i] - mx); sum += output[i]; }
    for (int i = 0; i < L2_OUT; i++) output[i] /= sum;
}

char predict() {
    mlp_infer();
    lastTotalUs = prepUs + lastInferUs;
    unsigned long ts = micros();
    softmax();
    t_sm = micros() - ts;
    int best = 0;
    for (int i = 1; i < L2_OUT; i++) if (output[i] > output[best]) best = i;
    lastConf = output[best] * 100.0f;
    return 'A' + best;
}

bool parse_packet() {
    char *start = strchr(pktBuf, START_CHAR);
    char *end = strchr(pktBuf, END_CHAR);
    if (!start || !end || end <= start) return false;
    start++;
    int len = end - start;
    if (len < 3) return false;

    char *csSep = strrchr(start, ',');
    if (!csSep || csSep == start) return false;
    int csVal = atoi(csSep + 1);
    *csSep = '\0';

    int idx = 0;
    char *tok = start;
    while (tok && idx < L0_IN) {
        char *next = strchr(tok, ',');
        if (next) *next = '\0';
        input[idx++] = atoi(tok);
        tok = next ? next + 1 : NULL;
    }
    if (idx != L0_IN) return false;

    int32_t sum = 0;
    for (int i = 0; i < L0_IN; i++) sum += input[i];
    return (sum % 100) == csVal;
}

void serial_recv() {
    while (Serial.available()) {
        char c = Serial.read();
        if (c == START_CHAR) {
            pktIdx = 0;
            pktStart = millis();
        }
        if (pktIdx < PKT_BUF - 1) {
            pktBuf[pktIdx++] = c;
            pktBuf[pktIdx] = '\0';
        }
        if (c == END_CHAR || c == '\n') {
            if (strchr(pktBuf, END_CHAR)) pktReady = true;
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
    hasOLED = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
    fpsStart = millis();
    Serial.print("{boot,");
    Serial.print(BLOCK_K);
    Serial.print(',');
    Serial.print((int)sizeof(wbuf));
    Serial.print(',');
    Serial.print(getFreeRam());
    Serial.println('}');
}

void loop() {
    serial_recv();

    if (pktReady) {
        pktReady = false;
        if (parse_packet()) {
            lastSign = predict();
            frameCount++;
            peakStack = measure_stack();
            unsigned long now = millis();
            if (now - fpsStart >= 1000) {
                fps = (float)frameCount * 1000.0f / (now - fpsStart);
                frameCount = 0;
                fpsStart = now;
                freeRam = getFreeRam();
            }
            // {sign,infer_us,total_us,l0_us,l1_us,l2_us,sm_us,conf,fps,free_ram,peak_stack,
            //  copy_us,block_k,alloc_bytes}
            Serial.print('{');
            Serial.print(lastSign);     Serial.print(',');
            Serial.print(lastInferUs);  Serial.print(',');
            Serial.print(lastTotalUs);  Serial.print(',');
            Serial.print(t_l0);         Serial.print(',');
            Serial.print(t_l1);         Serial.print(',');
            Serial.print(t_l2);         Serial.print(',');
            Serial.print(t_sm);         Serial.print(',');
            Serial.print(lastConf, 1);  Serial.print(',');
            Serial.print((int)fps);     Serial.print(',');
            Serial.print(freeRam);      Serial.print(',');
            Serial.print(peakStack);    Serial.print(',');
            Serial.print(t_copy);       Serial.print(',');
            Serial.print(BLOCK_K);      Serial.print(',');
            Serial.print((int)sizeof(wbuf));
            Serial.println('}');
        }
        pktIdx = 0;
        pktBuf[0] = '\0';
    }
}

uint16_t getFreeRam() {
    extern uint16_t __heap_start, *__brkval;
    uint16_t v;
    return (uint16_t)&v - (__brkval == 0 ? (uint16_t)&__heap_start : (uint16_t)__brkval);
}
