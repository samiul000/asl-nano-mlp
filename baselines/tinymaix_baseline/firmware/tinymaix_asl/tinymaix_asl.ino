/*
 * TinyMaix ASL timing-probe firmware (Baseline B).
 *
 * Receives raw 42-feature vectors over serial using the same packet format as
 * the existing conventional probes, runs the quantized model through TinyMaix,
 * and reports per-layer and total timings.
 *
 *   in :  <v1,v2,...,v42,cs>   cs = (sum of v1..v42) % 100
 *   out:  {sign,infer_us,total_us,l0_us,l1_us,l2_us,sm_us,conf,fps,free_ram,peak_stack}
 *
 * Timing boundary: infer_us covers tm_run() only (the layer math), matching the
 * reference firmware's mlp_infer() boundary. total_us adds the input
 * quantization (tm_preprocess); it is reported separately so nothing is hidden.
 */
#include "tinymaix.h"
#include "asl_int8.h"

#define L0_IN   42
#define L_NCLS  5

#define PKT_BUF 240
#define PKT_TIMEOUT_MS 500
#define START_CHAR '<'
#define END_CHAR   '>'

static uint8_t  mdl_buf[MDL_BUF_LEN];
static float    feat_in[L0_IN];
static int16_t  raw_in[L0_IN];
static tm_mdl_t mdl;
static tm_mat_t in, in_f, outs[1];

unsigned long lastInferUs = 0, lastTotalUs = 0, t_sm = 0;
unsigned long t_l[4] = {0, 0, 0, 0};
unsigned long cb_t0 = 0;
float    lastConf = 0.0;
char     lastSign = '?';
unsigned long frameCount = 0, fpsStart = 0;
float    fps = 0;
uint16_t freeRam = 0, peakStack = 0;

char     pktBuf[PKT_BUF];
uint8_t  pktIdx = 0;
unsigned long pktStart = 0;
bool     pktReady = false;

// ---- layer callback: records per-layer microseconds ----
tm_err_t layer_cb(tm_mdl_t* m, tml_head_t* lh) {
    unsigned long now = micros();
    t_l[m->layer_i] = now - cb_t0;
    cb_t0 = now;
    return TM_OK;
}

// ---- stack painting: fill [heap_top, SP) with sentinel at boot ----
void paint_stack() {
    extern uint16_t __heap_start, *__brkval;
    uint8_t marker;
    uint8_t *p = (__brkval == 0 ? (uint8_t*)&__heap_start : (uint8_t*)__brkval);
    uint8_t *top = (uint8_t*)&marker;
    while (p < top - 32) *p++ = 0xCD;
}
uint16_t measure_stack() {
    extern uint16_t __heap_start, *__brkval;
    uint8_t *p = (__brkval == 0 ? (uint8_t*)&__heap_start : (uint8_t*)__brkval);
    while (p < (uint8_t*)RAMEND && *p == 0xCD) p++;
    return (uint16_t)((uint8_t*)RAMEND - p);
}
uint16_t getFreeRam() {
    extern uint16_t __heap_start, *__brkval;
    uint16_t v;
    return (uint16_t)&v - (__brkval == 0 ? (uint16_t)&__heap_start : (uint16_t)__brkval);
}

char predict() {
    for (int i = 0; i < L0_IN; i++) feat_in[i] = (float)raw_in[i];

    unsigned long t0 = micros();
    tm_preprocess(&mdl, TMPP_FP2INT, &in_f, &in);
    lastTotalUs = micros() - t0;

    unsigned long tr = micros();
    cb_t0 = tr;                          // anchor for the per-layer callback
    tm_err_t res = tm_run(&mdl, &in, outs);
    lastInferUs = micros() - tr;
    lastTotalUs += lastInferUs;
    if (res != TM_OK) { lastSign = '!'; lastConf = 0; return lastSign; }

    float* logits = outs[0].dataf;
    unsigned long ts = micros();
    float mx = logits[0];
    for (int i = 1; i < L_NCLS; i++) if (logits[i] > mx) mx = logits[i];
    float sum = 0;
    for (int i = 0; i < L_NCLS; i++) { logits[i] = exp(logits[i] - mx); sum += logits[i]; }
    int best = 0;
    for (int i = 0; i < L_NCLS; i++) { logits[i] /= sum; if (logits[i] > logits[best]) best = i; }
    t_sm = micros() - ts;
    lastConf = logits[best] * 100.0f;
    return 'A' + best;
}

bool parse_packet() {
    char *start = strchr(pktBuf, START_CHAR);
    char *end = strchr(pktBuf, END_CHAR);
    if (!start || !end || end <= start) return false;
    start++;
    if (end - start < 3) return false;
    char *csSep = strrchr(start, ',');
    if (!csSep || csSep == start) return false;
    int csVal = atoi(csSep + 1);
    *csSep = '\0';
    int idx = 0;
    char *tok = start;
    while (tok && idx < L0_IN) {
        char *next = strchr(tok, ',');
        if (next) *next = '\0';
        raw_in[idx++] = atoi(tok);
        tok = next ? next + 1 : NULL;
    }
    if (idx != L0_IN) return false;
    int32_t sum = 0;
    for (int i = 0; i < L0_IN; i++) sum += raw_in[i];
    return (sum % 100) == csVal;
}

void serial_recv() {
    while (Serial.available()) {
        char c = Serial.read();
        if (c == START_CHAR) { pktIdx = 0; pktStart = millis(); }
        if (pktIdx < PKT_BUF - 1) { pktBuf[pktIdx++] = c; pktBuf[pktIdx] = '\0'; }
        if (c == END_CHAR || c == '\n')
            if (strchr(pktBuf, END_CHAR)) pktReady = true;
    }
    if (pktIdx > 0 && millis() - pktStart > PKT_TIMEOUT_MS) { pktIdx = 0; pktBuf[0] = '\0'; }
}

void setup() {
    Serial.begin(115200);
    paint_stack();
    fpsStart = millis();

    tm_err_t res = tm_load(&mdl, mdl_data, mdl_buf, layer_cb, &in);
    in_f = in;                          // copy dims (dims,h,w,c) so preprocess knows the size
    in_f.data = (mtype_t*)feat_in;      // float values live in feat_in
    Serial.print("{init,");
    Serial.print((int)res);
    Serial.print(',');
    Serial.print((int)sizeof(tm_mdlbin_t));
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
            Serial.print('{');
            Serial.print(lastSign);     Serial.print(',');
            Serial.print(lastInferUs);  Serial.print(',');
            Serial.print(lastTotalUs);  Serial.print(',');
            Serial.print(t_l[0]);       Serial.print(',');
            Serial.print(t_l[1]);       Serial.print(',');
            Serial.print(t_l[2]);       Serial.print(',');
            Serial.print(t_sm);         Serial.print(',');
            Serial.print(lastConf, 1);  Serial.print(',');
            Serial.print((int)fps);     Serial.print(',');
            Serial.print(freeRam);      Serial.print(',');
            Serial.print(peakStack);
            Serial.println('}');
        }
        pktIdx = 0;
        pktBuf[0] = '\0';
    }
}
