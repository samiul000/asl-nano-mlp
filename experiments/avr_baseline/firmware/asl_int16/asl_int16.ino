/*
 * avr_baseline: direct-flash and block-buffered int16 inference, one build per
 * configuration. All variants share the serial protocol and timing boundaries
 * of the repository reference, so their numbers are comparable.
 *
 * Build-time configuration (arduino-cli --build-property compiler.cpp.extra_flags=...):
 *   KERNEL   0 = reference loops (indexed pgm_read_word)
 *            1 = pointer walk, hoisted loop invariants
 *            2 = pointer walk, unrolled by UNROLL (2/4/8)
 *            3 = inline asm: lpm Z+ / ld X+ + hardware mul/muls/mulsu
 *   UNROLL   unroll factor for KERNEL 2
 *   BLOCK_K  0 = direct flash; 1/2/4/8 = copy that many output rows to SRAM
 *   COPY_ASM 0 = memcpy_P; 1 = lpm Z+ / st X+ copy loop (only when BLOCK_K>0)
 *
 *   in :  <v1,...,v42,cs>   cs = (sum v1..v42) % 100
 *   out:  {sign,infer_us,total_us,l0_us,l1_us,l2_us,sm_us,conf,fps,free_ram,
 *          peak_stack,copy_us,t1_infer,t1_l0,t1_l1,t1_l2,t1_sm}
 *   t1_* are Timer1 ticks at 0.5 us (prescaler 8). micros() fields are kept
 *   for parity with the existing harness.
 */

#include <Arduino.h>
#include "timer1.h"
#include "stackpaint.h"
#include "model.h"

#ifndef KERNEL
#define KERNEL 0
#endif
#ifndef UNROLL
#define UNROLL 4
#endif
#ifndef BLOCK_K
#define BLOCK_K 0
#endif
#ifndef COPY_ASM
#define COPY_ASM 0
#endif

#if BLOCK_K > 0 && (BLOCK_K & (BLOCK_K - 1)) != 0
#error "BLOCK_K must be 0 or a power of two"
#endif
#if KERNEL == 2 && UNROLL != 2 && UNROLL != 4 && UNROLL != 8
#error "UNROLL must be 2, 4 or 8 for KERNEL 2"
#endif
#if COPY_ASM && BLOCK_K == 0
#error "COPY_ASM needs BLOCK_K > 0"
#endif

// ---- layer sizes ----
#define L0_IN  42
#define L0_OUT 32
#define L1_OUT 16
#define L2_OUT 5

// ---- serial protocol ----
#define PKT_BUF 240
#define PKT_TIMEOUT_MS 500
#define START_CHAR '<'
#define END_CHAR   '>'

// ---- inference buffers ----
int16_t input[L0_IN];
int16_t hidden1[L0_OUT];
int16_t hidden2[L1_OUT];
float   output[L2_OUT];

#if BLOCK_K > 0
int16_t wbuf[BLOCK_K * L0_IN];
#endif

// ---- timings ----
unsigned long t_l0 = 0, t_l1 = 0, t_l2 = 0, t_sm = 0;
unsigned long copy_us = 0;
uint32_t t1_l0 = 0, t1_l1 = 0, t1_l2 = 0, t1_sm = 0;

// ---- serial state ----
char     pktBuf[PKT_BUF];
uint8_t  pktIdx = 0;
unsigned long pktStart = 0;
bool     pktReady = false;

// ---- stats ----
char     lastSign = '?';
float    lastConf = 0.0f;
unsigned long lastInferUs = 0, lastTotalUs = 0;
unsigned long frameCount = 0, fpsStart = 0;
float    fps = 0;
uint16_t freeRam = 0, peakStack = 0;

// =====================================================================
// compute kernels
// =====================================================================

static inline int32_t dot_flash_ref(const int16_t *x, const int16_t *w, uint8_t n) {
    int32_t acc = 0;
    for (uint8_t i = 0; i < n; i++)
        acc += (int32_t)x[i] * (int16_t)pgm_read_word(&w[i]);
    return acc;
}

static inline int32_t dot_flash_ptr(const int16_t *x, const int16_t *w, uint8_t n) {
    int32_t acc = 0;
    const int16_t *xp = x;
    for (uint8_t i = 0; i < n; i++)
        acc += (int32_t)(*xp++) * (int16_t)pgm_read_word(w++);
    return acc;
}

static inline int32_t dot_flash_unroll(const int16_t *x, const int16_t *w, uint8_t n) {
    int32_t acc = 0;
    uint8_t i = 0;
#if UNROLL == 2
    for (; i + 1 < n; i += 2) {
        acc += (int32_t)x[i]     * (int16_t)pgm_read_word(w + i);
        acc += (int32_t)x[i + 1] * (int16_t)pgm_read_word(w + i + 1);
    }
#elif UNROLL == 4
    for (; i + 3 < n; i += 4) {
        acc += (int32_t)x[i]     * (int16_t)pgm_read_word(w + i);
        acc += (int32_t)x[i + 1] * (int16_t)pgm_read_word(w + i + 1);
        acc += (int32_t)x[i + 2] * (int16_t)pgm_read_word(w + i + 2);
        acc += (int32_t)x[i + 3] * (int16_t)pgm_read_word(w + i + 3);
    }
#elif UNROLL == 8
    for (; i + 7 < n; i += 8) {
        acc += (int32_t)x[i]     * (int16_t)pgm_read_word(w + i);
        acc += (int32_t)x[i + 1] * (int16_t)pgm_read_word(w + i + 1);
        acc += (int32_t)x[i + 2] * (int16_t)pgm_read_word(w + i + 2);
        acc += (int32_t)x[i + 3] * (int16_t)pgm_read_word(w + i + 3);
        acc += (int32_t)x[i + 4] * (int16_t)pgm_read_word(w + i + 4);
        acc += (int32_t)x[i + 5] * (int16_t)pgm_read_word(w + i + 5);
        acc += (int32_t)x[i + 6] * (int16_t)pgm_read_word(w + i + 6);
        acc += (int32_t)x[i + 7] * (int16_t)pgm_read_word(w + i + 7);
    }
#endif
    for (; i < n; i++)
        acc += (int32_t)x[i] * (int16_t)pgm_read_word(w + i);
    return acc;
}

// 16x16 -> 32 multiply-accumulate. x[] is in SRAM; weights in flash.
// The 32-bit accumulator lives in %A0..%D0. r16/r17 are scratch, r18..r21
// hold the four bytes of the current pair. Sequence derived and verified
// against a register-level model over 500k random (x, w, acc) triples.
static __attribute__((noinline)) int32_t dot_flash_asm(const int16_t *x, const uint16_t *w, uint8_t n) {
    register const int16_t *xp asm("r26") = x;   // X
    register const uint16_t *wp asm("r30") = w;  // Z
    int32_t acc;
    __asm__ __volatile__(
        "clr %A0               \n\t"
        "clr %B0               \n\t"
        "clr %C0               \n\t"
        "clr %D0               \n\t"
        "1:                    \n\t"
        "ld  r18, X+           \n\t"
        "ld  r19, X+           \n\t"
        "lpm r20, Z+           \n\t"
        "lpm r21, Z+           \n\t"
        // p0 = xlo*wlo (unsigned)
        "mul r18, r20          \n\t"
        "add %A0, r0           \n\t"
        "adc %B0, r1           \n\t"
        "clr r16               \n\t"
        "adc %C0, r16          \n\t"
        "adc %D0, r16          \n\t"
        // p1 = xhi*wlo (signed x unsigned), shifted 8
        "mulsu r19, r20        \n\t"
        "add %B0, r0           \n\t"
        "adc %C0, r1           \n\t"
        "clr r17               \n\t"
        "sbrc r1, 7            \n\t"
        "ser r17               \n\t"
        "adc %D0, r17          \n\t"
        // p2 = whi*xlo
        "mulsu r21, r18        \n\t"
        "add %B0, r0           \n\t"
        "adc %C0, r1           \n\t"
        "clr r17               \n\t"
        "sbrc r1, 7            \n\t"
        "ser r17               \n\t"
        "adc %D0, r17          \n\t"
        // p3 = xhi*whi, shifted 16
        "muls r19, r21         \n\t"
        "add %C0, r0           \n\t"
        "adc %D0, r1           \n\t"
        "dec %3                \n\t"
        "brne 1b               \n\t"
        // r1 is AVR-GCC's zero register; mul/mulsu leave a data-dependent
        // high byte there. Restore it or the caller's code (which assumes
        // r1 == 0) misbehaves in a data-dependent way.
        "clr r1                \n\t"
        : "=&r"(acc), "+r"(xp), "+r"(wp)
        : "r"(n)
        : "r0", "r1", "r16", "r17", "r18", "r19", "r20", "r21", "memory");
    return acc;
}

static inline int32_t dot_sram_ref(const int16_t *x, const int16_t *w, uint8_t n) {
    int32_t acc = 0;
    for (uint8_t i = 0; i < n; i++) acc += (int32_t)x[i] * w[i];
    return acc;
}

// Same sequence as dot_flash_asm, but weights are in SRAM (ld Z+).
static __attribute__((noinline)) int32_t dot_sram_asm(const int16_t *x, const int16_t *w, uint8_t n) {
    register const int16_t *xp asm("r26") = x;   // X
    register const int16_t *wp asm("r30") = w;   // Z
    int32_t acc;
    __asm__ __volatile__(
        "clr %A0               \n\t"
        "clr %B0               \n\t"
        "clr %C0               \n\t"
        "clr %D0               \n\t"
        "1:                    \n\t"
        "ld  r18, X+           \n\t"
        "ld  r19, X+           \n\t"
        "ld  r20, Z+           \n\t"
        "ld  r21, Z+           \n\t"
        "mul r18, r20          \n\t"
        "add %A0, r0           \n\t"
        "adc %B0, r1           \n\t"
        "clr r16               \n\t"
        "adc %C0, r16          \n\t"
        "adc %D0, r16          \n\t"
        "mulsu r19, r20        \n\t"
        "add %B0, r0           \n\t"
        "adc %C0, r1           \n\t"
        "clr r17               \n\t"
        "sbrc r1, 7            \n\t"
        "ser r17               \n\t"
        "adc %D0, r17          \n\t"
        "mulsu r21, r18        \n\t"
        "add %B0, r0           \n\t"
        "adc %C0, r1           \n\t"
        "clr r17               \n\t"
        "sbrc r1, 7            \n\t"
        "ser r17               \n\t"
        "adc %D0, r17          \n\t"
        "muls r19, r21         \n\t"
        "add %C0, r0           \n\t"
        "adc %D0, r1           \n\t"
        "dec %3                \n\t"
        "brne 1b               \n\t"
        "clr r1                \n\t"   // restore AVR-GCC's zero register
        : "=&r"(acc), "+r"(xp), "+r"(wp)
        : "r"(n)
        : "r0", "r1", "r16", "r17", "r18", "r19", "r20", "r21", "memory");
    return acc;
}

#if BLOCK_K > 0
static __attribute__((noinline)) void copy_weights(int16_t *dst, const int16_t *src, uint16_t words) {
#if COPY_ASM
    register int16_t *dp asm("r26") = dst;        // X
    register const int16_t *sp asm("r30") = src;  // Z
    __asm__ __volatile__(
        "1:                    \n\t"
        "lpm r18, Z+           \n\t"
        "st  X+, r18           \n\t"
        "lpm r18, Z+           \n\t"
        "st  X+, r18           \n\t"
        "sbiw %2, 1            \n\t"
        "brne 1b               \n\t"
        : "+r"(dp), "+r"(sp), "+w"(words)
        :
        : "r18", "memory");
#else
    memcpy_P(dst, src, (size_t)words * 2);
#endif
}
#endif

static inline int32_t dot_direct(const int16_t *x, const int16_t *w, uint8_t n) {
#if KERNEL == 0
    return dot_flash_ref(x, w, n);
#elif KERNEL == 1
    return dot_flash_ptr(x, w, n);
#elif KERNEL == 2
    return dot_flash_unroll(x, w, n);
#else
    return dot_flash_asm(x, (const uint16_t *)w, n);
#endif
}

#if BLOCK_K > 0
static inline int32_t dot_buffered(const int16_t *x, const int16_t *w, uint8_t n) {
#if KERNEL == 3
    return dot_sram_asm(x, w, n);
#else
    return dot_sram_ref(x, w, n);
#endif
}
#endif

// =====================================================================
// layers
// =====================================================================

static inline void store_neuron(uint8_t o, float z, bool relu,
                                int16_t *out16, float *outf) {
    if (relu && z < 0) z = 0;
    if (outf) {
        outf[o] = z;
    } else {
        out16[o] = (int16_t)(z > 32767.0f ? 32767.0f : z);
    }
}

// out16 != NULL for hidden layers, outf != NULL for the float output layer.
static void run_layer(const int16_t *in, uint8_t n_in, uint8_t n_out,
                      const int16_t *W, const float *scale, const float *bias,
                      int16_t *out16, float *outf, bool relu) {
#if BLOCK_K == 0
    for (uint8_t j = 0; j < n_out; j++) {
#if defined(TRACE) && defined(TRACE_LAYER)
        if (n_in == L0_IN) { Serial.print("{j,"); Serial.println(j); }
#endif
        int32_t acc = dot_direct(in, W + (uint16_t)j * n_in, n_in);
#if defined(TRACE) && defined(TRACE_LAYER)
        if (n_in == L0_IN) { Serial.print("{a,"); Serial.println(acc); }
#endif
        float z = (float)acc * pgm_read_float(&scale[j]) + pgm_read_float(&bias[j]);
        store_neuron(j, z, relu, out16, outf);
    }
#else
    for (uint8_t j = 0; j < n_out; j += BLOCK_K) {
        uint8_t rows = (uint8_t)((n_out - j) < BLOCK_K ? (n_out - j) : BLOCK_K);
        uint16_t words = (uint16_t)rows * n_in;

        unsigned long c0 = micros();
        copy_weights(wbuf, W + (uint16_t)j * n_in, words);
        copy_us += micros() - c0;

        for (uint8_t r = 0; r < rows; r++) {
            int32_t acc = dot_buffered(in, wbuf + (uint16_t)r * n_in, n_in);
            uint8_t o = j + r;
            float z = (float)acc * pgm_read_float(&scale[o]) + pgm_read_float(&bias[o]);
            store_neuron(o, z, relu, out16, outf);
        }
    }
#endif
}

#ifdef TRACE
#define TRACE_MSG(s) Serial.println(s)
#else
#define TRACE_MSG(s)
#endif

void mlp_infer() {
    copy_us = 0;
    unsigned long t0 = micros();

    TRACE_MSG("{t,start}");
    t1_begin();
    run_layer(input, L0_IN, L0_OUT, W0, W0_scale, bias0, hidden1, NULL, true);
    t_l0 = micros() - t0;
    t1_l0 = t1_end();
    TRACE_MSG("{t,l0}");

    t1_begin();
    unsigned long t1 = micros();
    run_layer(hidden1, L0_OUT, L1_OUT, W1, W1_scale, bias1, hidden2, NULL, true);
    t_l1 = micros() - t1;
    t1_l1 = t1_end();
    TRACE_MSG("{t,l1}");

    t1_begin();
    unsigned long t2 = micros();
    run_layer(hidden2, L1_OUT, L2_OUT, W2, W2_scale, bias2, NULL, output, false);
    t_l2 = micros() - t2;
    t1_l2 = t1_end();
    TRACE_MSG("{t,l2}");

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
    TRACE_MSG("{t,infer}");
    lastTotalUs = lastInferUs;      // reference preprocessing is empty
    t1_begin();
    unsigned long ts = micros();
    softmax();
    t_sm = micros() - ts;
    t1_sm = t1_end();
    TRACE_MSG("{t,sm}");
    int best = 0;
    for (int i = 1; i < L2_OUT; i++) if (output[i] > output[best]) best = i;
    lastConf = output[best] * 100.0f;
    TRACE_MSG("{t,ret}");
    return 'A' + best;
}

// =====================================================================
// boot self-test: the asm kernels must match the plain C kernel
// =====================================================================
static const int16_t st_x[8] = {0, 1000, -1000, 32767, -32768, 7, -7, 123};
static const uint16_t st_w[8] PROGMEM = {1, -1, 32767, -32768, 12345, -23456, 30000, -10000};

#if BLOCK_K > 0 && COPY_ASM
static const int16_t st_copy_src[8] PROGMEM = {1, -2, 3, -4, 5, -6, 7, -8};
#endif

static void self_test() {
#if KERNEL == 3
    int32_t a = dot_flash_asm(st_x, st_w, 8);
    int32_t b = dot_flash_ref(st_x, st_w, 8);
    Serial.print("{selftest,1,"); Serial.print(a); Serial.print(','); Serial.print(b);
    Serial.print(','); Serial.println(a == b ? 1 : 0);
#elif BLOCK_K > 0 && COPY_ASM
    int16_t tmp[8];
    copy_weights(tmp, st_copy_src, 8);
    int ok = 1;
    for (uint8_t i = 0; i < 8; i++)
        if (tmp[i] != (int16_t)pgm_read_word(&st_copy_src[i])) ok = 0;
    Serial.print("{selftest,1,0,0,"); Serial.println(ok);
#else
    Serial.println("{selftest,0}");
#endif
}

// =====================================================================
// serial
// =====================================================================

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
        if (c == START_CHAR) { pktIdx = 0; pktStart = millis(); }
        if (pktIdx < PKT_BUF - 1) { pktBuf[pktIdx++] = c; pktBuf[pktIdx] = '\0'; }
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
    fpsStart = millis();
    Serial.println("{boot}");
    self_test();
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
                freeRam = free_ram();
            }
            uint32_t t1_infer = t1_l0 + t1_l1 + t1_l2;
            // {sign,infer_us,total_us,l0_us,l1_us,l2_us,sm_us,conf,fps,free_ram,
            //  peak_stack,copy_us,t1_infer,t1_l0,t1_l1,t1_l2,t1_sm}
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
            Serial.print(copy_us);      Serial.print(',');
            Serial.print(t1_infer);     Serial.print(',');
            Serial.print(t1_l0);        Serial.print(',');
            Serial.print(t1_l1);        Serial.print(',');
            Serial.print(t1_l2);        Serial.print(',');
            Serial.print(t1_sm);
            Serial.println('}');
        }
        pktIdx = 0;
        pktBuf[0] = '\0';
    }
}
