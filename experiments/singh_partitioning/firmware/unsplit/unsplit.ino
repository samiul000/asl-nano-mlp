/*
 * Singh Part A, Phase 2: the unsplit model as FP32 RAM weights.
 *
 * The paper reports ~2.8 kB of FP32 parameters for the 16-16-12-12-10 network
 * and says the unsplit RAM model does not fit. This declares the whole weight
 * set (712 weights + 4 biases = 716 floats = 2,864 B) plus a live use of it, so
 * the build result is a real memory number rather than an assertion. The build
 * is expected to overflow the ATmega328P's 2,048 B SRAM; that overflow is the
 * recorded result.
 */
#include <Arduino.h>

#define N_PARAMS 716

float params[N_PARAMS];
volatile float sink;

void setup() {
    Serial.begin(115200);
    for (int i = 0; i < N_PARAMS; i++) params[i] = (float)(i % 17) * 0.01f - 0.08f;
}

void loop() {
    if (!Serial.available()) return;
    while (Serial.available()) Serial.read();
    // Touch every parameter so nothing can be eliminated.
    float acc = 0.0f;
    for (int i = 0; i < N_PARAMS; i++) acc += params[i];
    sink = acc;
    Serial.print(F("{unsplit,params="));
    Serial.print(N_PARAMS);
    Serial.print(F(",sum="));
    Serial.print(acc, 3);
    Serial.println(F("}"));
}
