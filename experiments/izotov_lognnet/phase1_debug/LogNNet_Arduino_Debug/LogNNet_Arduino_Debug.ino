// Phase 1 step 4 debug build. Copy of the upstream sketch with instrumentation
// only: the reservoir, normalisation and output code are unchanged. After each
// 784-byte image it prints
//   H:<Sh[1..P] after the hidden layer>
//   N:<Sh[1..P] after normalisation>
//   D:<predicted digit>
// so the host can diff H and N against reference.py. The upstream sketch in
// phase0/ is not modified.

#include "LogNNet.h"

float Sh[P+1];
float ShRaw[P+1];
int i = 1;
byte Y[S+1];

// Host frame: 0xAA 0x55 then exactly S bytes. The upstream sketch counted bytes
// with no framing, so one lost byte left the counter permanently misaligned.
// The preamble and the stall timeout only protect the byte counter; the
// reservoir, normalisation and output code below are unchanged.
uint8_t syncState = 0;
unsigned long lastByte = 0;

void Hidden_Layer_Calculating(byte Y[S+1]) {
  float W1 = 0;      
  Sh[0] = 1;
  for (int j = 1; j <= P; j++) {
    Sh[j] = 0;
    for (int i = 0; i <= S; i++) {
      W1 = A * sin(i / float(S) * PI / B);
      for (int k = 2; k <= j; k++)
        W1 = 1 - (r * W1 * W1);
      Sh[j] = Sh[j] + Y[i]/255.0 * W1;   
    }
  }
}

void Hidden_Layer_Normalization() {
  Sh[0] = 1;
  for (int j = 1; j <= P; j++) 
    Sh[j] = ((Sh[j] - minH[j-1]/100.0) / 
        (maxH[j-1]/100.0 - minH[j-1]/100.0)) 
            - 0.5 - meanH[j-1]/10000.0;
}

byte Output_Layer() {
  float Sout[M];
  for (int j = 0; j < M; j++) {
    Sout[j] = 0;
    for (int i = 0; i <= P; i++) 
      Sout[j] = Sout[j] + Sh[i] * W2[i][j] / 100.0;
    Sout[j] = 1 / (1 + exp(-1 * Sout[j]));
  }
  byte digit = 0;
  for (int i = 0; i < M; i++) {
    if (Sout[i] > Sout[digit])
      digit = i;
  }
  return digit;
}

void setup() {
  Serial.begin(115200);
}

void loop() {
  while (Serial.available() > 0) {
    uint8_t c = Serial.read();
    lastByte = millis();
    if (syncState == 0) {
      if (c == 0xAA) syncState = 1;
      continue;
    }
    if (syncState == 1) {
      if (c == 0x55) syncState = 2;
      else if (c != 0xAA) syncState = 0;
      continue;
    }
    // syncState == 2: collecting one image.
    Y[i] = c;
    i++;
    if (i == S+1) {
      syncState = 0;
      Y[0] = 255;
      i = 1;
      Hidden_Layer_Calculating(Y);
      for (int j = 1; j <= P; j++) ShRaw[j] = Sh[j];

      Serial.print(F("H:"));
      for (int j = 1; j <= P; j++) {
        Serial.print(ShRaw[j], 4);
        if (j < P) Serial.print(',');
      }
      Serial.println();

      Hidden_Layer_Normalization();
      Serial.print(F("N:"));
      for (int j = 1; j <= P; j++) {
        Serial.print(Sh[j], 4);
        if (j < P) Serial.print(',');
      }
      Serial.println();

      byte Digit = Output_Layer(); 
      Serial.print(F("D:"));  
      Serial.println(Digit);
    }
  }
  // Drop a partial frame rather than waiting for bytes that will never come.
  if (syncState == 2 && millis() - lastByte > 1000) {
    syncState = 0;
    i = 1;
  }
}
