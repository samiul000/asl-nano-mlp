#pragma once
// Boot-time stack paint. Fill the free RAM above the heap with 0xCD, then find
// the deepest address the program has overwritten. This bounds the exercised
// call path only; it does not cover paths that were never run.
#include <Arduino.h>

static inline void paint_stack() {
    extern uint16_t __heap_start, *__brkval;
    uint8_t marker;
    uint8_t *p = (__brkval == 0 ? (uint8_t*)&__heap_start : (uint8_t*)__brkval);
    uint8_t *top = (uint8_t*)&marker;
    while (p < top - 32) *p++ = 0xCD;
}

static inline uint16_t measure_stack() {
    extern uint16_t __heap_start, *__brkval;
    uint8_t *p = (__brkval == 0 ? (uint8_t*)&__heap_start : (uint8_t*)__brkval);
    while (p < (uint8_t*)RAMEND && *p == 0xCD) p++;
    return (uint16_t)((uint8_t*)RAMEND - p);
}

static inline uint16_t free_ram() {
    extern uint16_t __heap_start, *__brkval;
    uint16_t v;
    return (uint16_t)&v - (__brkval == 0 ? (uint16_t)&__heap_start : (uint16_t)__brkval);
}
