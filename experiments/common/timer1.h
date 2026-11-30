#pragma once
// Timer1, prescaler 8 -> 0.5 us per tick, 16-bit with overflow extension.
// Used because micros() on AVR has 4 us resolution.
#include <Arduino.h>
#include <avr/io.h>
#include <avr/interrupt.h>

static volatile uint16_t t1_ovf = 0;

ISR(TIMER1_OVF_vect) { t1_ovf++; }

static inline void t1_begin() {
    TCCR1A = 0;
    TCCR1B = 0;
    TCNT1  = 0;
    t1_ovf = 0;
    TIFR1  = (1 << TOV1);
    TIMSK1 = (1 << TOIE1);         // every overflow must be counted, not just the pending flag
    TCCR1B = (1 << CS11);          // clk/8
}

static inline uint32_t t1_end() {
    TCCR1B = 0;                    // stop; no new overflow can occur
    uint8_t s = SREG;
    cli();
    uint16_t c  = TCNT1;
    uint16_t ov = t1_ovf;
    if (TIFR1 & (1 << TOV1)) {     // pending overflow not yet serviced
        ov++;
        TIFR1 = (1 << TOV1);
    }
    TIMSK1 = 0;
    SREG = s;
    return ((uint32_t)ov << 16) | c;
}

static inline uint32_t t1_us(uint32_t ticks) { return ticks >> 1; }
