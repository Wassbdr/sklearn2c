/* Benchmark firmware: runs bench_predict() over the inputs in cases.h and reports
 * SysTick ticks, peak stack and every prediction over semihosting.
 *
 * Under `qemu-system-arm -icount shift=0` one executed instruction advances the
 * virtual clock by 1 ns and SysTick runs at 25 MHz, so 1 tick = 40 instructions.
 * The calibration loop (2,000,000 instructions) is printed so the host can check it. */
#include <stdint.h>
#include "cases.h" /* BENCH_N, BENCH_F, BENCH_REPS, bench_x[] */

uint32_t bench_predict(const float *x);

#define SYST_CSR (*(volatile uint32_t *)0xE000E010u)
#define SYST_RVR (*(volatile uint32_t *)0xE000E014u)
#define SYST_CVR (*(volatile uint32_t *)0xE000E018u)
#define PAINT_WORDS 8192u /* 32 KiB of stack below main() is painted */

extern volatile uint32_t systick_wraps;
static uint32_t out[BENCH_N];

static int semihost(int op, const void *arg) {
    register int r0 __asm__("r0") = op;
    register const void *r1 __asm__("r1") = arg;
    __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

static void put(char tag, uint32_t v) {
    char b[12];
    b[0] = tag;
    b[1] = ' ';
    for (int i = 0; i < 8; i++) {
        uint32_t d = (v >> (28 - 4 * i)) & 15u;
        b[2 + i] = (char)(d < 10 ? '0' + d : 'a' + d - 10);
    }
    b[10] = '\n';
    b[11] = 0;
    semihost(4, b); /* SYS_WRITE0 */
}

static uint32_t now(void) {
    uint32_t hi, lo;
    do {
        hi = systick_wraps;
        lo = SYST_CVR;
    } while (hi != systick_wraps);
    return (hi << 24) + (0xFFFFFFu - lo);
}

__attribute__((noinline, naked)) static void spin(uint32_t n) {
    (void)n;
    __asm__(".syntax unified\n1: subs r0, #1\n bne 1b\n bx lr");
}

/* Stack painting in assembly so that neither helper touches the stack itself.
 * paint() fills `words` words below the caller's stack pointer and returns the highest one. */
__attribute__((noinline, naked)) static uint32_t *paint(uint32_t words) {
    (void)words;
    __asm__(".syntax unified\n mov r1, sp\n subs r1, #4\n mov r12, r1\n ldr r2, =0xA5A5A5A5\n"
            "1: str r2, [r1]\n subs r1, #4\n subs r0, #1\n bne 1b\n mov r0, r12\n bx lr\n .ltorg");
}

/* Number of painted words, counted from `top` down, that were overwritten. */
__attribute__((noinline, naked)) static uint32_t scan(uint32_t *top, uint32_t words) {
    (void)top; (void)words;
    __asm__(".syntax unified\n lsls r2, r1, #2\n subs r0, r0, r2\n adds r0, #4\n ldr r3, =0xA5A5A5A5\n"
            "1: ldr r2, [r0]\n cmp r2, r3\n bne 2f\n adds r0, #4\n subs r1, #1\n bne 1b\n"
            "2: movs r0, r1\n bx lr\n .ltorg");
}

int main(void) {
    SYST_RVR = 0xFFFFFFu;
    SYST_CVR = 0;
    SYST_CSR = 7;
    spin(1000);
    uint32_t c0 = now();
    spin(1000000);
    uint32_t c1 = now();

    uint32_t t0 = now();
    for (uint32_t r = 0; r < BENCH_REPS; r++)
        for (uint32_t i = 0; i < BENCH_N; i++) out[i] = bench_predict(&bench_x[i * BENCH_F]);
    uint32_t t1 = now();

    /* separate untimed pass for the stack high-water mark: nothing else runs between paint and scan */
    uint32_t *top = paint(PAINT_WORDS);
    for (uint32_t i = 0; i < BENCH_N; i++) out[i] = bench_predict(&bench_x[i * BENCH_F]);
    uint32_t used = scan(top, PAINT_WORDS);

    put('C', c1 - c0);
    put('T', t1 - t0);
    put('S', used * 4u);
    for (uint32_t i = 0; i < BENCH_N; i++) put('P', out[i]);
    semihost(0x18, (const void *)0x20026); /* SYS_EXIT, ADP_Stopped_ApplicationExit */
    for (;;) {}
}
