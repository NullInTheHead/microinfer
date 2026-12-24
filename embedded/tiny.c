// Fixed-shape Cortex-M4F smoke firmware for tests/tiny.minf. No OS, libc or heap.
#include "fixture.h"
#include <stdint.h>

enum { D = 32, HEAD = 8, LAYERS = 2, CONTEXT = 96, VOCAB = 67 };

typedef struct {
    float scale[D], bias[D];
} Norm;

typedef struct {
    Norm first;
    float qkv[3 * D * D], qkv_bias[3 * D];
    float project[D * D], project_bias[D];
    Norm second;
    float up[4 * D * D], up_bias[4 * D];
    float down[4 * D * D], down_bias[D];
} Block;

typedef struct {
    float token[VOCAB][D], position[CONTEXT][D];
    Block blocks[LAYERS];
    Norm final;
} Weights;

_Static_assert(sizeof(Weights) == WEIGHT_BYTES, "wrong tensor layout");
extern const Weights weights;
__asm__(".section .rodata.weights,\"a\",%progbits\n"
        ".balign 4\n"
        ".global weights\n"
        "weights:\n"
        ".incbin \"weights.f32\"\n"
        ".size weights, .-weights\n"
        ".text\n");

typedef struct {
    float keys[CONTEXT][D], values[CONTEXT][D];
} Cache;

typedef struct {
    float logits[VOCAB];
    uint32_t id;
} Prediction;

// The emulator reads only these predictions after the program reaches finished().
volatile Prediction predictions[CASES][STEPS];
static Cache cache[LAYERS];
static float x[D], z[D], qkv[3 * D], attended[D], scores[CONTEXT], hidden[4 * D];

// Softmax subtracts the maximum. GELU uses exp(-2*abs(x)). Both inputs are
// nonpositive, so a small range-reduced exponential suffices for this fixture.
static float exp_negative(float value) {
    if (value < -80.0f) {
        return 0;
    }
    int n = (int)(-value * 1.44269504f + 0.5f);
    // Split ln(2) so the first product is exact for the small integer n.
    float r = (value + n * 0.693145751953125f) + n * 1.4286067653e-6f;
    float p = 1.0f / 40320;
    for (int i = 7; i >= 1; --i) {
        // Horner evaluation with coefficients 1/i!, supplied below.
        static const float coefficient[] = {1,         1,          0.5f,       1.0f / 6,
                                            1.0f / 24, 1.0f / 120, 1.0f / 720, 1.0f / 5040};
        p = coefficient[i] + r * p;
    }
    union {
        uint32_t bits;
        float factor;
    } power = {.bits = (uint32_t)(127 - n) << 23};
    return power.factor * (1 + r * p);
}

static float gelu(float value) {
    float t = 0.7978845608f * value * (1 + 0.044715f * value * value);
    float e = exp_negative(t > 0 ? -2 * t : 2 * t);
    return value * (t > 0 ? 1 : e) / (1 + e);
}

static float dot(const float *a, const float *b, int count) {
    float sum = 0;
    for (int i = 0; i < count; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static void linear(const float *input, const float *matrix, const float *bias, int cols, int rows,
                   float *result) {
    for (int i = 0; i < rows; ++i) {
        result[i] = dot(input, matrix + i * cols, cols) + bias[i];
    }
}

// Normalize the residual stream x into z. All arithmetic is single precision.
static void normalize(const Norm *norm) {
    float mean = 0;
    for (int i = 0; i < D; ++i) {
        mean += x[i];
    }
    mean /= D;
    float variance = 0;
    for (int i = 0; i < D; ++i) {
        z[i] = x[i] - mean;
        variance += z[i] * z[i];
    }
    float inverse = 1.0f / __builtin_sqrtf(variance / D + 1e-5f);
    for (int i = 0; i < D; ++i) {
        z[i] = z[i] * inverse * norm->scale[i] + norm->bias[i];
    }
}

static void attention(Cache *layer, int pos) {
    for (int i = 0; i < D; ++i) {
        layer->keys[pos][i] = qkv[D + i];
        layer->values[pos][i] = qkv[2 * D + i];
    }
    for (int h = 0; h < D; h += HEAD) {
        float maximum = -__FLT_MAX__;
        for (int t = 0; t <= pos; ++t) {
            scores[t] = dot(qkv + h, layer->keys[t] + h, HEAD) / __builtin_sqrtf(HEAD);
            if (scores[t] > maximum) {
                maximum = scores[t];
            }
        }
        float total = 0;
        for (int t = 0; t <= pos; ++t) {
            scores[t] = exp_negative(scores[t] - maximum);
            total += scores[t];
        }
        for (int i = h; i < h + HEAD; ++i) {
            float value = 0;
            for (int t = 0; t <= pos; ++t) {
                value += scores[t] * layer->values[t][i];
            }
            attended[i] = value / total;
        }
    }
}

static void forward(unsigned token, unsigned pos) {
    for (int i = 0; i < D; ++i) {
        x[i] = weights.token[token][i] + weights.position[pos][i];
    }
    for (int layer = 0; layer < LAYERS; ++layer) {
        const Block *block = &weights.blocks[layer];
        normalize(&block->first);
        linear(z, block->qkv, block->qkv_bias, D, 3 * D, qkv);
        attention(&cache[layer], pos);
        linear(attended, block->project, block->project_bias, D, D, z);
        for (int i = 0; i < D; ++i) {
            x[i] += z[i];
        }
        normalize(&block->second);
        linear(z, block->up, block->up_bias, D, 4 * D, hidden);
        for (int i = 0; i < 4 * D; ++i) {
            hidden[i] = gelu(hidden[i]);
        }
        linear(hidden, block->down, block->down_bias, 4 * D, D, z);
        for (int i = 0; i < D; ++i) {
            x[i] += z[i];
        }
    }
}

static unsigned predict(volatile Prediction *output) {
    normalize(&weights.final);
    float best = -__FLT_MAX__;
    unsigned id = 0;
    for (unsigned i = 0; i < VOCAB; ++i) {
        float value = dot(z, weights.token[i], D);
        output->logits[i] = value;
        if (value > best) {
            best = value;
            id = i;
        }
    }
    output->id = id;
    return id;
}

extern uint32_t stack_top, bss_start, bss_end;

__attribute__((noreturn, noinline)) void finished(void) {
    for (;;) {
        __asm__ volatile("wfi");
    }
}

__attribute__((noinline)) static void run_demo(void) {
    for (int i = 0; i < CASES; ++i) {
        unsigned pos = 0;
        for (; pos < lengths[i]; ++pos) {
            forward(prompts[i][pos], pos);
        }
        for (int step = 0; step < STEPS; ++step) {
            unsigned token = predict(&predictions[i][step]);
            if (step + 1 < STEPS) {
                forward(token, pos++);
            }
        }
    }
}

__attribute__((noreturn)) void reset(void) {
    // Enable CP10 and CP11 before the first floating-point instruction.
    *(volatile uint32_t *)0xe000ed88 |= 0xfu << 20;
    __asm__ volatile("dsb\nisb" ::: "memory");
    for (uintptr_t p = (uintptr_t)&bss_start; p < (uintptr_t)&bss_end; p += 4) {
        *(volatile uint32_t *)p = 0;
    }
    run_demo();
    finished();
}

__attribute__((section(".vectors"), used))
const uintptr_t vectors[16] = {(uintptr_t)&stack_top, (uintptr_t)reset};
