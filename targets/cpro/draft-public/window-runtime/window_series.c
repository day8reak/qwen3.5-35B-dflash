#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct WindowDraft WindowDraft;
extern WindowDraft *draft_open(const uint16_t *features);
extern void draft_offer(WindowDraft *, int position, uint32_t anchor, unsigned count, uint32_t *ids);
extern void draft_commit(WindowDraft *, const uint16_t *features, int rows);
extern void draft_close(WindowDraft *);

enum { WIDTH = 8 * 2048, PROMPT = 1024, CACHE = 192, ROWS = 199, PROPOSALS = 15 };

static void read_exact(const char *name, void *buffer, size_t bytes)
{
    FILE *file = fopen(name, "rb");
    if (!file || fread(buffer, 1, bytes, file) != bytes || fgetc(file) != EOF || fclose(file)) {
        fprintf(stderr, "Failed to read %s\n", name);
        exit(EXIT_FAILURE);
    }
}

static uint64_t monotonic_ns(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return UINT64_C(1000000000) * t.tv_sec + t.tv_nsec;
}

int main(void)
{
    const size_t row_bytes = WIDTH * sizeof(uint16_t);
    uint16_t *rows = malloc(ROWS * row_bytes);
    uint16_t *prompt = calloc(PROMPT, row_bytes);
    uint32_t anchors[ROWS + 1], candidates[PROPOSALS];
    if (!rows || !prompt) return EXIT_FAILURE;
    read_exact("committed.fp16", rows, ROWS * row_bytes);
    read_exact("ids.bin", anchors, sizeof(anchors));
    memcpy(prompt + (PROMPT - CACHE) * WIDTH, rows, CACHE * row_bytes);
    WindowDraft *draft = draft_open(prompt);
    free(prompt);

    draft_offer(draft, PROMPT, anchors[CACHE], 1, candidates);
    for (int next = CACHE + 1; next <= ROWS; ++next) {
        draft_commit(draft, rows + (next - 1) * WIDTH, 1);
        uint64_t start = monotonic_ns();
        draft_offer(draft, PROMPT + next - CACHE, anchors[next], PROPOSALS, candidates);
        uint64_t elapsed = monotonic_ns() - start;
        printf("STEADY %d %"PRIu32" %"PRIu64, PROMPT + next, anchors[next], elapsed);
        for (unsigned j = 0; j < PROPOSALS; ++j) printf(" %"PRIu32, candidates[j]);
        putchar('\n');
    }
    draft_close(draft);
    free(rows);
    return EXIT_SUCCESS;
}
