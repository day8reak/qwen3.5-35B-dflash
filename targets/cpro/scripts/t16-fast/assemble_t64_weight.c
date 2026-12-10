#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define OK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s (errno=%d)\n", __FILE__, __LINE__, #x, errno); exit(1); } } while(0)

static void pwrite_all(int fd, const void *buf, size_t n, off_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = pwrite(fd, p, n, off);
        OK(w > 0);
        p += w; off += w; n -= (size_t)w;
    }
}

static void pread_all(int fd, void *buf, size_t n, off_t off) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = pread(fd, p, n, off);
        OK(r > 0);
        p += r; off += r; n -= (size_t)r;
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <plan.txt> <out_weight_file>\n", argv[0]);
        return 1;
    }
    FILE *pf = fopen(argv[1], "r");
    OK(pf != NULL);
    int out_fd = open(argv[2], O_CREAT | O_RDWR | O_TRUNC, 0644);
    OK(out_fd >= 0);

    const size_t CHUNK = 8u * 1024u * 1024u;
    uint8_t *buf = malloc(CHUNK);
    uint8_t *out_buf = malloc(CHUNK / 2u);
    OK(buf && out_buf);

    char line[1024];
    size_t ops = 0;
    while (fgets(line, sizeof(line), pf)) {
        char cmd[32], src[768];
        unsigned long long a = 0, b = 0, c = 0;
        if (sscanf(line, "TRUNC %llu", &a) == 1) {
            OK(ftruncate(out_fd, (off_t)a) == 0);
        } else if (sscanf(line, "COPY %767s %llu %llu", src, &a, &b) == 3) {
            int sfd = open(src, O_RDONLY);
            OK(sfd >= 0);
            off_t so = 0, doff = (off_t)a;
            size_t rem = (size_t)b;
            while (rem > 0) {
                size_t n = rem < CHUNK ? rem : CHUNK;
                pread_all(sfd, buf, n, so);
                pwrite_all(out_fd, buf, n, doff);
                so += (off_t)n; doff += (off_t)n; rem -= n;
            }
            close(sfd);
            ops++;
        } else if (sscanf(line, "COMPACT %767s %llu %llu", src, &a, &b) == 3) {
            // Read 2*b bytes (int64 array) from src, write low 32-bit word of each int64 (b bytes) to out_fd@a
            int sfd = open(src, O_RDONLY);
            OK(sfd >= 0);
            off_t so = 0, doff = (off_t)a;
            size_t rem_out = (size_t)b;
            OK((rem_out % 4u) == 0);
            while (rem_out > 0) {
                size_t n_out = rem_out < (CHUNK / 2u) ? rem_out : (CHUNK / 2u);
                size_t n_in = n_out * 2u;
                pread_all(sfd, buf, n_in, so);
                const uint32_t *in32 = (const uint32_t *)buf;
                uint32_t *o32 = (uint32_t *)out_buf;
                size_t count = n_out / 4u;
                for (size_t i = 0; i < count; i++) o32[i] = in32[2u * i];
                pwrite_all(out_fd, out_buf, n_out, doff);
                so += (off_t)n_in; doff += (off_t)n_out; rem_out -= n_out;
            }
            close(sfd);
            ops++;
        } else if (sscanf(line, "SLICE %767s %llu %llu %llu", src, &a, &b, &c) == 4) {
            int sfd = open(src, O_RDONLY);
            OK(sfd >= 0);
            off_t so = (off_t)a, doff = (off_t)b;
            size_t rem = (size_t)c;
            while (rem > 0) {
                size_t n = rem < CHUNK ? rem : CHUNK;
                pread_all(sfd, buf, n, so);
                pwrite_all(out_fd, buf, n, doff);
                so += (off_t)n; doff += (off_t)n; rem -= n;
            }
            close(sfd);
            ops++;
        }
    }
    OK(fsync(out_fd) == 0);
    close(out_fd);
    fclose(pf);
    free(buf);
    free(out_buf);
    printf("ASSEMBLE_OK ops=%zu out=%s\n", ops, argv[2]);
    return 0;
}
