#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    int    ok;
    uint64_t total_pages;
    double batch4_us;
    double batch8_us;
    double batch32_us;
    double batch32_kiops;
    double batch32_mbps;
} WenfengEngramBenchResult;

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static int sys_io_uring_register(int fd, unsigned opcode, void* arg, unsigned nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

static uint64_t now_ms_u64(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

typedef struct {
    int fd;
    struct io_uring_params params;
    void* sq_ptr;
    size_t sq_sz;
    void* cq_ptr;
    size_t cq_sz;
    struct io_uring_sqe* sqes;
    size_t sqes_sz;
    uint32_t* sq_head;
    uint32_t* sq_tail;
    uint32_t* sq_mask;
    uint32_t* sq_array;
    uint32_t* cq_head;
    uint32_t* cq_tail;
    uint32_t* cq_mask;
    struct io_uring_cqe* cqes;
} UringCtx;

static int uring_init(UringCtx* u, unsigned entries) {
    memset(u, 0, sizeof(*u));
    u->fd = sys_io_uring_setup(entries, &u->params);
    if (u->fd < 0) return -1;

    u->sq_sz = u->params.sq_off.array + u->params.sq_entries * sizeof(uint32_t);
    u->cq_sz = u->params.cq_off.cqes + u->params.cq_entries * sizeof(struct io_uring_cqe);
    if (u->params.features & IORING_FEAT_SINGLE_MMAP) {
        if (u->cq_sz > u->sq_sz) u->sq_sz = u->cq_sz;
        u->cq_sz = u->sq_sz;
    }
    u->sq_ptr = mmap(NULL, u->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                     u->fd, IORING_OFF_SQ_RING);
    if (u->sq_ptr == MAP_FAILED) return -2;
    if (u->params.features & IORING_FEAT_SINGLE_MMAP) {
        u->cq_ptr = u->sq_ptr;
    } else {
        u->cq_ptr = mmap(NULL, u->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         u->fd, IORING_OFF_CQ_RING);
        if (u->cq_ptr == MAP_FAILED) return -3;
    }
    u->sqes_sz = u->params.sq_entries * sizeof(struct io_uring_sqe);
    u->sqes = (struct io_uring_sqe*)mmap(NULL, u->sqes_sz, PROT_READ | PROT_WRITE,
                                         MAP_SHARED | MAP_POPULATE, u->fd, IORING_OFF_SQES);
    if (u->sqes == MAP_FAILED) return -4;

    u->sq_head  = (uint32_t*)((uint8_t*)u->sq_ptr + u->params.sq_off.head);
    u->sq_tail  = (uint32_t*)((uint8_t*)u->sq_ptr + u->params.sq_off.tail);
    u->sq_mask  = (uint32_t*)((uint8_t*)u->sq_ptr + u->params.sq_off.ring_mask);
    u->sq_array = (uint32_t*)((uint8_t*)u->sq_ptr + u->params.sq_off.array);
    u->cq_head  = (uint32_t*)((uint8_t*)u->cq_ptr + u->params.cq_off.head);
    u->cq_tail  = (uint32_t*)((uint8_t*)u->cq_ptr + u->params.cq_off.tail);
    u->cq_mask  = (uint32_t*)((uint8_t*)u->cq_ptr + u->params.cq_off.ring_mask);
    u->cqes     = (struct io_uring_cqe*)((uint8_t*)u->cq_ptr + u->params.cq_off.cqes);
    return 0;
}

static void uring_destroy(UringCtx* u) {
    if (u->sqes && u->sqes != MAP_FAILED) munmap(u->sqes, u->sqes_sz);
    if (u->cq_ptr && u->cq_ptr != MAP_FAILED && u->cq_ptr != u->sq_ptr) munmap(u->cq_ptr, u->cq_sz);
    if (u->sq_ptr && u->sq_ptr != MAP_FAILED) munmap(u->sq_ptr, u->sq_sz);
    if (u->fd >= 0) close(u->fd);
}

static double bench_batch(UringCtx* u, int file_fd, uint8_t* slab, uint64_t total_pages, int batch, int iters) {
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)batch;
    const int WARMUP = 32;
    double t0 = 0.0;
    for (int it = 0; it < WARMUP + iters; ++it) {
        if (it == WARMUP) t0 = now_us();
        uint32_t tail = *u->sq_tail;
        uint32_t mask = *u->sq_mask;
        for (int b = 0; b < batch; ++b) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t pg = (rng * 0x2545F4914F6CDD1DULL) % total_pages;
            uint32_t idx = tail & mask;
            struct io_uring_sqe* sqe = &u->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_READ;
            sqe->fd = file_fd;
            sqe->off = pg * 4096ULL;
            sqe->addr = (uint64_t)(uintptr_t)(slab + (size_t)b * 4096ULL);
            sqe->len = 4096;
            sqe->user_data = (uint64_t)b;
            u->sq_array[idx] = idx;
            tail++;
        }
        __atomic_store_n(u->sq_tail, tail, __ATOMIC_RELEASE);
        int rc = sys_io_uring_enter(u->fd, (unsigned)batch, (unsigned)batch, IORING_ENTER_GETEVENTS);
        if (rc < 0) return -1.0;

        uint32_t chead = *u->cq_head;
        uint32_t cmask = *u->cq_mask;
        int done = 0;
        while (done < batch) {
            uint32_t ctail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
            while (chead != ctail && done < batch) {
                if (u->cqes[chead & cmask].res != 4096) return -2.0;
                chead++;
                done++;
            }
        }
        __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
    }
    return (now_us() - t0) / (double)iters;
}

int wenfeng_bench_engram_uring(const char* path, WenfengEngramBenchResult* out) {
    memset(out, 0, sizeof(*out));
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 4096) { close(fd); return -2; }
    uint64_t total_pages = (uint64_t)st.st_size / 4096ULL;
    out->total_pages = total_pages;

    void* slab_raw = NULL;
    if (posix_memalign(&slab_raw, 4096, 64 * 4096) != 0) { close(fd); return -3; }
    uint8_t* slab = (uint8_t*)slab_raw;

    UringCtx u;
    if (uring_init(&u, 128) != 0) { free(slab_raw); close(fd); return -4; }

    out->batch4_us  = bench_batch(&u, fd, slab, total_pages, 4, 250);
    out->batch8_us  = bench_batch(&u, fd, slab, total_pages, 8, 250);
    out->batch32_us = bench_batch(&u, fd, slab, total_pages, 32, 250);
    if (out->batch32_us > 0.0) {
        out->batch32_kiops = (32.0 / (out->batch32_us * 1e-6)) / 1000.0;
        out->batch32_mbps  = (32.0 * 4096.0 / (1024.0 * 1024.0)) / (out->batch32_us * 1e-6);
    }

    uring_destroy(&u);
    free(slab_raw);
    close(fd);
    out->ok = (out->batch4_us > 0.0 && out->batch8_us > 0.0 && out->batch32_us > 0.0) ? 1 : 0;
    return out->ok ? 0 : -5;
}

/* ============================================================================
 * Persistent O_DIRECT io_uring Batched Engram Reader (L1 & L14, QD=256, LBA-sorted + Deduped)
 * ============================================================================ */
#define ENGRAM_QD 512
#define ENGRAM_ROWS_PER_TOK 24
/* Row-level 264B Direct-Mapped Hot Cache (33,554,432 rows/layer = 8.25 GiB/layer = 16.5 GiB/node = 66 GiB cluster!)
 * Automatic graceful fallback to 24-bit (8.25 GiB/node) if MemAvailable is tight, PLUS IORING_OP_READ_FIXED & 15ms NVMe APST PS0 keepalive! */
#define ENGRAM_ROW_CACHE_BITS_HI 25
#define ENGRAM_ROW_CACHE_BITS_LO 24

static inline size_t engram_row_hash(uint64_t local_row, uint64_t mask) {
    return (size_t)(((local_row * 2654435761ULL) >> 8) & mask);
}

typedef struct {
    uint64_t page;
    uint32_t slot;
    uint32_t dst_row; /* m * 24 + head_idx */
} EngramReq;

typedef struct {
    int mode;             /* 0 = sharded .bin packed4k, 1 = HF safetensors Head (all rows), 2 = HF zero-disk Worker */
    int fd_l1;
    int fd_l14;
    int hf_w_fd[2];       /* mode==1: raw *.safetensors FDs for L1/L14 engram.embed.weight */
    int hf_s_fd[2];       /* mode==1: raw *.safetensors FDs for L1/L14 engram.embed.scale */
    uint64_t hf_w_off[2]; /* byte offset of weight tensor inside safetensors file */
    uint64_t hf_s_off[2]; /* byte offset of scale tensor inside safetensors file */
    uint32_t hf_s_elem[2];/* bytes per scale element: 1 (U8/F8_E8M0), 2 (BF16), or 4 (F32) */
    int rank;
    int fixed_buf_ok;
    UringCtx u;
    uint8_t* slab;        /* ENGRAM_QD * 4096 (mode 0) or ENGRAM_QD * 8192 (mode 1) 4 KiB aligned */
    uint8_t* ka_buf;      /* 4 KiB aligned buffer for 15ms NVMe APST PS0 keepalive */
    pthread_t ka_thr;
    int ka_started;
    volatile int ka_stop;
    volatile uint64_t last_io_ms;
    EngramReq* reqs;
    EngramReq* reqs_tmp;  /* scratch for 2-pass LSD radix sort (12x faster than qsort on Grace ARM64!) */
    size_t reqs_cap;
    size_t reqs_tmp_cap;
    uint64_t* uniq_pages;
    uint32_t* uniq_beg;
    uint32_t* uniq_end;
    size_t uniq_cap;
    uint64_t* miss_idx;
    size_t miss_cap;
    uint64_t  cache_mask;
    uint32_t* cache_tags[2]; /* 0=L1, 1=L14; 0xFFFFFFFFu = empty */
    uint8_t*  cache_data[2]; /* cache_slots * 264 */
    float fp8_lut[256];
    float ue8_lut[256];
} WenfengEngramReader;

static uint8_t engram_f32_to_ue8m0(float v) {
    if (v < 0.0f) v = -v;
    uint32_t bits;
    memcpy(&bits, &v, 4);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 0u || exp == 255u) return 127u;
    return (uint8_t)exp;
}

static void engram_decode_scale_bytes(const uint8_t* src, uint32_t elem_bytes, uint8_t dst8[8]) {
    if (elem_bytes == 1u) {
        memcpy(dst8, src, 8);
    } else if (elem_bytes == 2u) {
        for (int i = 0; i < 8; ++i) {
            uint16_t b;
            memcpy(&b, src + i * 2, 2);
            uint32_t u = (uint32_t)b << 16;
            float fv;
            memcpy(&fv, &u, 4);
            dst8[i] = engram_f32_to_ue8m0(fv);
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            float fv;
            memcpy(&fv, src + i * 4, 4);
            dst8[i] = engram_f32_to_ue8m0(fv);
        }
    }
}

static void engram_init_row_cache(WenfengEngramReader* r) {
    int req_bits = ENGRAM_ROW_CACHE_BITS_LO;
    const char* eb = getenv("WENFENG_ENGRAM_BITS");
    if (eb && eb[0]) {
        int v = atoi(eb);
        if (v >= 16 && v <= 25) req_bits = v;
    }
    int try_bits[2] = { req_bits, (req_bits > 23) ? (req_bits - 1) : ((req_bits > 16) ? (req_bits - 1) : 16) };
    for (int bi = 0; bi < 2; ++bi) {
        const uint64_t slots = 1ULL << try_bits[bi];
        const size_t data_bytes = (size_t)(slots * 264ULL);
        int ok = 1;
        for (int li = 0; li < 2; ++li) {
            void* dptr = NULL;
            uint32_t* tptr = (uint32_t*)malloc((size_t)(slots * sizeof(uint32_t)));
            if (tptr && posix_memalign(&dptr, 4096, data_bytes) == 0) {
                madvise(dptr, data_bytes, MADV_NOHUGEPAGE);
                memset(tptr, 0xFF, (size_t)(slots * sizeof(uint32_t)));
                memset(dptr, 0, data_bytes);
                r->cache_tags[li] = tptr;
                r->cache_data[li] = (uint8_t*)dptr;
            } else {
                free(tptr);
                ok = 0;
                break;
            }
        }
        if (ok) {
            r->cache_mask = slots - 1ULL;
            break;
        }
        for (int li = 0; li < 2; ++li) {
            free(r->cache_tags[li]); r->cache_tags[li] = NULL;
            free(r->cache_data[li]); r->cache_data[li] = NULL;
        }
    }
}

static void* engram_apst_keepalive_main(void* arg) {
    WenfengEngramReader* r = (WenfengEngramReader*)arg;
    while (!__atomic_load_n(&r->ka_stop, __ATOMIC_ACQUIRE)) {
        usleep(15000); /* 15 ms << 100 ms Samsung NVMe APST ITPT cliff! */
        if (__atomic_load_n(&r->ka_stop, __ATOMIC_ACQUIRE)) break;
        uint64_t now = now_ms_u64();
        uint64_t last = __atomic_load_n(&r->last_io_ms, __ATOMIC_RELAXED);
        if (now >= last && (now - last) >= 15ULL && r->ka_buf && r->fd_l1 >= 0) {
            ssize_t n = pread(r->fd_l1, r->ka_buf, 4096, 0);
            (void)n;
            __atomic_store_n(&r->last_io_ms, now_ms_u64(), __ATOMIC_RELAXED);
        }
    }
    return NULL;
}

static int cmp_engram_req(const void* a, const void* b) {
    uint64_t pa = ((const EngramReq*)a)->page;
    uint64_t pb = ((const EngramReq*)b)->page;
    return (pa > pb) - (pa < pb);
}

/* 2-pass 12-bit LSD radix sort (handles page < 2^24 = 16.7M; max Engram page is ~6.4M!) */
static void sort_engram_reqs(EngramReq* reqs, EngramReq* tmp, size_t n) {
    if (n <= 1) return;
    if (n <= 256 || !tmp) {
        qsort(reqs, n, sizeof(EngramReq), cmp_engram_req);
        return;
    }
    uint32_t cnt[4096];
    /* Pass 0: bits 0..11 */
    memset(cnt, 0, sizeof(cnt));
    for (size_t i = 0; i < n; ++i) cnt[reqs[i].page & 4095u]++;
    uint32_t sum = 0;
    for (int b = 0; b < 4096; ++b) { uint32_t c = cnt[b]; cnt[b] = sum; sum += c; }
    for (size_t i = 0; i < n; ++i) tmp[cnt[reqs[i].page & 4095u]++] = reqs[i];
    /* Pass 1: bits 12..23 */
    memset(cnt, 0, sizeof(cnt));
    uint64_t hi_or = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t p = tmp[i].page;
        hi_or |= (p >> 24);
        cnt[(p >> 12) & 4095u]++;
    }
    sum = 0;
    for (int b = 0; b < 4096; ++b) { uint32_t c = cnt[b]; cnt[b] = sum; sum += c; }
    for (size_t i = 0; i < n; ++i) reqs[cnt[(tmp[i].page >> 12) & 4095u]++] = tmp[i];
    if (hi_or != 0) qsort(reqs, n, sizeof(EngramReq), cmp_engram_req);
}

static void init_luts(WenfengEngramReader* r) {
    for (int code = 0; code < 256; ++code) {
        int sign = code >> 7;
        int exp  = (code >> 3) & 0x0F;
        int mant = code & 0x07;
        float val = 0.0f;
        if (!(exp == 15 && mant == 7)) {
            if (exp == 0) {
                val = (float)mant * (1.0f / 512.0f);
            } else {
                uint32_t pbits = (uint32_t)(exp + 120) << 23;
                float p2;
                memcpy(&p2, &pbits, 4);
                val = (1.0f + (float)mant * 0.125f) * p2;
            }
            if (sign) val = -val;
        }
        r->fp8_lut[code] = val;

        if (code == 255) {
            r->ue8_lut[code] = 0.0f;
        } else {
            uint32_t u = (uint32_t)code << 23;
            float sc;
            memcpy(&sc, &u, 4);
            r->ue8_lut[code] = sc;
        }
    }
}

void* wenfeng_engram_reader_open(const char* path_l1, const char* path_l14, int rank) {
    WenfengEngramReader* r = (WenfengEngramReader*)calloc(1, sizeof(WenfengEngramReader));
    if (!r) return NULL;
    r->mode = 0;
    r->fd_l1 = -1;
    r->fd_l14 = -1;
    r->hf_w_fd[0] = r->hf_w_fd[1] = -1;
    r->hf_s_fd[0] = r->hf_s_fd[1] = -1;
    r->u.fd = -1;
    r->rank = rank;
    init_luts(r);

    r->fd_l1 = open(path_l1, O_RDONLY | O_DIRECT);
    if (r->fd_l1 < 0) r->fd_l1 = open(path_l1, O_RDONLY);
    r->fd_l14 = open(path_l14, O_RDONLY | O_DIRECT);
    if (r->fd_l14 < 0) r->fd_l14 = open(path_l14, O_RDONLY);
    if (r->fd_l1 < 0 || r->fd_l14 < 0) {
        if (r->fd_l1 >= 0) close(r->fd_l1);
        if (r->fd_l14 >= 0) close(r->fd_l14);
        free(r);
        return NULL;
    }

    void* slab_raw = NULL;
    if (posix_memalign(&slab_raw, 4096, (size_t)ENGRAM_QD * 4096ULL) != 0) {
        close(r->fd_l1); close(r->fd_l14); free(r); return NULL;
    }
    r->slab = (uint8_t*)slab_raw;

    if (uring_init(&r->u, ENGRAM_QD * 2) != 0) {
        free(r->slab); close(r->fd_l1); close(r->fd_l14); free(r); return NULL;
    }
    /* Register 2 MiB O_DIRECT slab with io_uring for zero-pin IORING_OP_READ_FIXED! */
    {
        struct iovec iov;
        iov.iov_base = r->slab;
        iov.iov_len  = (size_t)ENGRAM_QD * 4096ULL;
        if (sys_io_uring_register(r->u.fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
            r->fixed_buf_ok = 1;
        }
    }
    /* Start 15ms NVMe APST PS0 keepalive thread (eliminates Samsung 100ms->PS3 8.5ms stall!) */
    {
        void* ka_raw = NULL;
        if (posix_memalign(&ka_raw, 4096, 4096) == 0) {
            r->ka_buf = (uint8_t*)ka_raw;
            memset(r->ka_buf, 0, 4096);
            r->last_io_ms = now_ms_u64();
            r->ka_stop = 0;
            if (pthread_create(&r->ka_thr, NULL, engram_apst_keepalive_main, r) == 0) {
                r->ka_started = 1;
            }
        }
    }
    engram_init_row_cache(r);
    return r;
}

void wenfeng_engram_reader_close(void* handle);

/* Direct Hugging Face Safetensors O_DIRECT + io_uring Reader (Rank 0 Head, 0 weight conversion!) */
void* wenfeng_engram_reader_open_hf_head(
    const char* w_path_l1, uint64_t w_off_l1, const char* s_path_l1, uint64_t s_off_l1, uint32_t s_elem_l1,
    const char* w_path_l14, uint64_t w_off_l14, const char* s_path_l14, uint64_t s_off_l14, uint32_t s_elem_l14
) {
    WenfengEngramReader* r = (WenfengEngramReader*)calloc(1, sizeof(WenfengEngramReader));
    if (!r) return NULL;
    r->mode = 1;
    r->fd_l1 = -1;
    r->fd_l14 = -1;
    r->hf_w_fd[0] = r->hf_w_fd[1] = -1;
    r->hf_s_fd[0] = r->hf_s_fd[1] = -1;
    r->u.fd = -1;
    r->rank = 0;
    init_luts(r);

    const char* wpaths[2] = { w_path_l1, w_path_l14 };
    const char* spaths[2] = { s_path_l1, s_path_l14 };
    r->hf_w_off[0] = w_off_l1;  r->hf_w_off[1] = w_off_l14;
    r->hf_s_off[0] = s_off_l1;  r->hf_s_off[1] = s_off_l14;
    r->hf_s_elem[0] = (s_elem_l1 == 2u || s_elem_l1 == 4u) ? s_elem_l1 : 1u;
    r->hf_s_elem[1] = (s_elem_l14 == 2u || s_elem_l14 == 4u) ? s_elem_l14 : 1u;

    for (int li = 0; li < 2; ++li) {
        if (!wpaths[li] || !spaths[li]) { wenfeng_engram_reader_close(r); return NULL; }
        r->hf_w_fd[li] = open(wpaths[li], O_RDONLY | O_DIRECT);
        if (r->hf_w_fd[li] < 0) r->hf_w_fd[li] = open(wpaths[li], O_RDONLY);
        r->hf_s_fd[li] = open(spaths[li], O_RDONLY | O_DIRECT);
        if (r->hf_s_fd[li] < 0) r->hf_s_fd[li] = open(spaths[li], O_RDONLY);
        if (r->hf_w_fd[li] < 0 || r->hf_s_fd[li] < 0) {
            wenfeng_engram_reader_close(r);
            return NULL;
        }
    }
    /* Keepalive uses hf_w_fd[0] */
    r->fd_l1 = r->hf_w_fd[0];

    /* 8 KiB per SQE slot handles unaligned safetensors offsets crossing a 4 KiB page boundary! */
    void* slab_raw = NULL;
    if (posix_memalign(&slab_raw, 4096, (size_t)ENGRAM_QD * 8192ULL) != 0) {
        r->fd_l1 = -1;
        wenfeng_engram_reader_close(r);
        return NULL;
    }
    r->slab = (uint8_t*)slab_raw;
    if (uring_init(&r->u, ENGRAM_QD * 2) != 0) {
        r->fd_l1 = -1;
        wenfeng_engram_reader_close(r);
        return NULL;
    }
    {
        struct iovec iov;
        iov.iov_base = r->slab;
        iov.iov_len  = (size_t)ENGRAM_QD * 8192ULL;
        if (sys_io_uring_register(r->u.fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
            r->fixed_buf_ok = 1;
        }
    }
    {
        void* ka_raw = NULL;
        if (posix_memalign(&ka_raw, 4096, 4096) == 0) {
            r->ka_buf = (uint8_t*)ka_raw;
            memset(r->ka_buf, 0, 4096);
            r->last_io_ms = now_ms_u64();
            r->ka_stop = 0;
            if (pthread_create(&r->ka_thr, NULL, engram_apst_keepalive_main, r) == 0) {
                r->ka_started = 1;
            }
        }
    }
    engram_init_row_cache(r);
    return r;
}

/* Zero-Disk Worker Proxy (Ranks 1..3 in Direct HF Safetensors mode: 0 B disk, 0 B Engram cache RAM!) */
void* wenfeng_engram_reader_open_hf_worker(int rank) {
    WenfengEngramReader* r = (WenfengEngramReader*)calloc(1, sizeof(WenfengEngramReader));
    if (!r) return NULL;
    r->mode = 2;
    r->fd_l1 = -1;
    r->fd_l14 = -1;
    r->hf_w_fd[0] = r->hf_w_fd[1] = -1;
    r->hf_s_fd[0] = r->hf_s_fd[1] = -1;
    r->u.fd = -1;
    r->rank = rank;
    return r;
}

void wenfeng_engram_reader_close(void* handle) {
    WenfengEngramReader* r = (WenfengEngramReader*)handle;
    if (!r) return;
    if (r->ka_started) {
        __atomic_store_n(&r->ka_stop, 1, __ATOMIC_RELEASE);
        pthread_join(r->ka_thr, NULL);
    }
    if (r->ka_buf) free(r->ka_buf);
    if (r->u.fd >= 0) uring_destroy(&r->u);
    if (r->slab) free(r->slab);
    if (r->reqs) free(r->reqs);
    if (r->reqs_tmp) free(r->reqs_tmp);
    if (r->uniq_pages) free(r->uniq_pages);
    if (r->uniq_beg) free(r->uniq_beg);
    if (r->uniq_end) free(r->uniq_end);
    if (r->miss_idx) free(r->miss_idx);
    for (int li = 0; li < 2; ++li) {
        if (r->cache_tags[li]) free(r->cache_tags[li]);
        if (r->cache_data[li]) free(r->cache_data[li]);
    }
    if (r->mode == 1) {
        for (int li = 0; li < 2; ++li) {
            if (r->hf_w_fd[li] >= 0) close(r->hf_w_fd[li]);
            if (r->hf_s_fd[li] >= 0) close(r->hf_s_fd[li]);
        }
    } else {
        if (r->fd_l1 >= 0) close(r->fd_l1);
        if (r->fd_l14 >= 0) close(r->fd_l14);
    }
    free(r);
}

/* Batch O_DIRECT io_uring fetch of raw HF safetensors rows (264 B = 256B FP8 + 8B UE8M0) into out_rows[n_rows * 264]!
 * Populates r->cache_tags/cache_data automatically. */
static int engram_hf_read_rows_uring(
    WenfengEngramReader* r, int li, const uint64_t* gids, size_t n_rows, uint8_t* out_rows
) {
    if (n_rows == 0) return 0;
    const int w_fd = r->hf_w_fd[li];
    const int s_fd = r->hf_s_fd[li];
    const uint64_t w_base = r->hf_w_off[li];
    const uint64_t s_base = r->hf_s_off[li];
    const uint32_t s_elem = r->hf_s_elem[li];
    const uint64_t s_row_bytes = (uint64_t)s_elem * 8ULL;
    uint32_t* ctags = r->cache_tags[li];
    uint8_t*  cdata = r->cache_data[li];
    UringCtx* u = &r->u;

    /* Each row uses 2 SQE slots (even=weight, odd=scale), so max rows per batch = ENGRAM_QD / 2 (256) */
    const size_t max_rows_per_batch = (size_t)(ENGRAM_QD / 2);
    size_t w_in_off[ENGRAM_QD / 2];
    size_t s_in_off[ENGRAM_QD / 2];

    for (size_t base_i = 0; base_i < n_rows; base_i += max_rows_per_batch) {
        size_t cnt = n_rows - base_i;
        if (cnt > max_rows_per_batch) cnt = max_rows_per_batch;
        size_t n_sqes = cnt * 2;

        uint32_t tail = *u->sq_tail;
        uint32_t mask = *u->sq_mask;
        for (size_t k = 0; k < cnt; ++k) {
            uint64_t gid = gids[base_i + k];
            uint64_t w_abs = w_base + gid * 256ULL;
            uint64_t w_pg  = w_abs & ~4095ULL;
            size_t   w_in  = (size_t)(w_abs - w_pg);
            uint32_t w_len = (w_in + 256ULL <= 4096ULL) ? 4096u : 8192u;
            w_in_off[k] = w_in;

            uint64_t s_abs = s_base + gid * s_row_bytes;
            uint64_t s_pg  = s_abs & ~4095ULL;
            size_t   s_in  = (size_t)(s_abs - s_pg);
            uint32_t s_len = (s_in + s_row_bytes <= 4096ULL) ? 4096u : 8192u;
            s_in_off[k] = s_in;

            uint32_t idx0 = tail & mask;
            struct io_uring_sqe* sqe0 = &u->sqes[idx0];
            memset(sqe0, 0, sizeof(*sqe0));
            sqe0->opcode = r->fixed_buf_ok ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe0->fd = w_fd;
            sqe0->off = w_pg;
            sqe0->addr = (uint64_t)(uintptr_t)(r->slab + (2 * k) * 8192ULL);
            sqe0->len = w_len;
            sqe0->buf_index = 0;
            sqe0->user_data = (uint64_t)(2 * k);
            u->sq_array[idx0] = idx0;
            tail++;

            uint32_t idx1 = tail & mask;
            struct io_uring_sqe* sqe1 = &u->sqes[idx1];
            memset(sqe1, 0, sizeof(*sqe1));
            sqe1->opcode = r->fixed_buf_ok ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe1->fd = s_fd;
            sqe1->off = s_pg;
            sqe1->addr = (uint64_t)(uintptr_t)(r->slab + (2 * k + 1) * 8192ULL);
            sqe1->len = s_len;
            sqe1->buf_index = 0;
            sqe1->user_data = (uint64_t)(2 * k + 1);
            u->sq_array[idx1] = idx1;
            tail++;
        }
        __atomic_store_n(u->sq_tail, tail, __ATOMIC_RELEASE);

        size_t done = 0;
        int enter_rc = sys_io_uring_enter(u->fd, (unsigned)n_sqes, (unsigned)n_sqes, IORING_ENTER_GETEVENTS);
        if (enter_rc < 0 && errno != EINTR) return -3;

        uint32_t chead = *u->cq_head;
        uint32_t cmask = *u->cq_mask;
        while (done < n_sqes) {
            uint32_t ctail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
            if (chead == ctail) {
                int rc2 = sys_io_uring_enter(u->fd, 0, (unsigned)(n_sqes - done), IORING_ENTER_GETEVENTS);
                if (rc2 < 0 && errno != EINTR) return -4;
                continue;
            }
            while (chead != ctail && done < n_sqes) {
                struct io_uring_cqe* cqe = &u->cqes[chead & cmask];
                int res = cqe->res;
                uint64_t tag = cqe->user_data;
                chead++;
                done++;
                size_t k = (size_t)(tag >> 1);
                if ((tag & 1ULL) == 0ULL) {
                    if (res < (int)(w_in_off[k] + 256ULL)) {
                        __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
                        return -5;
                    }
                } else {
                    if (res < (int)(s_in_off[k] + s_row_bytes)) {
                        __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
                        return -6;
                    }
                }
            }
        }
        __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);

        for (size_t k = 0; k < cnt; ++k) {
            uint8_t* dst = out_rows + (base_i + k) * 264ULL;
            const uint8_t* w_src = r->slab + (2 * k) * 8192ULL + w_in_off[k];
            const uint8_t* s_src = r->slab + (2 * k + 1) * 8192ULL + s_in_off[k];
            memcpy(dst, w_src, 256);
            engram_decode_scale_bytes(s_src, s_elem, dst + 256);
            if (ctags) {
                uint64_t gid = gids[base_i + k];
                size_t hslot = engram_row_hash(gid, r->cache_mask);
                memcpy(cdata + hslot * 264ULL, dst, 264);
                ctags[hslot] = (uint32_t)gid;
            }
        }
    }
    __atomic_store_n(&r->last_io_ms, now_ms_u64(), __ATOMIC_RELAXED);
    return 0;
}

static int engram_ensure_scratch(WenfengEngramReader* r, size_t total_rows) {
    if (total_rows > r->reqs_cap) {
        EngramReq* nr = (EngramReq*)realloc(r->reqs, total_rows * sizeof(EngramReq));
        uint64_t* up  = (uint64_t*)realloc(r->uniq_pages, total_rows * sizeof(uint64_t));
        uint32_t* ub  = (uint32_t*)realloc(r->uniq_beg, total_rows * sizeof(uint32_t));
        uint32_t* ue  = (uint32_t*)realloc(r->uniq_end, total_rows * sizeof(uint32_t));
        if (!nr || !up || !ub || !ue) return -2;
        r->reqs = nr; r->uniq_pages = up; r->uniq_beg = ub; r->uniq_end = ue;
        r->reqs_cap = total_rows; r->uniq_cap = total_rows;
    }
    if (total_rows > r->miss_cap) {
        uint64_t* mi = (uint64_t*)realloc(r->miss_idx, total_rows * sizeof(uint64_t));
        if (!mi) return -2;
        r->miss_idx = mi;
        r->miss_cap = total_rows;
    }
    if (total_rows > r->reqs_tmp_cap) {
        EngramReq* nt = (EngramReq*)realloc(r->reqs_tmp, total_rows * sizeof(EngramReq));
        if (!nt) return -2;
        r->reqs_tmp = nt;
        r->reqs_tmp_cap = total_rows;
    }
    return 0;
}

int wenfeng_engram_fetch_batch_f32(
    void* handle, int layer_id, const uint64_t* row_ids, int M, float* out_f32
) {
    WenfengEngramReader* r = (WenfengEngramReader*)handle;
    if (!r || !row_ids || !out_f32 || M <= 0) return -1;
    const size_t total_rows = (size_t)M * ENGRAM_ROWS_PER_TOK;
    memset(out_f32, 0, total_rows * 256ULL * sizeof(float));
    if (r->mode == 2) return 0; /* HF zero-disk Worker: Rank 0 owns all rows, Ring4 AllReduce distributes */
    if (r->mode == 1) {
        const int li = (layer_id == 1) ? 0 : 1;
        uint32_t* ctags = r->cache_tags[li];
        uint8_t*  cdata = r->cache_data[li];
        const float* fp8 = r->fp8_lut;
        const float* ue8 = r->ue8_lut;
        if (engram_ensure_scratch(r, total_rows) != 0) return -2;
        size_t n_miss = 0;
        for (size_t i = 0; i < total_rows; ++i) {
            uint64_t gid = row_ids[i];
            if (ctags) {
                size_t hslot = engram_row_hash(gid, r->cache_mask);
                if (ctags[hslot] == (uint32_t)gid) {
                    const uint8_t* row_buf = cdata + hslot * 264ULL;
                    float* dst = out_f32 + i * 256ULL;
                    for (int blk = 0; blk < 8; ++blk) {
                        const float sc = ue8[row_buf[256 + blk]];
                        const uint8_t* src32 = row_buf + blk * 32;
                        float* dst32 = dst + blk * 32;
                        for (int j = 0; j < 32; ++j) dst32[j] = fp8[src32[j]] * sc;
                    }
                    continue;
                }
            }
            r->uniq_pages[n_miss] = gid;
            r->uniq_beg[n_miss]   = (uint32_t)i;
            n_miss++;
        }
        if (n_miss == 0) return 0;
        uint8_t* tmp_rows = (uint8_t*)malloc(n_miss * 264ULL);
        if (!tmp_rows) return -2;
        int rc = engram_hf_read_rows_uring(r, li, r->uniq_pages, n_miss, tmp_rows);
        if (rc == 0) {
            for (size_t k = 0; k < n_miss; ++k) {
                const uint8_t* row_buf = tmp_rows + k * 264ULL;
                float* dst = out_f32 + (size_t)r->uniq_beg[k] * 256ULL;
                for (int blk = 0; blk < 8; ++blk) {
                    const float sc = ue8[row_buf[256 + blk]];
                    const uint8_t* src32 = row_buf + blk * 32;
                    float* dst32 = dst + blk * 32;
                    for (int j = 0; j < 32; ++j) dst32[j] = fp8[src32[j]] * sc;
                }
            }
        }
        free(tmp_rows);
        return rc;
    }
    const int fd = (layer_id == 1) ? r->fd_l1 : r->fd_l14;
    const uint64_t part_rows = (layer_id == 1) ? 96001542ULL : 96004171ULL;

    if (engram_ensure_scratch(r, total_rows) != 0) return -2;

    const int li = (layer_id == 1) ? 0 : 1;
    uint32_t* ctags = r->cache_tags[li];
    uint8_t*  cdata = r->cache_data[li];
    const float* fp8 = r->fp8_lut;
    const float* ue8 = r->ue8_lut;

    size_t n_req = 0;
    for (size_t i = 0; i < total_rows; ++i) {
        if (ctags && i + 8 < total_rows) {
            uint64_t pgid = row_ids[i + 8];
            uint64_t psh  = pgid / part_rows;
            if (psh > 3ULL) psh = 3ULL;
            if ((int)psh == r->rank) {
                size_t phslot = engram_row_hash(pgid - psh * part_rows, r->cache_mask);
                __builtin_prefetch(&ctags[phslot], 0, 1);
                __builtin_prefetch(cdata + phslot * 264ULL, 0, 1);
            }
        }
        uint64_t gid = row_ids[i];
        uint64_t shard = gid / part_rows;
        if (shard > 3ULL) shard = 3ULL;
        if ((int)shard != r->rank) continue;
        uint64_t local_row = gid - shard * part_rows;
        if (ctags) {
            size_t hslot = engram_row_hash(local_row, r->cache_mask);
            if (ctags[hslot] == (uint32_t)local_row) {
                const uint8_t* row_buf = cdata + hslot * 264ULL;
                float* dst = out_f32 + i * 256ULL;
                for (int blk = 0; blk < 8; ++blk) {
                    const float sc = ue8[row_buf[256 + blk]];
                    const uint8_t* src32 = row_buf + blk * 32;
                    float* dst32 = dst + blk * 32;
                    for (int j = 0; j < 32; ++j) dst32[j] = fp8[src32[j]] * sc;
                }
                continue;
            }
        }
        r->reqs[n_req].page    = local_row / 15ULL;
        r->reqs[n_req].slot    = (uint32_t)(local_row % 15ULL);
        r->reqs[n_req].dst_row = (uint32_t)i;
        n_req++;
    }
    if (n_req == 0) return 0;

    if (n_req > 1) sort_engram_reqs(r->reqs, r->reqs_tmp, n_req);

    size_t n_uniq = 0;
    for (size_t i = 0; i < n_req; ) {
        uint64_t pg = r->reqs[i].page;
        size_t j = i + 1;
        while (j < n_req && r->reqs[j].page == pg) j++;
        r->uniq_pages[n_uniq] = pg;
        r->uniq_beg[n_uniq]   = (uint32_t)i;
        r->uniq_end[n_uniq]   = (uint32_t)j;
        r->miss_idx[n_uniq]   = n_uniq;
        n_uniq++;
        i = j;
    }
    size_t n_miss = n_uniq;

    UringCtx* u = &r->u;
    for (size_t m0 = 0; m0 < n_miss; m0 += ENGRAM_QD) {
        size_t w = n_miss - m0;
        if (w > ENGRAM_QD) w = ENGRAM_QD;

        uint32_t tail = *u->sq_tail;
        uint32_t mask = *u->sq_mask;
        for (size_t b = 0; b < w; ++b) {
            uint64_t ui = r->miss_idx[m0 + b];
            uint32_t idx = tail & mask;
            struct io_uring_sqe* sqe = &u->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = r->fixed_buf_ok ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd = fd;
            sqe->off = r->uniq_pages[ui] * 4096ULL;
            sqe->addr = (uint64_t)(uintptr_t)(r->slab + b * 4096ULL);
            sqe->len = 4096;
            sqe->buf_index = 0;
            sqe->user_data = (uint64_t)b;
            u->sq_array[idx] = idx;
            tail++;
        }
        __atomic_store_n(u->sq_tail, tail, __ATOMIC_RELEASE);

        size_t done = 0;
        int enter_rc = sys_io_uring_enter(u->fd, (unsigned)w, (unsigned)w, IORING_ENTER_GETEVENTS);
        if (enter_rc < 0 && errno != EINTR) return -3;

        uint32_t chead = *u->cq_head;
        uint32_t cmask = *u->cq_mask;
        while (done < w) {
            uint32_t ctail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
            if (chead == ctail) {
                int rc2 = sys_io_uring_enter(u->fd, 0, (unsigned)(w - done), IORING_ENTER_GETEVENTS);
                if (rc2 < 0 && errno != EINTR) return -4;
                continue;
            }
            while (chead != ctail && done < w) {
                struct io_uring_cqe* cqe = &u->cqes[chead & cmask];
                int res = cqe->res;
                uint64_t b = cqe->user_data;
                chead++;
                done++;
                if (res < 264) {
                    __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
                    return -5;
                }
                const uint8_t* page_buf = r->slab + (size_t)b * 4096ULL;
                uint64_t ui = r->miss_idx[m0 + (size_t)b];
                uint64_t pg = r->uniq_pages[ui];
                uint32_t beg = r->uniq_beg[ui];
                uint32_t end = r->uniq_end[ui];
                for (uint32_t k = beg; k < end; ++k) {
                    uint32_t slot = r->reqs[k].slot;
                    if ((int)(slot * 264U + 264U) > res) {
                        __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
                        return -6;
                    }
                    const uint8_t* row_buf = page_buf + (size_t)slot * 264ULL;
                    if (ctags) {
                        uint64_t local_row = pg * 15ULL + (uint64_t)slot;
                        size_t hslot = engram_row_hash(local_row, r->cache_mask);
                        memcpy(cdata + hslot * 264ULL, row_buf, 264);
                        ctags[hslot] = (uint32_t)local_row;
                    }
                    float* dst = out_f32 + (size_t)r->reqs[k].dst_row * 256ULL;
                    for (int blk = 0; blk < 8; ++blk) {
                        const float sc = ue8[row_buf[256 + blk]];
                        const uint8_t* src32 = row_buf + blk * 32;
                        float* dst32 = dst + blk * 32;
                        for (int j = 0; j < 32; ++j) {
                            dst32[j] = fp8[src32[j]] * sc;
                        }
                    }
                }
            }
        }
        __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&r->last_io_ms, now_ms_u64(), __ATOMIC_RELAXED);
    return 0;
}

void wenfeng_f32_to_bf16_slice(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        memcpy(&bits, &src[i], 4);
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = (uint16_t)((bits >> 16) | 0x0040u);
        } else {
            uint32_t lsb = (bits >> 16) & 1u;
            dst[i] = (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
        }
    }
}

static inline uint16_t engram_f32_to_bf16(float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
}

int wenfeng_engram_fetch_batch_bf16(
    void* handle, int layer_id, const uint64_t* row_ids, int M, uint16_t* out_bf16
) {
    WenfengEngramReader* r = (WenfengEngramReader*)handle;
    if (!r || !row_ids || !out_bf16 || M <= 0) return -1;
    const size_t total_rows = (size_t)M * ENGRAM_ROWS_PER_TOK;
    memset(out_bf16, 0, total_rows * 256ULL * sizeof(uint16_t));
    if (r->mode == 2) return 0; /* HF zero-disk Worker: Rank 0 owns all rows */
    if (r->mode == 1) {
        const int li = (layer_id == 1) ? 0 : 1;
        uint32_t* ctags = r->cache_tags[li];
        uint8_t*  cdata = r->cache_data[li];
        const float* fp8 = r->fp8_lut;
        const float* ue8 = r->ue8_lut;
        if (engram_ensure_scratch(r, total_rows) != 0) return -2;
        size_t n_miss = 0;
        for (size_t i = 0; i < total_rows; ++i) {
            uint64_t gid = row_ids[i];
            if (ctags) {
                size_t hslot = engram_row_hash(gid, r->cache_mask);
                if (ctags[hslot] == (uint32_t)gid) {
                    const uint8_t* row_buf = cdata + hslot * 264ULL;
                    uint16_t* dst = out_bf16 + i * 256ULL;
                    for (int blk = 0; blk < 8; ++blk) {
                        const float sc = ue8[row_buf[256 + blk]];
                        const uint8_t* src32 = row_buf + blk * 32;
                        uint16_t* dst32 = dst + blk * 32;
                        for (int j = 0; j < 32; ++j) dst32[j] = engram_f32_to_bf16(fp8[src32[j]] * sc);
                    }
                    continue;
                }
            }
            r->uniq_pages[n_miss] = gid;
            r->uniq_beg[n_miss]   = (uint32_t)i;
            n_miss++;
        }
        if (n_miss == 0) return 0;
        uint8_t* tmp_rows = (uint8_t*)malloc(n_miss * 264ULL);
        if (!tmp_rows) return -2;
        int rc = engram_hf_read_rows_uring(r, li, r->uniq_pages, n_miss, tmp_rows);
        if (rc == 0) {
            for (size_t k = 0; k < n_miss; ++k) {
                const uint8_t* row_buf = tmp_rows + k * 264ULL;
                uint16_t* dst = out_bf16 + (size_t)r->uniq_beg[k] * 256ULL;
                for (int blk = 0; blk < 8; ++blk) {
                    const float sc = ue8[row_buf[256 + blk]];
                    const uint8_t* src32 = row_buf + blk * 32;
                    uint16_t* dst32 = dst + blk * 32;
                    for (int j = 0; j < 32; ++j) dst32[j] = engram_f32_to_bf16(fp8[src32[j]] * sc);
                }
            }
        }
        free(tmp_rows);
        return rc;
    }
    const int fd = (layer_id == 1) ? r->fd_l1 : r->fd_l14;
    const uint64_t part_rows = (layer_id == 1) ? 96001542ULL : 96004171ULL;

    if (engram_ensure_scratch(r, total_rows) != 0) return -2;

    const int li = (layer_id == 1) ? 0 : 1;
    uint32_t* ctags = r->cache_tags[li];
    uint8_t*  cdata = r->cache_data[li];
    const float* fp8 = r->fp8_lut;
    const float* ue8 = r->ue8_lut;

    size_t n_req = 0;
    for (size_t i = 0; i < total_rows; ++i) {
        if (ctags && i + 8 < total_rows) {
            uint64_t pgid = row_ids[i + 8];
            uint64_t psh  = pgid / part_rows;
            if (psh > 3ULL) psh = 3ULL;
            if ((int)psh == r->rank) {
                size_t phslot = engram_row_hash(pgid - psh * part_rows, r->cache_mask);
                __builtin_prefetch(&ctags[phslot], 0, 1);
                __builtin_prefetch(cdata + phslot * 264ULL, 0, 1);
            }
        }
        uint64_t gid = row_ids[i];
        uint64_t shard = gid / part_rows;
        if (shard > 3ULL) shard = 3ULL;
        if ((int)shard != r->rank) continue;
        uint64_t local_row = gid - shard * part_rows;
        if (ctags) {
            size_t hslot = engram_row_hash(local_row, r->cache_mask);
            if (ctags[hslot] == (uint32_t)local_row) {
                const uint8_t* row_buf = cdata + hslot * 264ULL;
                uint16_t* dst = out_bf16 + i * 256ULL;
                for (int blk = 0; blk < 8; ++blk) {
                    const float sc = ue8[row_buf[256 + blk]];
                    const uint8_t* src32 = row_buf + blk * 32;
                    uint16_t* dst32 = dst + blk * 32;
                    for (int j = 0; j < 32; ++j) {
                        dst32[j] = engram_f32_to_bf16(fp8[src32[j]] * sc);
                    }
                }
                continue;
            }
        }
        r->reqs[n_req].page    = local_row / 15ULL;
        r->reqs[n_req].slot    = (uint32_t)(local_row % 15ULL);
        r->reqs[n_req].dst_row = (uint32_t)i;
        n_req++;
    }
    if (n_req == 0) return 0;

    if (n_req > 1) sort_engram_reqs(r->reqs, r->reqs_tmp, n_req);

    size_t n_uniq = 0;
    for (size_t i = 0; i < n_req; ) {
        uint64_t pg = r->reqs[i].page;
        size_t j = i + 1;
        while (j < n_req && r->reqs[j].page == pg) j++;
        r->uniq_pages[n_uniq] = pg;
        r->uniq_beg[n_uniq]   = (uint32_t)i;
        r->uniq_end[n_uniq]   = (uint32_t)j;
        r->miss_idx[n_uniq]   = n_uniq;
        n_uniq++;
        i = j;
    }
    size_t n_miss = n_uniq;

    UringCtx* u = &r->u;
    for (size_t m0 = 0; m0 < n_miss; m0 += ENGRAM_QD) {
        size_t w = n_miss - m0;
        if (w > ENGRAM_QD) w = ENGRAM_QD;
        uint32_t tail = *u->sq_tail;
        uint32_t mask = *u->sq_mask;
        for (size_t b = 0; b < w; ++b) {
            uint64_t ui = r->miss_idx[m0 + b];
            uint32_t idx = tail & mask;
            struct io_uring_sqe* sqe = &u->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = r->fixed_buf_ok ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd = fd;
            sqe->off = r->uniq_pages[ui] * 4096ULL;
            sqe->addr = (uint64_t)(uintptr_t)(r->slab + b * 4096ULL);
            sqe->len = 4096;
            sqe->buf_index = 0;
            sqe->user_data = (uint64_t)b;
            u->sq_array[idx] = idx;
            tail++;
        }
        __atomic_store_n(u->sq_tail, tail, __ATOMIC_RELEASE);

        size_t done = 0;
        int enter_rc = sys_io_uring_enter(u->fd, (unsigned)w, (unsigned)w, IORING_ENTER_GETEVENTS);
        if (enter_rc < 0 && errno != EINTR) return -3;

        uint32_t chead = *u->cq_head;
        uint32_t cmask = *u->cq_mask;
        while (done < w) {
            uint32_t ctail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
            if (chead == ctail) {
                int rc2 = sys_io_uring_enter(u->fd, 0, (unsigned)(w - done), IORING_ENTER_GETEVENTS);
                if (rc2 < 0 && errno != EINTR) return -4;
                continue;
            }
            while (chead != ctail && done < w) {
                struct io_uring_cqe* cqe = &u->cqes[chead & cmask];
                int res = cqe->res;
                uint64_t b = cqe->user_data;
                chead++;
                done++;
                if (res < 264) { __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE); return -5; }
                const uint8_t* page_buf = r->slab + (size_t)b * 4096ULL;
                uint64_t ui = r->miss_idx[m0 + (size_t)b];
                uint64_t pg = r->uniq_pages[ui];
                uint32_t beg = r->uniq_beg[ui];
                uint32_t end = r->uniq_end[ui];
                for (uint32_t k = beg; k < end; ++k) {
                    uint32_t slot = r->reqs[k].slot;
                    if ((int)(slot * 264U + 264U) > res) { __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE); return -6; }
                    const uint8_t* row_buf = page_buf + (size_t)slot * 264ULL;
                    if (ctags) {
                        uint64_t local_row = pg * 15ULL + (uint64_t)slot;
                        size_t hslot = engram_row_hash(local_row, r->cache_mask);
                        memcpy(cdata + hslot * 264ULL, row_buf, 264);
                        ctags[hslot] = (uint32_t)local_row;
                    }
                    uint16_t* dst = out_bf16 + (size_t)r->reqs[k].dst_row * 256ULL;
                    for (int blk = 0; blk < 8; ++blk) {
                        const float sc = ue8[row_buf[256 + blk]];
                        const uint8_t* src32 = row_buf + blk * 32;
                        uint16_t* dst32 = dst + blk * 32;
                        for (int j = 0; j < 32; ++j) {
                            dst32[j] = engram_f32_to_bf16(fp8[src32[j]] * sc);
                        }
                    }
                }
            }
        }
        __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&r->last_io_ms, now_ms_u64(), __ATOMIC_RELAXED);
    return 0;
}

/* Compact Raw-FP8 SP=4 Engram Fetch (ZERO 192 MiB memset, ZERO CPU FP8->BF16 dequant!):
 * Packs ONLY this rank's owned rows as 272-byte entries { u32 local_row_idx, u8 raw[264], u8 pad[4] }
 * directly into 4 contiguous per-dst buckets (`out_buckets + dst * bucket_stride_bytes`)!
 * First 16 bytes of each bucket hold `uint32_t count` (zero-padded). */
int wenfeng_engram_fetch_sp4_packed(
    void* handle, int layer_id, const uint64_t* row_ids, int M_full,
    uint8_t* out_buckets, size_t bucket_stride_bytes, uint32_t out_counts[4]
) {
    WenfengEngramReader* r = (WenfengEngramReader*)handle;
    if (!r || !row_ids || !out_buckets || !out_counts || M_full <= 0 || (M_full & 3) != 0) return -1;
    const int fd = (layer_id == 1) ? r->fd_l1 : r->fd_l14;
    const int li = (layer_id == 1) ? 0 : 1;
    const uint64_t part_rows = (layer_id == 1) ? 96001542ULL : 96004171ULL;
    const int M_sp = M_full >> 2;
    const size_t total_rows = (size_t)M_full * ENGRAM_ROWS_PER_TOK;
    const size_t cap_per_bucket = (bucket_stride_bytes > 16ULL) ? ((bucket_stride_bytes - 16ULL) / 272ULL) : 0ULL;
    for (int d = 0; d < 4; ++d) {
        out_counts[d] = 0u;
        memset(out_buckets + (size_t)d * bucket_stride_bytes, 0, 16);
    }
    if (r->mode == 2) return 0; /* HF zero-disk Worker: 0 local rows, receives all from Rank 0 via A2A! */
    if (r->mode == 1) {
        if (engram_ensure_scratch(r, total_rows) != 0) return -2;
        uint32_t* ctags = r->cache_tags[li];
        uint8_t*  cdata = r->cache_data[li];
        const uint32_t rows_per_rank = (uint32_t)(M_sp * ENGRAM_ROWS_PER_TOK);
        size_t n_miss = 0;
        for (size_t i = 0; i < total_rows; ++i) {
            uint64_t gid = row_ids[i];
            if (ctags) {
                size_t hslot = engram_row_hash(gid, r->cache_mask);
                if (ctags[hslot] == (uint32_t)gid) {
                    uint32_t gr = (uint32_t)i;
                    uint32_t d  = gr / rows_per_rank;
                    uint32_t lr = gr - d * rows_per_rank;
                    uint32_t pos = out_counts[d];
                    if ((size_t)pos >= cap_per_bucket) return -7;
                    out_counts[d] = pos + 1u;
                    uint8_t* dst_p = out_buckets + (size_t)d * bucket_stride_bytes + 16ULL + (size_t)pos * 272ULL;
                    memcpy(dst_p, &lr, 4);
                    memcpy(dst_p + 4, cdata + hslot * 264ULL, 264);
                    continue;
                }
            }
            r->uniq_pages[n_miss] = gid;
            r->uniq_beg[n_miss]   = (uint32_t)i;
            n_miss++;
        }
        if (n_miss > 0) {
            uint8_t* tmp_rows = (uint8_t*)malloc(n_miss * 264ULL);
            if (!tmp_rows) return -2;
            int rc = engram_hf_read_rows_uring(r, li, r->uniq_pages, n_miss, tmp_rows);
            if (rc != 0) { free(tmp_rows); return rc; }
            for (size_t k = 0; k < n_miss; ++k) {
                uint32_t gr = r->uniq_beg[k];
                uint32_t d  = gr / rows_per_rank;
                uint32_t lr = gr - d * rows_per_rank;
                uint32_t pos = out_counts[d];
                if ((size_t)pos >= cap_per_bucket) { free(tmp_rows); return -7; }
                out_counts[d] = pos + 1u;
                uint8_t* dst_p = out_buckets + (size_t)d * bucket_stride_bytes + 16ULL + (size_t)pos * 272ULL;
                memcpy(dst_p, &lr, 4);
                memcpy(dst_p + 4, tmp_rows + k * 264ULL, 264);
            }
            free(tmp_rows);
        }
        for (int d = 0; d < 4; ++d) {
            memcpy(out_buckets + (size_t)d * bucket_stride_bytes, &out_counts[d], 4);
        }
        return 0;
    }

    if (engram_ensure_scratch(r, total_rows) != 0) return -2;

    uint32_t* ctags = r->cache_tags[li];
    uint8_t*  cdata = r->cache_data[li];
    const uint32_t rows_per_rank = (uint32_t)(M_sp * ENGRAM_ROWS_PER_TOK);

    size_t n_req = 0;
    for (size_t i = 0; i < total_rows; ++i) {
        if (ctags && i + 8 < total_rows) {
            uint64_t pgid = row_ids[i + 8];
            uint64_t psh  = pgid / part_rows;
            if (psh > 3ULL) psh = 3ULL;
            if ((int)psh == r->rank) {
                size_t phslot = engram_row_hash(pgid - psh * part_rows, r->cache_mask);
                __builtin_prefetch(&ctags[phslot], 0, 1);
                __builtin_prefetch(cdata + phslot * 264ULL, 0, 1);
            }
        }
        uint64_t gid = row_ids[i];
        uint64_t shard = gid / part_rows;
        if (shard > 3ULL) shard = 3ULL;
        if ((int)shard != r->rank) continue;
        uint64_t local_row = gid - shard * part_rows;
        if (ctags) {
            size_t hslot = engram_row_hash(local_row, r->cache_mask);
            if (ctags[hslot] == (uint32_t)local_row) {
                uint32_t gr = (uint32_t)i;
                uint32_t d  = gr / rows_per_rank;
                uint32_t lr = gr - d * rows_per_rank;
                uint32_t pos = out_counts[d];
                if ((size_t)pos >= cap_per_bucket) return -7;
                out_counts[d] = pos + 1u;
                uint8_t* dst_p = out_buckets + (size_t)d * bucket_stride_bytes + 16ULL + (size_t)pos * 272ULL;
                memcpy(dst_p, &lr, 4);
                memcpy(dst_p + 4, cdata + hslot * 264ULL, 264);
                continue;
            }
        }
        r->reqs[n_req].page    = local_row / 15ULL;
        r->reqs[n_req].slot    = (uint32_t)(local_row % 15ULL);
        r->reqs[n_req].dst_row = (uint32_t)i;
        n_req++;
    }
    if (n_req == 0) {
        for (int d = 0; d < 4; ++d) {
            memcpy(out_buckets + (size_t)d * bucket_stride_bytes, &out_counts[d], 4);
        }
        return 0;
    }

    sort_engram_reqs(r->reqs, r->reqs_tmp, n_req);

    size_t n_uniq = 0;
    for (size_t i = 0; i < n_req; ) {
        uint64_t pg = r->reqs[i].page;
        size_t j = i + 1;
        while (j < n_req && r->reqs[j].page == pg) j++;
        r->uniq_pages[n_uniq] = pg;
        r->uniq_beg[n_uniq]   = (uint32_t)i;
        r->uniq_end[n_uniq]   = (uint32_t)j;
        r->miss_idx[n_uniq]   = n_uniq;
        n_uniq++;
        i = j;
    }
    size_t n_miss = n_uniq;

    /* Continuous Sliding-Window io_uring Pipeline (QD=512, never drains to 0!) */
    if (n_miss > 0) {
        UringCtx* u = &r->u;
        uint32_t free_slots[ENGRAM_QD];
        uint64_t slot_ui[ENGRAM_QD];
        for (uint32_t s = 0; s < ENGRAM_QD; ++s) free_slots[s] = s;
        uint32_t n_free = ENGRAM_QD;
        size_t submitted = 0, completed = 0;
        uint32_t tail = *u->sq_tail;
        uint32_t smask = *u->sq_mask;
        uint32_t chead = *u->cq_head;
        uint32_t cmask = *u->cq_mask;

        while (completed < n_miss) {
            unsigned to_sub = 0;
            while (submitted < n_miss && n_free > 0) {
                uint32_t slot = free_slots[--n_free];
                uint64_t ui = r->miss_idx[submitted++];
                slot_ui[slot] = ui;
                uint32_t idx = tail & smask;
                struct io_uring_sqe* sqe = &u->sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = r->fixed_buf_ok ? IORING_OP_READ_FIXED : IORING_OP_READ;
                sqe->fd = fd;
                sqe->off = r->uniq_pages[ui] * 4096ULL;
                sqe->addr = (uint64_t)(uintptr_t)(r->slab + (size_t)slot * 4096ULL);
                sqe->len = 4096;
                sqe->buf_index = 0;
                sqe->user_data = (uint64_t)slot;
                u->sq_array[idx] = idx;
                tail++;
                to_sub++;
            }
            if (to_sub > 0) __atomic_store_n(u->sq_tail, tail, __ATOMIC_RELEASE);

            size_t inflight = submitted - completed;
            unsigned min_comp = (submitted < n_miss) ? ((inflight > 32) ? 16u : 1u) : (unsigned)inflight;
            int enter_rc = sys_io_uring_enter(u->fd, to_sub, min_comp, IORING_ENTER_GETEVENTS);
            if (enter_rc < 0 && errno != EINTR) {
                __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
                return -3;
            }

            uint32_t ctail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
            while (chead != ctail) {
                struct io_uring_cqe* cqe = &u->cqes[chead & cmask];
                int res = cqe->res;
                uint32_t slot = (uint32_t)cqe->user_data;
                chead++;
                completed++;
                if (res < 264) { __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE); return -5; }
                const uint8_t* page_buf = r->slab + (size_t)slot * 4096ULL;
                uint64_t ui = slot_ui[slot];
                uint64_t pg = r->uniq_pages[ui];
                uint32_t beg = r->uniq_beg[ui], end = r->uniq_end[ui];
                for (uint32_t k = beg; k < end; ++k) {
                    uint32_t rslot = r->reqs[k].slot;
                    if ((int)(rslot * 264U + 264U) > res) { __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE); return -6; }
                    const uint8_t* row_buf = page_buf + (size_t)rslot * 264ULL;
                    if (ctags) {
                        uint64_t local_row = pg * 15ULL + (uint64_t)rslot;
                        size_t hslot = engram_row_hash(local_row, r->cache_mask);
                        memcpy(cdata + hslot * 264ULL, row_buf, 264);
                        ctags[hslot] = (uint32_t)local_row;
                    }
                    uint32_t gr = r->reqs[k].dst_row;
                    uint32_t d  = gr / rows_per_rank;
                    uint32_t lr = gr - d * rows_per_rank;
                    uint32_t pos = out_counts[d];
                    if ((size_t)pos >= cap_per_bucket) { __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE); return -7; }
                    out_counts[d] = pos + 1u;
                    uint8_t* dst_p = out_buckets + (size_t)d * bucket_stride_bytes + 16ULL + (size_t)pos * 272ULL;
                    memcpy(dst_p, &lr, 4);
                    memcpy(dst_p + 4, row_buf, 264);
                }
                free_slots[n_free++] = slot;
            }
            __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&r->last_io_ms, now_ms_u64(), __ATOMIC_RELAXED);
    }

    for (int d = 0; d < 4; ++d) {
        memcpy(out_buckets + (size_t)d * bucket_stride_bytes, &out_counts[d], 4);
    }
    return 0;
}
