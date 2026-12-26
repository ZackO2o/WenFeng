#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    char     dev_name[64];
    int      active;
    int      mtu_bytes;
    int      link_speed_gbps;
    int      td_supported;
    int      max_inline_data;
    double   loopback_post_us;
} WenfengHcaReport;

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int active_mtu_bytes(enum ibv_mtu m) {
    switch (m) {
        case IBV_MTU_256:  return 256;
        case IBV_MTU_512:  return 512;
        case IBV_MTU_1024: return 1024;
        case IBV_MTU_2048: return 2048;
        case IBV_MTU_4096: return 4096;
        default: return 0;
    }
}

static int probe_env_int(const char* name, int def_val, int min_val, int max_val) {
    const char* raw = getenv(name);
    if (!raw || !raw[0]) return def_val;
    char* end = NULL;
    long v = strtol(raw, &end, 0);
    if (end == raw) return def_val;
    if (v < min_val) v = min_val;
    if (v > max_val) v = max_val;
    return (int)v;
}

static enum ibv_mtu probe_path_mtu(enum ibv_mtu active_mtu) {
    enum ibv_mtu port_mtu = (active_mtu >= IBV_MTU_256 && active_mtu <= IBV_MTU_4096)
        ? active_mtu : IBV_MTU_4096;
    int req_b = probe_env_int("WENFENG_ROCE_MTU", 0, 0, 4096);
    if (req_b <= 0) return port_mtu;
    enum ibv_mtu req = (req_b <= 256) ? IBV_MTU_256 : (req_b <= 512) ? IBV_MTU_512 :
                       (req_b <= 1024) ? IBV_MTU_1024 : (req_b <= 2048) ? IBV_MTU_2048 : IBV_MTU_4096;
    return (req < port_mtu) ? req : port_mtu;
}

/* Safe non-disruptive ConnectX-7 probe:
 *  - Verifies lockless Thread Domain (`ibv_alloc_td` + `ibv_alloc_parent_domain`)
 *  - Verifies `ibv_create_qp_ex` with 924-byte inline payload capability
 *  - Measures real CX-7 hardware loopback RDMA WRITE inline latency (if self-loopback succeeds)
 *    using a brand-new isolated PD/CQ/QP that never touches live engine QPs.
 */
int wenfeng_cx7_probe_hcas(WenfengHcaReport* out, int max_out, int gid_index) {
    int num_devs = 0;
    struct ibv_device** list = ibv_get_device_list(&num_devs);
    if (!list) return -1;

    int written = 0;
    for (int i = 0; i < num_devs && written < max_out; ++i) {
        WenfengHcaReport* rep = &out[written];
        memset(rep, 0, sizeof(*rep));
        snprintf(rep->dev_name, sizeof(rep->dev_name), "%s", ibv_get_device_name(list[i]));
        rep->loopback_post_us = -1.0;

        struct ibv_context* ctx = ibv_open_device(list[i]);
        if (!ctx) {
            written++;
            continue;
        }
        struct ibv_port_attr pattr;
        memset(&pattr, 0, sizeof(pattr));
        if (ibv_query_port(ctx, 1, &pattr) == 0) {
            rep->active = (pattr.state == IBV_PORT_ACTIVE) ? 1 : 0;
            rep->mtu_bytes = active_mtu_bytes(pattr.active_mtu);
            /* Approx link speed from active_width * active_speed */
            int lanes = (pattr.active_width == 1) ? 1 : (pattr.active_width == 2) ? 4 :
                        (pattr.active_width == 4) ? 8 : (pattr.active_width == 8) ? 12 : 2;
            int gbps_lane = (pattr.active_speed >= 128) ? 100 : (pattr.active_speed >= 64) ? 50 :
                            (pattr.active_speed >= 32) ? 25 : 10;
            rep->link_speed_gbps = lanes * gbps_lane;
        }

        struct ibv_pd* base_pd = ibv_alloc_pd(ctx);
        if (base_pd) {
            struct ibv_td_init_attr td_attr;
            memset(&td_attr, 0, sizeof(td_attr));
            struct ibv_td* td = ibv_alloc_td(ctx, &td_attr);
            struct ibv_pd* use_pd = base_pd;
            struct ibv_pd* parent_pd = NULL;
            if (td) {
                struct ibv_parent_domain_init_attr pd_attr;
                memset(&pd_attr, 0, sizeof(pd_attr));
                pd_attr.td = td;
                pd_attr.pd = base_pd;
                parent_pd = ibv_alloc_parent_domain(ctx, &pd_attr);
                if (parent_pd) {
                    rep->td_supported = 1;
                    use_pd = parent_pd;
                }
            }

            struct ibv_cq* cq = ibv_create_cq(ctx, 64, NULL, NULL, 0);
            if (cq) {
                /* Probe maximum inline payload via ibv_create_qp_ex (try 924, 512, 256) */
                const uint32_t try_inline[4] = {924, 512, 256, 64};
                struct ibv_qp* qp = NULL;
                for (int k = 0; k < 4 && !qp; ++k) {
                    struct ibv_qp_init_attr_ex qia;
                    memset(&qia, 0, sizeof(qia));
                    qia.send_cq = cq;
                    qia.recv_cq = cq;
                    qia.qp_type = IBV_QPT_RC;
                    qia.cap.max_send_wr = 32;
                    qia.cap.max_recv_wr = 16;
                    qia.cap.max_send_sge = 1;
                    qia.cap.max_recv_sge = 1;
                    qia.cap.max_inline_data = try_inline[k];
                    qia.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
                    qia.pd = use_pd;
                    qia.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE | IBV_QP_EX_WITH_SEND;
                    qp = ibv_create_qp_ex(ctx, &qia);
                    if (qp) {
                        rep->max_inline_data = (int)qia.cap.max_inline_data;
                    }
                }

                /* Self-loopback RDMA WRITE inline latency benchmark (64B & 256B) */
                if (qp && rep->active) {
                    int eff_gid = gid_index;
                    if (eff_gid < 0) {
                        int max_gid = (pattr.gid_tbl_len > 0 && pattr.gid_tbl_len < 128) ? pattr.gid_tbl_len : 32;
                        int ll_fallback = -1;
                        for (int gi = 0; gi < max_gid; ++gi) {
                            char gpath[256];
                            snprintf(gpath, sizeof(gpath),
                                     "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d",
                                     rep->dev_name, gi);
                            FILE* gf = fopen(gpath, "r");
                            if (!gf) continue;
                            char gbuf[64];
                            memset(gbuf, 0, sizeof(gbuf));
                            size_t gnr = fread(gbuf, 1, sizeof(gbuf) - 1, gf);
                            fclose(gf);
                            if (gnr == 0 || strstr(gbuf, "RoCE v2") == NULL) continue;
                            union ibv_gid tg;
                            if (ibv_query_gid(ctx, 1, gi, &tg) != 0) continue;
                            int v4 = 1;
                            for (int b = 0; b < 10; ++b) if (tg.raw[b] != 0) { v4 = 0; break; }
                            if (v4 && tg.raw[10] == 0xff && tg.raw[11] == 0xff &&
                                (tg.raw[12] | tg.raw[13] | tg.raw[14] | tg.raw[15]) != 0) {
                                /* Prefer routable IPv4 over 169.254.x.x link-local */
                                if (tg.raw[12] == 169 && tg.raw[13] == 254) {
                                    if (ll_fallback < 0) ll_fallback = gi;
                                    continue;
                                }
                                eff_gid = gi;
                                break;
                            }
                        }
                        if (eff_gid < 0 && ll_fallback >= 0) eff_gid = ll_fallback;
                    }
                    union ibv_gid gid;
                    if (eff_gid >= 0 && ibv_query_gid(ctx, 1, eff_gid, &gid) == 0) {
                        struct ibv_qp_attr attr;
                        memset(&attr, 0, sizeof(attr));
                        attr.qp_state = IBV_QPS_INIT;
                        attr.pkey_index = 0;
                        attr.port_num = 1;
                        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
                        int ok = (ibv_modify_qp(qp, &attr,
                            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0);
                        if (ok) {
                            int tc  = probe_env_int("WENFENG_ROCE_TC", 0, 0, 255);
                            int sl  = probe_env_int("WENFENG_ROCE_SL", 0, 0, 7);
                            int hop = probe_env_int("WENFENG_ROCE_HOP_LIMIT", 64, 1, 255);
                            memset(&attr, 0, sizeof(attr));
                            attr.qp_state = IBV_QPS_RTR;
                            attr.path_mtu = probe_path_mtu(pattr.active_mtu);
                            attr.dest_qp_num = qp->qp_num;
                            attr.rq_psn = 0;
                            attr.max_dest_rd_atomic = 1;
                            attr.min_rnr_timer = 12;
                            attr.ah_attr.is_global = 1;
                            attr.ah_attr.port_num = 1;
                            attr.ah_attr.sl = (uint8_t)sl;
                            attr.ah_attr.grh.dgid = gid;
                            attr.ah_attr.grh.sgid_index = (uint8_t)eff_gid;
                            attr.ah_attr.grh.traffic_class = (uint8_t)tc;
                            attr.ah_attr.grh.hop_limit = (uint8_t)hop;
                            ok = (ibv_modify_qp(qp, &attr,
                                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                                IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0);
                        }
                        if (ok) {
                            memset(&attr, 0, sizeof(attr));
                            attr.qp_state = IBV_QPS_RTS;
                            attr.sq_psn = 0;
                            attr.timeout = 10;
                            attr.retry_cnt = 7;
                            attr.rnr_retry = 7;
                            attr.max_rd_atomic = 1;
                            ok = (ibv_modify_qp(qp, &attr,
                                IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0);
                        }
                        if (ok) {
                            void* buf = NULL;
                            if (posix_memalign(&buf, 4096, 4096) == 0) {
                                memset(buf, 0x5A, 4096);
                                struct ibv_mr* mr = ibv_reg_mr(base_pd, buf, 4096,
                                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
                                if (mr) {
                                    struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(qp);
                                    uint32_t msg_sz = (rep->max_inline_data >= 256) ? 256 : 64;
                                    const int WARMUP = 64;
                                    const int ITERS  = 2000;
                                    int bench_ok = 1;
                                    double t0 = 0.0;
                                    for (int it = 0; it < WARMUP + ITERS; ++it) {
                                        if (it == WARMUP) t0 = now_us();
                                        ibv_wr_start(qpx);
                                        qpx->wr_id = (uint64_t)it;
                                        qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
                                        ibv_wr_rdma_write(qpx, mr->rkey, (uintptr_t)buf + 2048);
                                        ibv_wr_set_inline_data(qpx, buf, msg_sz);
                                        if (ibv_wr_complete(qpx) != 0) { bench_ok = 0; break; }
                                        struct ibv_wc wc;
                                        int n = 0;
                                        double deadline = now_us() + 200000.0; /* 200ms safety cap */
                                        while ((n = ibv_poll_cq(cq, 1, &wc)) == 0) {
                                            if (now_us() > deadline) { bench_ok = 0; break; }
                                        }
                                        if (!bench_ok || n < 0 || wc.status != IBV_WC_SUCCESS) {
                                            bench_ok = 0;
                                            break;
                                        }
                                    }
                                    if (bench_ok) {
                                        rep->loopback_post_us = (now_us() - t0) / (double)ITERS;
                                    }
                                    ibv_dereg_mr(mr);
                                }
                                free(buf);
                            }
                        }
                    }
                }
                if (qp) ibv_destroy_qp(qp);
                ibv_destroy_cq(cq);
            }
            if (parent_pd) ibv_dealloc_pd(parent_pd);
            if (td) ibv_dealloc_td(td);
            ibv_dealloc_pd(base_pd);
        }
        ibv_close_device(ctx);
        written++;
    }
    ibv_free_device_list(list);
    return written;
}
