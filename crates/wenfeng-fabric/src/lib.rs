//! `wenfeng-fabric`: Lockless ConnectX-7 Thread Domain (`ibv_alloc_td` + `ibv_create_qp_ex`)
//! 400G switchless RoCEv2 Ring4 transport, 4-node AllReduce/AllGather/2-hop Bcast & HCA probe.

use std::ffi::CString;

#[repr(C)]
#[derive(Debug, Clone)]
pub struct WenfengHcaReport {
    pub dev_name: [u8; 64],
    pub active: i32,
    pub mtu_bytes: i32,
    pub link_speed_gbps: i32,
    pub td_supported: i32,
    pub max_inline_data: i32,
    pub loopback_post_us: f64,
}

impl Default for WenfengHcaReport {
    fn default() -> Self {
        Self {
            dev_name: [0u8; 64],
            active: 0,
            mtu_bytes: 0,
            link_speed_gbps: 0,
            td_supported: 0,
            max_inline_data: 0,
            loopback_post_us: -1.0,
        }
    }
}

impl WenfengHcaReport {
    pub fn name(&self) -> String {
        let nul = self.dev_name.iter().position(|&b| b == 0).unwrap_or(64);
        String::from_utf8_lossy(&self.dev_name[..nul]).into_owned()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Default)]
pub struct WenfengRing4BenchResult {
    pub ok: i32,
    pub rank: i32,
    pub verified: i32,
    pub ar_10k_us: f64,
    pub ar_10k_bidir_us: f64,
    pub ar_10k_inline_us: f64,
    pub ar_80k_us: f64,
    pub ar_320k_us: f64,
    pub ag_16m_ms: f64,
    pub ag_16m_gbps: f64,
    pub ag_16m_bidir_ms: f64,
    pub ag_16m_bidir_gbps: f64,
    pub bcast_10k_us: f64,
}

#[cfg(target_os = "linux")]
extern "C" {
    fn wenfeng_cx7_probe_hcas(out: *mut WenfengHcaReport, max_out: i32, gid_index: i32) -> i32;
    fn wenfeng_run_ring4_bench(
        rank: i32,
        head_ip: *const std::os::raw::c_char,
        port: i32,
        gid_index: i32,
        next0: *const std::os::raw::c_char,
        next1: *const std::os::raw::c_char,
        prev0: *const std::os::raw::c_char,
        prev1: *const std::os::raw::c_char,
        out: *mut WenfengRing4BenchResult,
    ) -> i32;
    fn wenfeng_ring4_open(
        rank: i32,
        head_ip: *const std::os::raw::c_char,
        port: i32,
        gid_index: i32,
        next0: *const std::os::raw::c_char,
        next1: *const std::os::raw::c_char,
        prev0: *const std::os::raw::c_char,
        prev1: *const std::os::raw::c_char,
    ) -> *mut std::ffi::c_void;
    fn wenfeng_ring4_data_ptr(handle: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
    fn wenfeng_ring4_data_bytes(handle: *mut std::ffi::c_void) -> usize;
    fn wenfeng_ring4_allreduce_inplace_f32(handle: *mut std::ffi::c_void, n_floats: usize) -> i32;
    fn wenfeng_ring4_allreduce_inplace_bf16(handle: *mut std::ffi::c_void, n_elems: usize) -> i32;
    fn wenfeng_ring4_allgather4_bf16(handle: *mut std::ffi::c_void, n_elems: usize, buf_idx: i32) -> i32;
    fn wenfeng_ring4_mailbox_serve_ag4(handle: *mut std::ffi::c_void, n_ops: i32) -> i32;
    fn wenfeng_pin_fast_cpu(core_id: i32) -> i32;
    fn wenfeng_ring4_allreduce_f32(handle: *mut std::ffi::c_void, buf: *mut f32, n_floats: usize) -> i32;
    fn wenfeng_ring4_bcast_cmd(handle: *mut std::ffi::c_void, buf: *mut u8, nbytes: usize) -> i32;
    fn wenfeng_ring4_bcast_bytes(handle: *mut std::ffi::c_void, buf: *mut u8, nbytes: usize) -> i32;
    fn wenfeng_ring4_scatter_bytes(
        handle: *mut std::ffi::c_void,
        send_4x: *const u8,
        recv_buf: *mut u8,
        per_rank_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_allgather_bytes(
        handle: *mut std::ffi::c_void,
        send_ptr: *const u8,
        recv_4x_ptr: *mut u8,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_allgather_inplace_bytes(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_reducescatter_inplace_bf16(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        total_elems: usize,
    ) -> i32;
    fn wenfeng_ring4_alltoall_inplace(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_alltoall_zerocopy(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_bcast_from_rank_inplace(
        handle: *mut std::ffi::c_void,
        src_rank: i32,
        byte_off: usize,
        nbytes: usize,
    ) -> i32;
    fn wenfeng_ring4_async_allgather_inplace(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_async_reducescatter_inplace_bf16(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        total_elems: usize,
    ) -> i32;
    fn wenfeng_ring4_async_alltoall_zerocopy(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_async_wait(handle: *mut std::ffi::c_void) -> i32;
    fn wenfeng_ring4_barrier(handle: *mut std::ffi::c_void) -> i32;
    fn wenfeng_ring4_close(handle: *mut std::ffi::c_void);
}

pub fn pin_fast_cpu(core_id: i32) -> i32 {
    #[cfg(target_os = "linux")]
    unsafe { wenfeng_pin_fast_cpu(core_id) }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = core_id;
        0
    }
}

pub fn probe_local_hcas(gid_index: i32) -> Vec<WenfengHcaReport> {
    #[cfg(target_os = "linux")]
    {
        let mut buf = vec![WenfengHcaReport::default(); 16];
        let n = unsafe { wenfeng_cx7_probe_hcas(buf.as_mut_ptr(), 16, gid_index) };
        if n > 0 {
            buf.truncate(n as usize);
            buf
        } else {
            Vec::new()
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = gid_index;
        Vec::new()
    }
}

pub fn run_ring4_bench(
    rank: i32,
    head_ip: &str,
    port: i32,
    gid_index: i32,
    next: (&str, &str),
    prev: (&str, &str),
) -> Result<WenfengRing4BenchResult, i32> {
    #[cfg(target_os = "linux")]
    {
        let c_head = CString::new(head_ip).map_err(|_| -100)?;
        let c_n0 = CString::new(next.0).map_err(|_| -101)?;
        let c_n1 = CString::new(next.1).map_err(|_| -102)?;
        let c_p0 = CString::new(prev.0).map_err(|_| -103)?;
        let c_p1 = CString::new(prev.1).map_err(|_| -104)?;
        let mut res = WenfengRing4BenchResult::default();
        let rc = unsafe {
            wenfeng_run_ring4_bench(
                rank,
                c_head.as_ptr(),
                port,
                gid_index,
                c_n0.as_ptr(),
                c_n1.as_ptr(),
                c_p0.as_ptr(),
                c_p1.as_ptr(),
                &mut res,
            )
        };
        if rc == 0 && res.ok == 1 {
            Ok(res)
        } else {
            Err(rc)
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (rank, head_ip, port, gid_index, next, prev);
        Err(-99)
    }
}

pub struct Ring4Session {
    #[cfg(target_os = "linux")]
    handle: *mut std::ffi::c_void,
    pub rank: i32,
}

impl Ring4Session {
    pub fn open(
        rank: i32,
        head_ip: &str,
        port: i32,
        gid_index: i32,
        next: (&str, &str),
        prev: (&str, &str),
    ) -> Result<Self, i32> {
        #[cfg(target_os = "linux")]
        {
            let c_head = CString::new(head_ip).map_err(|_| -100)?;
            let c_n0 = CString::new(next.0).map_err(|_| -101)?;
            let c_n1 = CString::new(next.1).map_err(|_| -102)?;
            let c_p0 = CString::new(prev.0).map_err(|_| -103)?;
            let c_p1 = CString::new(prev.1).map_err(|_| -104)?;
            let h = unsafe {
                wenfeng_ring4_open(
                    rank, c_head.as_ptr(), port, gid_index,
                    c_n0.as_ptr(), c_n1.as_ptr(), c_p0.as_ptr(), c_p1.as_ptr(),
                )
            };
            if h.is_null() { Err(-1) } else { Ok(Self { handle: h, rank }) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (rank, head_ip, port, gid_index, next, prev);
            Err(-99)
        }
    }

    pub fn data_ptr(&self) -> *mut std::ffi::c_void {
        #[cfg(target_os = "linux")]
        unsafe { wenfeng_ring4_data_ptr(self.handle) }
        #[cfg(not(target_os = "linux"))]
        std::ptr::null_mut()
    }

    pub fn data_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        unsafe { wenfeng_ring4_data_bytes(self.handle) }
        #[cfg(not(target_os = "linux"))]
        0
    }

    pub fn allreduce_inplace_f32(&mut self, n_floats: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allreduce_inplace_f32(self.handle, n_floats) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = n_floats;
            Err(-99)
        }
    }

    pub fn allreduce_inplace_bf16(&mut self, n_elems: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allreduce_inplace_bf16(self.handle, n_elems) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = n_elems;
            Err(-99)
        }
    }

    pub fn allgather4_bf16(&mut self, n_elems: usize, buf_idx: i32) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allgather4_bf16(self.handle, n_elems, buf_idx) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (n_elems, buf_idx);
            Err(-99)
        }
    }

    pub fn mailbox_serve_ag4(&mut self, n_ops: i32) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_mailbox_serve_ag4(self.handle, n_ops) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = n_ops;
            Err(-99)
        }
    }

    pub fn allreduce_f32(&mut self, buf: &mut [f32]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allreduce_f32(self.handle, buf.as_mut_ptr(), buf.len()) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buf;
            Err(-99)
        }
    }

    /// Zero-CPU blocking command broadcast over TCP_NODELAY control plane (never times out when idle!).
    pub fn bcast_cmd(&mut self, buf: &mut [u8]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_bcast_cmd(self.handle, buf.as_mut_ptr(), buf.len()) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buf;
            Err(-99)
        }
    }

    pub fn bcast_bytes(&mut self, buf: &mut [u8]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_bcast_bytes(self.handle, buf.as_mut_ptr(), buf.len()) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buf;
            Err(-99)
        }
    }

    /// Native 200GbE 4-rail 2-hop RDMA scatter (Rank 0 sends only each worker's 1/4 shard, <= 64 MiB/rank).
    pub fn scatter_bytes(&mut self, send_4x: Option<&[u8]>, recv: &mut [u8]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let sp = send_4x.map_or(std::ptr::null(), |s| s.as_ptr());
            if let Some(s) = send_4x {
                if s.len() < recv.len() * 4 {
                    return Err(-2);
                }
            }
            let rc = unsafe { wenfeng_ring4_scatter_bytes(self.handle, sp, recv.as_mut_ptr(), recv.len()) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (send_4x, recv);
            Err(-99)
        }
    }

    pub fn allgather_bytes(&mut self, send: &[u8], recv_4x: &mut [u8]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            if recv_4x.len() < send.len() * 4 { return Err(-2); }
            let rc = unsafe {
                wenfeng_ring4_allgather_bytes(self.handle, send.as_ptr(), recv_4x.as_mut_ptr(), send.len())
            };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (send, recv_4x);
            Err(-99)
        }
    }

    pub fn allgather_inplace_bytes(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allgather_inplace_bytes(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn reducescatter_inplace_bf16(&mut self, byte_off: usize, total_elems: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_reducescatter_inplace_bf16(self.handle, byte_off, total_elems) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, total_elems);
            Err(-99)
        }
    }

    pub fn alltoall_inplace(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_alltoall_inplace(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn alltoall_zerocopy(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_alltoall_zerocopy(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn bcast_from_rank_inplace(&mut self, src_rank: i32, byte_off: usize, nbytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_bcast_from_rank_inplace(self.handle, src_rank, byte_off, nbytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (src_rank, byte_off, nbytes);
            Err(-99)
        }
    }

    pub fn async_allgather_inplace(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_async_allgather_inplace(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn async_reducescatter_inplace_bf16(&mut self, byte_off: usize, total_elems: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_async_reducescatter_inplace_bf16(self.handle, byte_off, total_elems) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, total_elems);
            Err(-99)
        }
    }

    pub fn async_alltoall_zerocopy(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_async_alltoall_zerocopy(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn async_wait(&mut self) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_async_wait(self.handle) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(-99)
        }
    }

    pub fn barrier(&mut self) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_barrier(self.handle) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(-99)
        }
    }
}

impl Drop for Ring4Session {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe { wenfeng_ring4_close(self.handle); }
    }
}
