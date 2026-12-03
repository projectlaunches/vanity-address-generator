//! Shared pieces for every address grinder: run control (start/stop/stats/results), patterns, secure randomness.

pub mod chacha;
pub mod hexpat;
pub mod b58pat;
pub mod mass;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// Where a job runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Device {
    /// CPU with this many threads.
    Cpu { threads: usize },
    /// OpenCL GPU by index into `addrgen_gpu::list_devices()`.
    Gpu { index: usize },
}

impl Device {
    pub fn label(&self) -> String {
        match self {
            Device::Cpu { threads } => format!("CPU ({threads} threads)"),
            Device::Gpu { index } => format!("GPU #{index}"),
        }
    }
}

pub fn cpu_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Spawn a CPU grinding thread at below-normal priority: it uses every idle cycle, but anything
/// the user is running (normal priority) always gets the CPU first, so the PC stays responsive.
/// GPU feeder threads are spawned normally so the GPU is never starved.
pub fn spawn_background<F: FnOnce() + Send + 'static>(f: F) -> JoinHandle<()> {
    std::thread::spawn(move || {
        lower_current_thread_priority();
        f()
    })
}

#[cfg(windows)]
fn lower_current_thread_priority() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> *mut core::ffi::c_void;
        fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
    }
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

#[cfg(not(windows))]
fn lower_current_thread_priority() {}

/// One result. Fields are shown in order; `secret` fields (private keys) are masked until revealed in the GUI.
#[derive(Debug, Clone)]
pub struct Hit {
    pub fields: Vec<Field>,
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: &'static str,
    pub value: String,
    pub secret: bool,
}

impl Hit {
    pub fn new() -> Self {
        Hit { fields: Vec::new() }
    }
    pub fn with(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.fields.push(Field { name, value: value.into(), secret: false });
        self
    }
    pub fn secret(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.fields.push(Field { name, value: value.into(), secret: true });
        self
    }
    pub fn get(&self, name: &str) -> Option<&str> {
        self.fields.iter().find(|f| f.name == name).map(|f| f.value.as_str())
    }
}

impl Default for Hit {
    fn default() -> Self {
        Self::new()
    }
}

/// Handed to engines: report progress and results, check for stop.
#[derive(Clone)]
pub struct Ctl {
    stop: Arc<AtomicBool>,
    attempts: Arc<AtomicU64>,
    found: Arc<AtomicU64>,
    max_hits: Option<u64>,
    tx: mpsc::Sender<Hit>,
    error: Arc<Mutex<Option<String>>>,
}

impl Ctl {
    #[inline(always)]
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
    #[inline(always)]
    pub fn add_attempts(&self, n: u64) {
        self.attempts.fetch_add(n, Ordering::Relaxed);
    }
    /// Report a verified result. Returns false once the run should stop (hit limit reached or stopped).
    pub fn emit(&self, hit: Hit) -> bool {
        if self.stopped() {
            return false;
        }
        let n = self.found.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(max) = self.max_hits {
            if n > max {
                return false;
            }
        }
        let _ = self.tx.send(hit);
        if self.max_hits.is_some_and(|m| n >= m) {
            self.stop.store(true, Ordering::Relaxed);
            return false;
        }
        true
    }
    pub fn fail(&self, msg: impl Into<String>) {
        if let Ok(mut e) = self.error.lock() {
            e.get_or_insert(msg.into());
        }
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A running job.
pub struct Run {
    pub stop: Arc<AtomicBool>,
    pub attempts: Arc<AtomicU64>,
    pub found: Arc<AtomicU64>,
    pub hits: mpsc::Receiver<Hit>,
    pub error: Arc<Mutex<Option<String>>>,
    pub started: Instant,
    pub device: String,
    workers: Vec<JoinHandle<()>>,
}

impl Run {
    /// Create the control pair. Engines spawn workers with `ctl` and register them with `add_worker`.
    pub fn new(device: String, max_hits: Option<u64>) -> (Run, Ctl) {
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let attempts = Arc::new(AtomicU64::new(0));
        let found = Arc::new(AtomicU64::new(0));
        let error = Arc::new(Mutex::new(None));
        let ctl = Ctl { stop: stop.clone(), attempts: attempts.clone(), found: found.clone(), max_hits, tx, error: error.clone() };
        (Run { stop, attempts, found, hits: rx, error, started: Instant::now(), device, workers: Vec::new() }, ctl)
    }
    pub fn add_worker(&mut self, h: JoinHandle<()>) {
        self.workers.push(h);
    }
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
    pub fn finished(&self) -> bool {
        self.workers.iter().all(|w| w.is_finished())
    }
    pub fn attempts(&self) -> u64 {
        self.attempts.load(Ordering::Relaxed)
    }
    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|e| e.clone())
    }
    /// Wait for all workers (after `stop`, or for a run with a hit limit).
    pub fn join(mut self) -> Vec<Hit> {
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        self.hits.try_iter().collect()
    }
    /// Block until `n` hits arrive or the run ends; returns them.
    pub fn collect(&self, n: usize) -> Vec<Hit> {
        let mut out = Vec::new();
        while out.len() < n {
            match self.hits.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(h) => out.push(h),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if self.finished() {
                        out.extend(self.hits.try_iter());
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        out
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Fresh 32 secure random bytes from the OS-seeded CSPRNG.
pub fn random32() -> [u8; 32] {
    use rand::RngCore;
    let mut b = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut b);
    b
}

pub fn keccak256(data: &[u8]) -> [u8; 32] {
    use tiny_keccak::{Hasher, Keccak};
    let mut out = [0u8; 32];
    let mut k = Keccak::v256();
    k.update(data);
    k.finalize(&mut out);
    out
}

/// EIP-55 mixed-case checksum address.
pub fn checksum_address(addr: &[u8; 20]) -> String {
    let lower = hex::encode(addr);
    let hash = keccak256(lower.as_bytes());
    let mut out = String::with_capacity(42);
    out.push_str("0x");
    for (i, c) in lower.chars().enumerate() {
        let nib = if i % 2 == 0 { hash[i / 2] >> 4 } else { hash[i / 2] & 0x0f };
        if nib >= 8 { out.push(c.to_ascii_uppercase()) } else { out.push(c) }
    }
    out
}

/// "~3.2 s", "~4 min", "~2.1 h", "~3 days" from a number of seconds.
pub fn human_duration(secs: f64) -> String {
    if !secs.is_finite() {
        return "∞".into();
    }
    if secs < 1.0 {
        format!("~{:.0} ms", secs * 1000.0)
    } else if secs < 120.0 {
        format!("~{secs:.1} s")
    } else if secs < 7200.0 {
        format!("~{:.0} min", secs / 60.0)
    } else if secs < 172_800.0 {
        format!("~{:.1} h", secs / 3600.0)
    } else if secs < 3.15e7 * 2.0 {
        format!("~{:.0} days", secs / 86400.0)
    } else {
        format!("~{:.0} years", secs / 3.15e7)
    }
}

pub fn human_count(n: f64) -> String {
    if n >= 1e12 {
        format!("{:.2}T", n / 1e12)
    } else if n >= 1e9 {
        format!("{:.2}B", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.2}M", n / 1e6)
    } else if n >= 1e3 {
        format!("{:.1}K", n / 1e3)
    } else {
        format!("{n:.0}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eip55_vectors() {
        // From EIP-55.
        for a in ["0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed", "0xfB6916095ca1df60bB79Ce92cE3Ea74c37c5d359", "0xdbF03B407c01E7cD3CBea99509d93f8DDDC8C6FB"] {
            let bytes: [u8; 20] = hex::decode(&a[2..].to_lowercase()).unwrap().try_into().unwrap();
            assert_eq!(checksum_address(&bytes), a);
        }
    }

    #[test]
    fn hit_limit_stops_the_run() {
        let (run, ctl) = Run::new("test".into(), Some(2));
        assert!(ctl.emit(Hit::new()));
        assert!(!ctl.emit(Hit::new()));
        assert!(run.stop.load(Ordering::Relaxed));
        assert!(!ctl.emit(Hit::new()));
        assert_eq!(run.hits.try_iter().count(), 2);
    }
}
