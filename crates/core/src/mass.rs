//! Bulk wallet generation straight to a CSV file, spread over CPU threads.
//! (Output-bound work: a GPU would not make this faster, the disk and key formatting are the limit.)

use crate::{Hit, Run};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// How many generated wallets are also shown in the results list.
pub const SHOWN: u64 = 100;
const CHUNK: u64 = 512;

/// Where bulk output goes: a CSV file, or memory (CSV lines without header) for the GUI to save later.
pub enum MassOut {
    /// An existing file is refused unless `overwrite` is set: it may hold private keys from an earlier run.
    File { path: PathBuf, overwrite: bool },
    Memory(Arc<Mutex<String>>),
}

enum Sink {
    File(BufWriter<File>),
    Memory(Arc<Mutex<String>>),
}

impl Sink {
    fn write(&mut self, s: &str) -> std::io::Result<()> {
        match self {
            Sink::File(f) => f.write_all(s.as_bytes()),
            Sink::Memory(m) => {
                m.lock().map_err(|_| std::io::Error::other("lock poisoned"))?.push_str(s);
                Ok(())
            }
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Sink::File(f) => f.flush(),
            Sink::Memory(_) => Ok(()),
        }
    }
}

/// `make` produces one CSV line (with trailing newline) and the Hit to display. It gets a thread-local
/// CSPRNG (ChaCha, seeded from the OS and periodically reseeded).
pub fn start<F>(count: u64, threads: usize, out: MassOut, header: &str, make: F) -> Result<Run, String>
where
    F: Fn(&mut rand::rngs::ThreadRng) -> (String, Hit) + Send + Sync + 'static,
{
    if count == 0 {
        return Err("Count must be at least 1".into());
    }
    let (sink, label) = match out {
        MassOut::File { path, overwrite } => {
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true);
            if overwrite {
                opts.create(true).truncate(true);
            } else {
                opts.create_new(true);
            }
            let file = opts.open(&path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    format!("{} already exists and may hold private keys from an earlier run. Pick another file name, or add --force to replace it.", path.display())
                } else {
                    format!("Can't create {}: {e}", path.display())
                }
            })?;
            let mut f = BufWriter::with_capacity(1 << 20, file);
            writeln!(f, "{header}").map_err(|e| e.to_string())?;
            (Sink::File(f), format!(" → {}", path.display()))
        }
        MassOut::Memory(m) => (Sink::Memory(m), String::new()),
    };
    let file = Arc::new(Mutex::new(sink));
    let next = Arc::new(AtomicU64::new(0));
    let shown = Arc::new(AtomicU64::new(0));
    let make = Arc::new(make);
    let (mut run, ctl) = Run::new(format!("CPU ({threads} threads){label}"), None);
    for _ in 0..threads.max(1) {
        let (file, next, shown, make, ctl) = (file.clone(), next.clone(), shown.clone(), make.clone(), ctl.clone());
        run.add_worker(crate::spawn_background(move || {
            let mut rng = rand::thread_rng();
            let mut buf = String::with_capacity(CHUNK as usize * 140);
            while !ctl.stopped() {
                let start = next.fetch_add(CHUNK, Ordering::Relaxed);
                if start >= count {
                    break;
                }
                let n = CHUNK.min(count - start);
                buf.clear();
                for _ in 0..n {
                    let (line, hit) = make(&mut rng);
                    buf.push_str(&line);
                    if shown.load(Ordering::Relaxed) < SHOWN && shown.fetch_add(1, Ordering::Relaxed) < SHOWN {
                        ctl.emit(hit);
                    }
                }
                let res = file.lock().map_err(|_| "file lock poisoned".to_string()).and_then(|mut f| f.write(&buf).map_err(|e| e.to_string()));
                if let Err(e) = res {
                    ctl.fail(format!("Write failed: {e}"));
                    break;
                }
                ctl.add_attempts(n);
            }
            if let Ok(mut f) = file.lock() {
                if let Err(e) = f.flush() {
                    ctl.fail(format!("Write failed: {e}"));
                }
            }
        }));
    }
    Ok(run)
}
