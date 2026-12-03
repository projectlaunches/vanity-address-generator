//! addrgen command line.
//!
//!   addrgen devices
//!   addrgen sol     [--prefix P] [--suffix S] [--ignore-case]
//!   addrgen evm     [--prefix P] [--suffix S] [--case]
//!   addrgen create  [--prefix P] [--suffix S] [--case] [--nonce N]
//!   addrgen create2 --deployer ADDR --init-hash HASH|CODE [--salt-prefix HEX] [--prefix P] [--suffix S] [--case]
//!   addrgen mass-sol --count N --out FILE [--force]      addrgen mass-evm --count N --out FILE [--force]
//! Common: --device cpu|gpu|gpu:N (default: best GPU, else CPU)  --threads N  --count N (results, default 1)
//!         --bench SECONDS (measure speed with an unfindable pattern)  --force (replace an existing --out file)

use addrgen_core::{b58pat::Base58Pattern, cpu_threads, hexpat::HexPattern, human_count, human_duration, Device, Run};
use std::time::{Duration, Instant};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

/// Options taking a value, and on/off switches, per command.
fn allowed(cmd: &str) -> (&'static [&'static str], &'static [&'static str]) {
    match cmd {
        "devices" => (&[], &[]),
        "sol" => (&["--prefix", "--suffix", "--device", "--threads", "--count", "--bench"], &["--ignore-case"]),
        "evm" => (&["--prefix", "--suffix", "--device", "--threads", "--count", "--bench"], &["--case"]),
        "create" => (&["--prefix", "--suffix", "--nonce", "--device", "--threads", "--count", "--bench"], &["--case"]),
        "create2" => (&["--prefix", "--suffix", "--deployer", "--init-hash", "--salt-prefix", "--device", "--threads", "--count", "--bench"], &["--case"]),
        "mass-sol" | "mass-evm" => (&["--count", "--threads", "--out"], &["--force"]),
        _ => (&[], &[]), // unknown command: main prints the usage
    }
}

/// Reject anything we would otherwise ignore or misread: unknown options, options this command
/// doesn't use, missing values, stray words and repeats.
fn check_args(cmd: &str, args: &[String]) {
    if !matches!(cmd, "devices" | "sol" | "evm" | "create" | "create2" | "mass-sol" | "mass-evm") {
        return;
    }
    let (values, switches) = allowed(cmd);
    let mut seen = std::collections::HashSet::new();
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if !seen.insert(a) {
            die(format!("{a} is given more than once"));
        }
        if values.contains(&a) {
            match args.get(i + 1) {
                Some(v) if !v.starts_with("--") => i += 2,
                _ => die(format!("{a} needs a value")),
            }
        } else if switches.contains(&a) {
            i += 1;
        } else if a.starts_with("--") {
            die(format!("unknown option {a} for '{cmd}' (run addrgen with no arguments for usage)"));
        } else {
            die(format!("unexpected argument '{a}'"));
        }
    }
}

/// A whole-number option: `default` when absent, an error when malformed or outside min..=max.
fn num(args: &[String], name: &str, default: u64, min: u64, max: u64) -> u64 {
    let Some(v) = arg(args, name) else { return default };
    let n: u64 = v.trim().parse().unwrap_or_else(|_| die(format!("{name} must be a whole number, got '{v}'")));
    if n < min || n > max {
        die(format!("{name} must be between {min} and {max}, got {n}"));
    }
    n
}

fn threads_arg(args: &[String]) -> usize {
    num(args, "--threads", cpu_threads() as u64, 1, 1024) as usize
}
fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}
fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(2)
}

fn device(args: &[String]) -> Device {
    let threads = threads_arg(args);
    match arg(args, "--device").as_deref() {
        Some("cpu") => Device::Cpu { threads },
        Some("gpu") => match addrgen_gpu::best_device() {
            Some(g) => Device::Gpu { index: g.index },
            None => die("no OpenCL GPU found"),
        },
        Some(d) if d.starts_with("gpu:") => {
            let n = &d[4..];
            let index: usize = n.parse().unwrap_or_else(|_| die(format!("--device {d}: '{n}' is not a GPU number (see addrgen devices)")));
            if !addrgen_gpu::list_devices().iter().any(|g| g.index == index) {
                die(format!("GPU #{index} not found (see addrgen devices)"));
            }
            Device::Gpu { index }
        }
        Some(other) => die(format!("unknown device {other} (cpu, gpu, gpu:N)")),
        None => match addrgen_gpu::best_device() {
            Some(g) => Device::Gpu { index: g.index },
            None => Device::Cpu { threads },
        },
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_default();
    check_args(&cmd, &args);
    let bench: Option<u64> = arg(&args, "--bench").map(|_| num(&args, "--bench", 10, 1, 86_400));
    let max_count = if cmd.starts_with("mass-") { 1_000_000_000 } else { 1_000_000 };
    let count: u64 = num(&args, "--count", 1, 1, max_count);
    let prefix = arg(&args, "--prefix").unwrap_or_default();
    let suffix = arg(&args, "--suffix").unwrap_or_default();

    let (run, expected) = match cmd.as_str() {
        "devices" => {
            let gpus = addrgen_gpu::list_devices();
            println!("CPU: {} threads", cpu_threads());
            for g in &gpus {
                println!("GPU #{}: {} [{}] {} CUs @ {} MHz, {} MB", g.index, g.name.trim(), g.vendor, g.compute_units, g.clock_mhz, g.memory_mb);
            }
            if gpus.is_empty() {
                println!("No OpenCL GPU found");
            }
            return;
        }
        "sol" => {
            let (p, s) = if bench.is_some() { ("", "zzzzzzzzz") } else { (prefix.as_str(), suffix.as_str()) };
            let pat = Base58Pattern::new(p, s, flag(&args, "--ignore-case")).unwrap_or_else(|e| die(e));
            let exp = pat.expected_tries();
            (addrgen_solana::start(pat, device(&args), Some(count)).unwrap_or_else(|e| die(e)), exp)
        }
        "evm" | "create" | "create2" => {
            let (p, s) = if bench.is_some() { ("ffffffffffffffffffff", "") } else { (prefix.as_str(), suffix.as_str()) };
            let pat = HexPattern::new(p, s, flag(&args, "--case")).unwrap_or_else(|e| die(e));
            let mode = match cmd.as_str() {
                "evm" => addrgen_evm::Mode::Wallet,
                "create" => addrgen_evm::Mode::Create { nonce: num(&args, "--nonce", 0, 0, u64::MAX - 1) },
                _ => addrgen_evm::Mode::Create2 {
                    deployer: addrgen_evm::parse_address(&arg(&args, "--deployer").unwrap_or_else(|| die("--deployer is required"))).unwrap_or_else(|e| die(e)),
                    init_hash: addrgen_evm::parse_init_hash(&arg(&args, "--init-hash").unwrap_or_else(|| die("--init-hash is required"))).unwrap_or_else(|e| die(e)),
                    salt_prefix: hex::decode(arg(&args, "--salt-prefix").unwrap_or_default().trim_start_matches("0x")).unwrap_or_else(|_| die("--salt-prefix must be hex")),
                },
            };
            let exp = pat.expected_tries();
            let job = addrgen_evm::Job::new(mode, pat).unwrap_or_else(|e| die(e));
            (addrgen_evm::start(job, device(&args), Some(count)).unwrap_or_else(|e| die(e)), exp)
        }
        "mass-sol" | "mass-evm" => {
            let out = arg(&args, "--out").unwrap_or_else(|| die("--out FILE is required"));
            let threads = threads_arg(&args);
            let dest = || addrgen_core::mass::MassOut::File { path: out.clone().into(), overwrite: flag(&args, "--force") };
            let r = if cmd == "mass-sol" { addrgen_solana::start_mass(count, threads, dest()) } else { addrgen_evm::start_mass(count, threads, dest()) };
            let run = r.unwrap_or_else(|e| die(e));
            let t = Instant::now();
            while !run.finished() {
                std::thread::sleep(Duration::from_millis(200));
            }
            if let Some(e) = run.error() {
                die(e);
            }
            let n = run.attempts();
            println!("wrote {n} wallets in {:.2} s ({}/s)", t.elapsed().as_secs_f64(), human_count(n as f64 / t.elapsed().as_secs_f64()));
            return;
        }
        _ => {
            eprintln!("{}", include_str!("main.rs").lines().skip(2).take(9).map(|l| l.trim_start_matches("//!")).collect::<Vec<_>>().join("\n"));
            std::process::exit(1);
        }
    };
    watch(run, expected, bench);
}

fn watch(run: Run, expected: f64, bench: Option<u64>) {
    eprintln!("running on {}  (~{} tries per result)", run.device, human_count(expected));
    let start = Instant::now();
    let mut last = (Instant::now(), 0u64);
    loop {
        for hit in run.hits.try_iter() {
            println!("---");
            for f in &hit.fields {
                println!("{}: {}", f.name, f.value);
            }
        }
        if let Some(e) = run.error() {
            die(e);
        }
        if run.finished() {
            for hit in run.hits.try_iter() {
                println!("---");
                for f in &hit.fields {
                    println!("{}: {}", f.name, f.value);
                }
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
        let now = Instant::now();
        if now.duration_since(last.0) >= Duration::from_secs(2) {
            let n = run.attempts();
            let rate = (n - last.1) as f64 / now.duration_since(last.0).as_secs_f64();
            eprintln!("{}/s  tried {}  ETA per result {}", human_count(rate), human_count(n as f64), human_duration(expected / rate.max(1.0)));
            last = (now, n);
        }
        if let Some(secs) = bench {
            if start.elapsed() >= Duration::from_secs(secs) {
                let n = run.attempts();
                println!("bench {}: {}/s ({} tries in {:.1} s)", run.device, human_count(n as f64 / start.elapsed().as_secs_f64()), n, start.elapsed().as_secs_f64());
                run.stop();
                return;
            }
        }
    }
}
