# Address Create: vanity address generator

One Windows app for Solana and EVM vanity addresses, CREATE/CREATE2 contract addresses and bulk wallets. Each tool runs on the CPU or a GPU (OpenCL: NVIDIA, AMD or Intel graphics driver, no CUDA needed).

| Tool | What it finds | Runs on |
|---|---|---|
| Solana Vanity | A keypair whose base58 address starts and/or ends with your text (exact case or any case) | CPU / GPU |
| Solana Bulk Wallets | Any number of independent random wallets | CPU |
| EVM Vanity Wallet | A private key whose address starts and/or ends with your hex (optional exact EIP-55 case) | CPU / GPU |
| EVM Bulk Wallets | Any number of independent random wallets | CPU |
| EVM CREATE Vanity | A deployer key whose contract (at a given nonce) gets your vanity address | CPU / GPU |
| EVM CREATE2 Salt | A salt that gives a CREATE2 contract a vanity address, for a given factory and init code | CPU / GPU |

EVM addresses work on every EVM chain (Ethereum, Base, BSC, Arbitrum, …).

## Getting started

1. Download the zip from the [latest release](https://github.com/projectlaunches/vanity-address-generator/releases/latest) and extract it to any folder. Nothing to install.
2. Optional: check the files weren't tampered with. Run `Get-FileHash .\AddressCreate.exe` in PowerShell and compare with `SHA256SUMS.txt` in the release.
3. Double-click `AddressCreate.exe` (the app). `addrgen.exe` is the optional command-line version.
4. The first time, Windows may say "Windows protected your PC" because the app isn't code-signed. Click **More info**, then **Run anyway**.
5. For a desktop icon, right-click `AddressCreate.exe` → **Send to** → **Desktop (create shortcut)**.

For GPU mode, keep your graphics driver up to date. The app picks the fastest GPU by default. On a PC with no usable GPU it still opens and runs everything on the CPU.

The first GPU run of each tool prepares its GPU program (up to about a minute). The driver keeps it, so later starts take about 2 seconds.

## Using the app

- **Run on:** pick a GPU or the CPU at the top. Bulk wallets always use the CPU: each random key is instant to make, and the time goes into encoding and saving them, so a GPU wouldn't help.
- **Starts with / Ends with:** your pattern. Solana addresses use base58, which has no `0`, `O`, `I` or lowercase `l`. A Solana prefix may start with `1`, but each leading `1` makes it about 256× harder.
- **Letter case:** "Either" is much faster. On EVM, "Exact" matches the checksummed (EIP-55) address, and each letter doubles the time.
- **Stop after:** how many results to find.
- While it runs you see speed, tries, results found and expected time per result. If a run goes far past the expected effort, a warning suggests trying another device.

Results:

- Copy the address, the private key, both, or (Solana) the keypair JSON.
- **Save keypair .json** (Solana) writes a `solana-keygen` file named `<address>.json`, for `spl-token create-token <file>.json`, Anchor, Metaplex and similar tools. **Keypair files .json** saves one file per result into a folder. Existing files are never overwritten.
- **Addresses / Private keys / Combined .csv:** addresses only, private keys only, or both. Bulk exports include every generated wallet. The list on screen shows the first 100.

CPU work runs at low priority, so it uses spare CPU time but whatever else you're doing comes first. The Threads slider (defaults to all threads) can limit it further.

## Command line

```
addrgen devices
addrgen sol --suffix pump --count 5
addrgen sol --prefix Ab --suffix pump --ignore-case --device gpu
addrgen evm --prefix dead --suffix beef --case
addrgen create --prefix 0000 --nonce 0
addrgen create2 --deployer 0x4e59b44847b379578588920ca78fbf26c0b4956c --init-hash 0x... --prefix 0000000
addrgen mass-sol --count 10000 --out wallets.csv      # refuses to replace an existing file; add --force to allow it
addrgen sol --device gpu --bench 10      # speed test
```

`--device cpu | gpu | gpu:N` (default: the fastest GPU), `--threads N`, `--count N` results. Run `addrgen` with no arguments for the full usage. Unknown options, missing values and malformed numbers are rejected instead of being ignored or replaced by defaults.

## Speed

Measured on a laptop with an RTX 3050 Ti, Intel UHD integrated graphics and a 16-thread Intel CPU:

| | CPU | Intel UHD (integrated) | RTX 3050 Ti Laptop |
|---|---|---|---|
| Solana vanity | 245K/s | 522K/s | **26.7M/s** |
| EVM wallet | 6.4M/s | 6.7M/s | **296M/s** |
| EVM CREATE | 3.7M/s | 4.2M/s | **177M/s** |
| EVM CREATE2 | 9.5M/s | 9.8M/s | **485M/s** |

A desktop RTX 3090 should be roughly 5× faster than the laptop RTX.

The speed doesn't depend on pattern length, but the time per result does. Each hex character costs ×16, each base58 character ×58 (about ×29 with "Either" case). Example: a Solana address ending in "pump" (exact case) takes about 11 million tries: under half a second on the RTX, about 20 seconds on Intel graphics, about 45 seconds on the CPU.

## Tested on

- **Windows 11**, Intel 16-thread laptop CPU
- **NVIDIA GeForce RTX 3050 Ti Laptop** (NVIDIA driver OpenCL)
- **Intel UHD Graphics** (integrated; Intel driver OpenCL)
- **AMD Radeon 780M** (integrated; AMD driver OpenCL) with an AMD Ryzen 7 270 CPU: Solana vanity 11–12M/s and EVM wallet 71M/s on the GPU (Solana 595K/s and EVM 17M/s on the CPU)
- Simulated PCs with no OpenCL and with a broken OpenCL driver: the app falls back to the CPU.

Every GPU engine passes GPU-vs-CPU equivalence tests on the NVIDIA and Intel GPUs above.

**Other GPUs (other Radeon, Intel or NVIDIA generations) haven't been tested.** Each vendor ships its own OpenCL compiler, and they don't all behave the same. While building this, Intel's compiler mis-handled one piece of the math, and AMD's compiler rejected v1.0.0's GPU code outright; both were fixed (AMD in v1.0.1). Your results can't be wrong on any GPU, because every GPU hit is re-checked on the CPU before it's shown. A misbehaving GPU just finds nothing, or runs slower than it should. If a run goes far past the expected effort, the app warns you; try another device and please open an issue with your GPU model.

To check a GPU yourself, build from source and run the tests against it (see below).

The CPU code is plain x86-64 and runs on any 64-bit Intel or AMD processor. Faster instructions (AVX2 etc.) are used only when the CPU reports them.

## How the keys are made (security)

- **Everything stays on your PC.** Nothing is sent anywhere. Keys stay in memory until you copy them or save a file.
- **Solana, CPU:** every attempt uses a fresh random 32-byte seed from a CSPRNG seeded by the operating system.
- **Solana, GPU:** seed number i is ChaCha20(run key, i). The run key is 256 bits from the OS, new for every run, and never leaves the app. The GPU reports only which index matched. The app regenerates that seed and re-derives the address on the CPU with ed25519-dalek before showing it.
- **EVM wallet / CREATE, CPU:** each batch of 1,025 keys starts at a new random key k (OS randomness) and checks k−512 … k+512 with one shared inversion. After a hit the rest of that batch is thrown away.
- **EVM wallet / CREATE, GPU:** every GPU thread starts from its own OS-random key and steps forward. A hit is rebuilt and re-checked on the CPU with plain k256, then that thread gets a brand-new random key.
- **No two results are related.** This avoids the "find one key, step ±1 to find the others" weakness of tools that count up from a single start. It also avoids the Profanity weak-seed bug: every start is 256 bits from the OS, never a 32-bit seed.
- **CREATE2** salts aren't secret. Each span of 2^40 salts starts from a new random base.
- **Every GPU result is verified on the CPU.** A faulty GPU or driver can't make the app show a wrong key; at worst it finds nothing.
- **Saved files are plaintext.** CSVs and keypair `.json` files contain private keys. Keep them somewhere safe and delete them when you no longer need them.

## Building from source

Rust 1.80+ and Windows (MSVC toolchain):

```
cargo build --release
cargo test --workspace --release
```

The binaries land in `target\release\`. These builds are portable: they run on any 64-bit Intel or AMD PC, like the release downloads.

### Building for your own CPU (more CPU speed)

If you grind on the CPU, you can build exes tuned to your exact processor:

```powershell
$env:RUSTFLAGS = "-C target-cpu=native"; cargo build --release
```

On the test laptop this made Solana CPU about 25% faster (245K/s → 310K/s) but EVM CPU slower (6.4M/s → 4.9M/s). Compare both builds with `addrgen sol --device cpu --bench 10` (and `evm`) and keep whichever wins for what you use. GPU speed is the same either way. A build like this may crash on other PCs, so don't share it.

The tests include GPU-vs-CPU checks of every GPU kernel. They use the fastest GPU, or the GPU you pick by index (from `addrgen devices`):

```powershell
$env:ADDRGEN_TEST_GPU = "1"; cargo test --workspace --release
```

Layout:

```
crates/core     run control, patterns (base58/hex), ChaCha20 (CPU + OpenCL), bulk generator, low-priority threads
crates/gpu      OpenCL device discovery (loaded on demand), program build, generated Keccak-f[1600]
crates/solana   CPU engine, GPU engine (ed25519.cl: SHA-512, radix-256 fixed-base table, batched inversion), keypair files
crates/evm      keccak/RLP/CREATE2 helpers, CPU engines, GPU engines (secp256k1.cl, CREATE2 kernel)
apps/cli        addrgen
apps/gui        AddressCreate (egui)
```

## License

MIT. See [LICENSE](LICENSE). Provided as is, without warranty: you're responsible for keeping generated keys safe.
