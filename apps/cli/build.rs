// Load OpenCL.dll only when first used, so addrgen still runs (CPU only) on PCs without it.
fn main() {
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:OpenCL.dll");
        println!("cargo:rustc-link-lib=delayimp");
    }
}
