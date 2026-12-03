// Embeds the app icon (and version info) into AddressCreate.exe on Windows.
fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    // Load OpenCL.dll only when first used, so the app still starts (CPU only) on PCs without it.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:OpenCL.dll");
        println!("cargo:rustc-link-lib=delayimp");
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("FileDescription", "Address Create");
        res.set("ProductName", "Address Create");
        if let Err(e) = res.compile() {
            println!("cargo:warning=couldn't embed the icon: {e}");
        }
    }
}
