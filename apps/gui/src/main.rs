#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! Address Create: one window for every grinder, each on CPU or GPU.

use addrgen_core::b58pat::Base58Pattern;
use addrgen_core::hexpat::HexPattern;
use addrgen_core::mass::MassOut;
use addrgen_core::{cpu_threads, human_count, human_duration, Device, Hit, Run};
use addrgen_gpu::GpuInfo;
use eframe::egui::text::LayoutJob;
use eframe::egui::{self, Align2, Color32, CornerRadius, FontFamily, FontId, Margin, RichText, Sense, Stroke, StrokeKind, TextFormat, TextStyle, Theme, Vec2};
use std::collections::HashSet;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

fn main() -> eframe::Result {
    let mut viewport = egui::ViewportBuilder::default().with_inner_size([1280.0, 840.0]).with_min_inner_size([960.0, 600.0]).with_title("Address Create");
    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon-256.png")) {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Address Create",
        options,
        Box::new(|cc| {
            setup_style(&cc.egui_ctx);
            Ok(Box::new(App::new()))
        }),
    )
}

// ---------- look ----------

const BG: Color32 = Color32::from_rgb(9, 8, 9);
const PANEL: Color32 = Color32::from_rgb(15, 12, 13);
const CARD: Color32 = Color32::from_rgb(22, 17, 18);
const CARD_HI: Color32 = Color32::from_rgb(31, 24, 25);
const HOVER: Color32 = Color32::from_rgb(46, 32, 33);
const BORDER: Color32 = Color32::from_rgb(56, 40, 42);
const TEXT: Color32 = Color32::from_rgb(245, 239, 236);
const MUTED: Color32 = Color32::from_rgb(176, 163, 158);
const INPUT_BG: Color32 = Color32::from_rgb(5, 4, 4);
const ORANGE: Color32 = Color32::from_rgb(234, 110, 34);
const MAROON: Color32 = Color32::from_rgb(132, 28, 40);
const SELECT_FILL: Color32 = Color32::from_rgb(60, 18, 23);
const WARN: Color32 = Color32::from_rgb(255, 196, 96);
const BAD: Color32 = Color32::from_rgb(255, 100, 100);
const KEY_COLOR: Color32 = Color32::from_rgb(255, 184, 128);

fn tint(c: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}

fn setup_style(ctx: &egui::Context) {
    ctx.set_theme(egui::ThemePreference::Dark);
    let mut style = (*ctx.style_of(Theme::Dark)).clone();
    style.text_styles = [
        (TextStyle::Heading, FontId::new(28.0, FontFamily::Proportional)),
        (TextStyle::Body, FontId::new(15.5, FontFamily::Proportional)),
        (TextStyle::Button, FontId::new(15.0, FontFamily::Proportional)),
        (TextStyle::Monospace, FontId::new(15.5, FontFamily::Monospace)),
        (TextStyle::Small, FontId::new(12.5, FontFamily::Proportional)),
    ]
    .into();
    style.spacing.item_spacing = Vec2::new(10.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 6.0);
    style.spacing.interact_size.y = 30.0;
    let v = &mut style.visuals;
    v.dark_mode = true;
    v.panel_fill = BG;
    v.window_fill = PANEL;
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.extreme_bg_color = INPUT_BG;
    v.faint_bg_color = CARD;
    v.code_bg_color = INPUT_BG;
    v.warn_fg_color = WARN;
    v.error_fg_color = BAD;
    v.hyperlink_color = ORANGE;
    v.selection.bg_fill = MAROON;
    v.selection.stroke = Stroke::new(1.0, TEXT);
    v.text_cursor.stroke = Stroke::new(2.0, ORANGE);
    v.window_corner_radius = CornerRadius::same(12);
    v.menu_corner_radius = CornerRadius::same(10);
    v.slider_trailing_fill = true;
    let r = CornerRadius::same(8);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = CARD;
    w.noninteractive.weak_bg_fill = CARD;
    w.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    w.noninteractive.corner_radius = r;
    for (wv, fill, stroke, fg) in [
        (&mut w.inactive, CARD_HI, BORDER, TEXT),
        (&mut w.hovered, HOVER, Color32::from_rgb(150, 90, 70), Color32::WHITE),
        (&mut w.active, MAROON, ORANGE, Color32::WHITE),
        (&mut w.open, HOVER, BORDER, Color32::WHITE),
    ] {
        wv.bg_fill = fill;
        wv.weak_bg_fill = fill;
        wv.bg_stroke = Stroke::new(1.0, stroke);
        wv.fg_stroke = Stroke::new(1.5, fg);
        wv.corner_radius = r;
    }
    ctx.set_style_of(Theme::Dark, style);
}

/// A rounded panel with an optional small coloured heading.
fn card<R>(ui: &mut egui::Ui, title: &str, accent: Color32, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(14)
        .inner_margin(Margin::same(18))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if !title.is_empty() {
                ui.label(RichText::new(title.to_uppercase()).size(12.5).strong().color(accent));
                ui.add_space(6.0);
            }
            add(ui)
        })
        .inner
}

/// A label above a big text box.
fn text_field(ui: &mut egui::Ui, label: &str, hint: &str, value: &mut String, width: f32, size: f32, locked: bool) {
    ui.vertical(|ui| {
        ui.label(RichText::new(label).size(13.5).color(MUTED));
        ui.add(
            egui::TextEdit::singleline(value)
                .hint_text(RichText::new(hint).size(size * 0.8).color(Color32::from_rgb(96, 82, 80)))
                .font(FontId::monospace(size))
                .text_color(TEXT)
                .desired_width(width)
                .margin(Margin::symmetric(12, 10))
                .interactive(!locked),
        );
    });
}

/// A selectable box with a radio dot, a title and a one-line description. Returns true when clicked.
fn choice(ui: &mut egui::Ui, selected: bool, title: &str, sub: &str, accent: Color32, size: Vec2, locked: bool) -> bool {
    choice_ex(ui, selected, title, sub, accent, size, locked, false).clicked() && !locked
}

/// `choice` that can also be drawn as unavailable (greyed out), returning the response for tooltips.
#[allow(clippy::too_many_arguments)]
fn choice_ex(ui: &mut egui::Ui, selected: bool, title: &str, sub: &str, accent: Color32, size: Vec2, locked: bool, unavailable: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, if locked { Sense::hover() } else { Sense::click() });
    let resp = if locked { resp } else { resp.on_hover_cursor(egui::CursorIcon::PointingHand) };
    let hovered = resp.hovered() && !locked;
    let fill = if unavailable { Color32::from_rgb(16, 13, 14) } else if selected { SELECT_FILL } else if hovered { HOVER } else { CARD_HI };
    let stroke = if selected { Stroke::new(2.0, accent) } else { Stroke::new(1.0, if hovered { Color32::from_rgb(120, 76, 64) } else if unavailable { tint(BORDER, 90) } else { BORDER }) };
    let (title_c, sub_c, ring_c) = if unavailable { (Color32::from_rgb(98, 86, 84), Color32::from_rgb(88, 76, 74), Color32::from_rgb(70, 58, 58)) } else { (TEXT, MUTED, if selected { accent } else { MUTED }) };
    let p = ui.painter_at(rect);
    p.rect(rect, 12, fill, stroke, StrokeKind::Inside);
    let c = egui::pos2(rect.left() + 22.0, rect.center().y);
    p.circle_stroke(c, 8.5, Stroke::new(2.0, ring_c));
    if selected {
        p.circle_filled(c, 4.5, accent);
    }
    let x = rect.left() + 42.0;
    if sub.is_empty() {
        p.text(egui::pos2(x, rect.center().y), Align2::LEFT_CENTER, title, FontId::proportional(16.0), title_c);
    } else {
        p.text(egui::pos2(x, rect.center().y - 10.0), Align2::LEFT_CENTER, title, FontId::proportional(16.0), title_c);
        p.text(egui::pos2(x, rect.center().y + 11.0), Align2::LEFT_CENTER, sub, FontId::proportional(12.5), sub_c);
    }
    resp
}

/// A stat tile: small label, big value.
fn stat(ui: &mut egui::Ui, label: &str, value: &str, color: Color32, width: f32) {
    egui::Frame::new().fill(CARD_HI).stroke(Stroke::new(1.0, BORDER)).corner_radius(12).inner_margin(Margin::symmetric(14, 10)).show(ui, |ui| {
        ui.set_width(width - 28.0);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(RichText::new(label.to_uppercase()).size(11.5).strong().color(MUTED));
            ui.label(RichText::new(value).size(22.0).strong().color(color));
        });
    });
}

/// A filled call-to-action button.
fn big_button(ui: &mut egui::Ui, text: &str, fill: Color32, enabled: bool) -> bool {
    let b = egui::Button::new(RichText::new(text).size(17.0).strong().color(Color32::WHITE)).fill(fill).stroke(Stroke::NONE).corner_radius(12).min_size(Vec2::new(180.0, 46.0));
    ui.add_enabled(enabled, b).on_hover_cursor(egui::CursorIcon::PointingHand).clicked()
}

/// A small outlined chip button.
fn chip(ui: &mut egui::Ui, text: &str, color: Color32) -> egui::Response {
    ui.add(egui::Button::new(RichText::new(text).size(13.0).color(color)).fill(CARD_HI).stroke(Stroke::new(1.0, tint(color, 110))).corner_radius(20).min_size(Vec2::new(0.0, 26.0)))
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Monospace text with the vanity part (first `pre` chars after `skip`, last `suf` chars) highlighted.
fn highlighted(text: &str, skip: usize, pre: usize, suf: usize, accent: Color32, size: f32) -> LayoutJob {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let font = FontId::monospace(size);
    let mut job = LayoutJob::default();
    let mut push = |s: String, color: Color32, bg: Color32| {
        job.append(&s, 0.0, TextFormat { font_id: font.clone(), color, background: bg, ..Default::default() });
    };
    let a = (skip + pre).min(n);
    let b = n.saturating_sub(suf).max(a);
    push(chars[..skip.min(n)].iter().collect(), MUTED, Color32::TRANSPARENT);
    push(chars[skip.min(n)..a].iter().collect(), accent, tint(accent, 40));
    push(chars[a..b].iter().collect(), TEXT, Color32::TRANSPARENT);
    push(chars[b..].iter().collect(), accent, tint(accent, 40));
    job
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    SolVanity,
    SolBulk,
    EvmVanity,
    EvmBulk,
    Create,
    Create2,
}

impl Kind {
    const ALL: [Kind; 6] = [Kind::SolVanity, Kind::SolBulk, Kind::EvmVanity, Kind::EvmBulk, Kind::Create, Kind::Create2];
    fn title(self) -> &'static str {
        match self {
            Kind::SolVanity => "Solana Vanity",
            Kind::SolBulk => "Solana Bulk Wallets",
            Kind::EvmVanity => "EVM Vanity Wallet",
            Kind::EvmBulk => "EVM Bulk Wallets",
            Kind::Create => "EVM CREATE Vanity",
            Kind::Create2 => "EVM CREATE2 Salt",
        }
    }
    fn blurb(self) -> &'static str {
        match self {
            Kind::SolVanity => "A Solana keypair whose address starts and/or ends with your text. Base58 has no 0, O, I or lowercase l.",
            Kind::SolBulk => "Many independent random Solana wallets. Runs on the CPU (the limit is formatting the keys, not the math).",
            Kind::EvmVanity => "An Ethereum/EVM private key whose address starts and/or ends with your hex. Works on every EVM chain.",
            Kind::EvmBulk => "Many independent random EVM wallets. Runs on the CPU.",
            Kind::Create => "A deployer key whose contract (deployed at the given nonce, 0 = first transaction) gets your vanity address.",
            Kind::Create2 => "A salt that gives your CREATE2 contract a vanity address, for a given factory (deployer) and init code. No private keys involved.",
        }
    }
    fn bulk(self) -> bool {
        matches!(self, Kind::SolBulk | Kind::EvmBulk)
    }
    fn solana(self) -> bool {
        matches!(self, Kind::SolVanity | Kind::SolBulk)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dev {
    Gpu(usize),
    Cpu,
}

struct Tool {
    kind: Kind,
    prefix: String,
    suffix: String,
    ignore_case: bool,
    match_case: bool,
    nonce: u64,
    deployer: String,
    init: String,
    salt_prefix: String,
    max_results: u64,
    bulk_count: u64,

    pending: Option<(mpsc::Receiver<Result<Run, String>>, Instant)>,
    run: Option<Run>,
    hits: Vec<Hit>,
    revealed: HashSet<usize>,
    expected: f64,
    rate: f64,
    last: (Instant, u64),
    tried: u64,
    elapsed: f64,
    device: String,
    error: Option<String>,
    mass: Option<Arc<Mutex<String>>>,
    /// Highlight for result addresses: (chars to skip, prefix length, suffix length) of the running pattern.
    hl: (usize, usize, usize),
}

impl Tool {
    fn new(kind: Kind) -> Self {
        Tool {
            kind,
            prefix: String::new(),
            suffix: if kind == Kind::SolVanity { "pump".into() } else { String::new() },
            ignore_case: false,
            match_case: false,
            nonce: 0,
            deployer: String::new(),
            init: String::new(),
            salt_prefix: String::new(),
            max_results: 1,
            bulk_count: 100,
            pending: None,
            run: None,
            hits: Vec::new(),
            revealed: HashSet::new(),
            expected: 0.0,
            rate: 0.0,
            last: (Instant::now(), 0),
            tried: 0,
            elapsed: 0.0,
            device: String::new(),
            error: None,
            mass: None,
            hl: (0, 0, 0),
        }
    }

    fn busy(&self) -> bool {
        self.run.is_some() || self.pending.is_some()
    }

    /// Validate the form; returns expected tries per result.
    fn expected_tries(&self) -> Result<f64, String> {
        match self.kind {
            Kind::SolVanity => Ok(Base58Pattern::new(&self.prefix, &self.suffix, self.ignore_case)?.expected_tries()),
            Kind::EvmVanity | Kind::Create | Kind::Create2 => Ok(HexPattern::new(&self.prefix, &self.suffix, self.match_case)?.expected_tries()),
            _ => Ok(1.0),
        }
    }

    fn start(&mut self, dev: Dev, threads: usize) {
        self.error = None;
        let (p, s) = (self.prefix.trim().trim_start_matches("0x").chars().count(), self.suffix.trim().chars().count());
        self.hl = match self.kind {
            Kind::SolVanity => (0, p, s),
            Kind::SolBulk | Kind::EvmBulk => (0, 0, 0),
            _ => (2, p, s),
        };
        let device = match dev {
            Dev::Gpu(index) if !self.kind.bulk() => Device::Gpu { index },
            _ => Device::Cpu { threads },
        };
        let max = Some(self.max_results.max(1));
        let job: Box<dyn FnOnce() -> Result<Run, String> + Send> = match self.kind {
            Kind::SolVanity => {
                let pat = match Base58Pattern::new(&self.prefix, &self.suffix, self.ignore_case) {
                    Ok(p) => p,
                    Err(e) => return self.error = Some(e),
                };
                self.expected = pat.expected_tries();
                Box::new(move || addrgen_solana::start(pat, device, max))
            }
            Kind::EvmVanity | Kind::Create | Kind::Create2 => {
                let built = (|| {
                    let pat = HexPattern::new(&self.prefix, &self.suffix, self.match_case)?;
                    let mode = match self.kind {
                        Kind::EvmVanity => addrgen_evm::Mode::Wallet,
                        Kind::Create => addrgen_evm::Mode::Create { nonce: self.nonce },
                        _ => addrgen_evm::Mode::Create2 {
                            deployer: addrgen_evm::parse_address(&self.deployer)?,
                            init_hash: addrgen_evm::parse_init_hash(&self.init)?,
                            salt_prefix: hex::decode(self.salt_prefix.trim().trim_start_matches("0x")).map_err(|_| "Salt prefix must be hex".to_string())?,
                        },
                    };
                    addrgen_evm::Job::new(mode, pat)
                })();
                let job = match built {
                    Ok(j) => j,
                    Err(e) => return self.error = Some(e),
                };
                self.expected = job.pattern.expected_tries();
                Box::new(move || addrgen_evm::start(job, device, max))
            }
            Kind::SolBulk | Kind::EvmBulk => {
                let buf = Arc::new(Mutex::new(String::new()));
                self.mass = Some(buf.clone());
                self.hits.clear();
                self.revealed.clear();
                self.expected = 1.0;
                let (count, sol) = (self.bulk_count, self.kind == Kind::SolBulk);
                Box::new(move || if sol { addrgen_solana::start_mass(count, threads, MassOut::Memory(buf)) } else { addrgen_evm::start_mass(count, threads, MassOut::Memory(buf)) })
            }
        };
        // GPU start compiles kernels (first time can take a minute), so do it off the UI thread.
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(job());
        });
        self.pending = Some((rx, Instant::now()));
        self.rate = 0.0;
        self.tried = 0;
    }

    fn poll(&mut self) {
        if let Some((rx, _)) = &self.pending {
            match rx.try_recv() {
                Ok(Ok(run)) => {
                    self.device = run.device.clone();
                    self.last = (Instant::now(), 0);
                    self.run = Some(run);
                    self.pending = None;
                }
                Ok(Err(e)) => {
                    self.error = Some(e);
                    self.pending = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.error = Some("Start failed".into());
                    self.pending = None;
                }
            }
        }
        let Some(run) = &self.run else { return };
        self.hits.extend(run.hits.try_iter());
        self.tried = run.attempts();
        self.elapsed = run.started.elapsed().as_secs_f64();
        let now = Instant::now();
        let dt = now.duration_since(self.last.0).as_secs_f64();
        if dt >= 1.0 {
            let r = (self.tried - self.last.1) as f64 / dt;
            self.rate = if self.rate == 0.0 { r } else { self.rate * 0.5 + r * 0.5 };
            self.last = (now, self.tried);
        }
        if let Some(e) = run.error() {
            self.error = Some(e);
        }
        if run.finished() {
            let run = self.run.take().unwrap();
            self.hits.extend(run.hits.try_iter());
            if self.elapsed > 0.0 {
                self.rate = self.tried as f64 / self.elapsed;
            }
        }
    }

    /// Rows for export: (addresses, private keys, combined header, combined rows).
    fn export_rows(&self) -> (Vec<String>, Vec<String>, Vec<String>, Vec<Vec<String>>) {
        if let Some(buf) = &self.mass {
            let text = buf.lock().map(|s| s.clone()).unwrap_or_default();
            let rows: Vec<Vec<String>> = text.lines().map(|l| l.split(',').map(str::to_string).collect()).collect();
            let addrs = rows.iter().filter_map(|r| r.first().cloned()).collect();
            let keys = rows.iter().filter_map(|r| r.get(1).cloned()).collect();
            return (addrs, keys, vec!["address".into(), "private_key".into()], rows);
        }
        let addrs = self.hits.iter().filter_map(|h| h.fields.first().map(|f| f.value.clone())).collect();
        let keys = self.hits.iter().filter_map(|h| h.fields.iter().find(|f| f.secret).map(|f| f.value.clone())).collect();
        let header = self.hits.first().map(|h| h.fields.iter().map(|f| f.name.to_lowercase().replace(' ', "_")).collect()).unwrap_or_default();
        let rows = self.hits.iter().map(|h| h.fields.iter().map(|f| f.value.clone()).collect()).collect();
        (addrs, keys, header, rows)
    }

    fn has_secrets(&self) -> bool {
        self.kind != Kind::Create2
    }
}

struct App {
    tools: Vec<Tool>,
    current: usize,
    gpus: Vec<GpuInfo>,
    dev: Dev,
    best: Option<usize>,
    threads: usize,
    notice: Option<(String, Instant)>,
}

impl App {
    fn new() -> Self {
        let gpus = addrgen_gpu::list_devices();
        let best = addrgen_gpu::best_device().map(|g| g.index);
        let dev = best.map(Dev::Gpu).unwrap_or(Dev::Cpu);
        App { tools: Kind::ALL.iter().map(|&k| Tool::new(k)).collect(), current: 0, gpus, dev, best, threads: cpu_threads(), notice: None }
    }

    fn notify(&mut self, msg: impl Into<String>) {
        self.notice = Some((msg.into(), Instant::now()));
    }
}

fn save_lines(default_name: &str, header: Option<&str>, lines: &[String]) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new().set_file_name(default_name).add_filter("CSV", &["csv"]).save_file() else { return Ok(None) };
    let mut out = String::new();
    if let Some(h) = header {
        out.push_str(h);
        out.push('\n');
    }
    for l in lines {
        out.push_str(l);
        out.push('\n');
    }
    std::fs::write(&path, out).map_err(|e| format!("Couldn't save: {e}"))?;
    Ok(Some(path.display().to_string()))
}

/// Save one Solana keypair as a solana-keygen JSON file (default name `<address>.json`).
fn save_keypair(address: &str, private_key: &str) -> Result<Option<String>, String> {
    let json = addrgen_solana::keypair_json(private_key).ok_or("This key didn't verify, so no file was written.")?;
    let Some(path) = rfd::FileDialog::new().set_title("Save keypair file").set_file_name(format!("{address}.json")).add_filter("Keypair JSON", &["json"]).save_file() else { return Ok(None) };
    std::fs::write(&path, json).map_err(|e| format!("Couldn't save: {e}"))?;
    Ok(Some(path.display().to_string()))
}

/// Most keypair files written in one go (bulk runs can be far bigger; use CSV for those).
const MAX_KEYPAIR_FILES: usize = 10_000;

/// Save every (address, private key) as `<address>.json` into a chosen folder. Never overwrites:
/// an existing `<address>.json` already holds that same keypair, so it is skipped.
/// Returns (folder, written, skipped).
fn save_keypairs(pairs: &[(String, String)]) -> Result<Option<(String, usize, usize)>, String> {
    if pairs.len() > MAX_KEYPAIR_FILES {
        return Err(format!("{} wallets is too many for one file each (limit {MAX_KEYPAIR_FILES}). Use the CSV export instead.", pairs.len()));
    }
    let Some(dir) = rfd::FileDialog::new().set_title("Folder for the keypair files").pick_folder() else { return Ok(None) };
    let (mut written, mut skipped) = (0, 0);
    for (address, key) in pairs {
        let json = addrgen_solana::keypair_json(key).ok_or_else(|| format!("The key for {address} didn't verify, so it was not written ({written} files saved before it)."))?;
        let path = dir.join(format!("{address}.json"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                use std::io::Write;
                f.write_all(json.as_bytes()).map_err(|e| format!("Couldn't write {}: {e}", path.display()))?;
                written += 1;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => skipped += 1,
            Err(e) => return Err(format!("Couldn't write {}: {e}", path.display())),
        }
    }
    Ok(Some((dir.display().to_string(), written, skipped)))
}

fn nav_item(ui: &mut egui::Ui, selected: bool, busy: bool, title: &str, time: f64) -> bool {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 40.0), Sense::click());
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    let p = ui.painter();
    let fill = if selected { SELECT_FILL } else if resp.hovered() { CARD } else { Color32::TRANSPARENT };
    p.rect_filled(rect, 8, fill);
    if selected {
        p.rect_filled(egui::Rect::from_min_size(rect.left_top() + Vec2::new(0.0, 9.0), Vec2::new(3.0, 22.0)), 2, ORANGE);
    }
    let cy = rect.center().y;
    p.text(egui::pos2(rect.left() + 16.0, cy), Align2::LEFT_CENTER, title, FontId::proportional(15.5), if selected { Color32::WHITE } else { MUTED });
    if busy {
        let a = (0.55 + 0.45 * (time * 4.0).sin()) as f32;
        p.circle_filled(egui::pos2(rect.right() - 14.0, cy), 4.5, ORANGE.gamma_multiply(a));
    }
    resp.clicked()
}

/// A number box with a label above (shown as plain text while locked).
fn num_field(ui: &mut egui::Ui, label: &str, v: &mut u64, range: std::ops::RangeInclusive<u64>, unit: &str, speed: f64, locked: bool) {
    ui.vertical(|ui| {
        ui.label(RichText::new(label).size(13.5).color(MUTED));
        ui.horizontal(|ui| {
            ui.scope(|ui| {
                ui.style_mut().override_font_id = Some(FontId::monospace(19.0));
                ui.style_mut().visuals.widgets.inactive.bg_fill = INPUT_BG;
                ui.style_mut().visuals.widgets.inactive.weak_bg_fill = INPUT_BG;
                ui.spacing_mut().interact_size = Vec2::new(110.0, 40.0);
                if locked {
                    egui::Frame::new().fill(INPUT_BG).stroke(Stroke::new(1.0, BORDER)).corner_radius(8).inner_margin(Margin::symmetric(14, 8)).show(ui, |ui| {
                        ui.label(RichText::new(v.to_string()).monospace().size(19.0).color(TEXT));
                    });
                } else {
                    ui.add(egui::DragValue::new(v).range(range).speed(speed));
                }
            });
            if !unit.is_empty() {
                ui.label(RichText::new(unit).color(MUTED));
            }
        });
    });
}

/// What a matching address will look like.
fn preview(kind: Kind, prefix: &str, suffix: &str) -> LayoutJob {
    let (lead, len) = if kind.solana() { ("", 44usize) } else { ("0x", 40usize) };
    let p = prefix.trim().trim_start_matches("0x");
    let s = suffix.trim();
    let fill = len.saturating_sub(p.chars().count() + s.chars().count());
    let font = FontId::monospace(15.0);
    let mut job = LayoutJob::default();
    let mut push = |t: &str, color: Color32| job.append(t, 0.0, TextFormat { font_id: font.clone(), color, ..Default::default() });
    push(lead, MUTED);
    push(p, ORANGE);
    push(&"·".repeat(fill), Color32::from_rgb(90, 74, 72));
    push(s, ORANGE);
    job
}

/// Probability of having found `found` or fewer results after `lambda` expected results (Poisson CDF).
fn poisson_cdf(found: u64, lambda: f64) -> f64 {
    let mut term = (-lambda).exp();
    let mut sum = term;
    for k in 1..=found.min(2000) {
        term *= lambda / k as f64;
        sum += term;
    }
    sum.min(1.0)
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        for t in &mut self.tools {
            t.poll();
        }
        if self.tools.iter().any(|t| t.busy()) {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        let time = ctx.input(|i| i.time);

        // ---------- navigation ----------
        egui::SidePanel::left("nav")
            .resizable(false)
            .exact_width(230.0)
            .frame(egui::Frame::new().fill(PANEL).inner_margin(Margin::symmetric(12, 20)).stroke(Stroke::new(1.0, BORDER)))
            .show(ctx, |ui| {
                let mut job = LayoutJob::default();
                job.append("  Address ", 0.0, TextFormat { font_id: FontId::proportional(23.0), color: TEXT, ..Default::default() });
                job.append("Create", 0.0, TextFormat { font_id: FontId::proportional(23.0), color: ORANGE, ..Default::default() });
                ui.label(job);
                ui.add_space(22.0);
                for i in 0..self.tools.len() {
                    if i == 0 || i == 2 {
                        if i == 2 {
                            ui.add_space(14.0);
                        }
                        ui.label(RichText::new(if i == 0 { "   SOLANA" } else { "   EVM" }).size(11.5).strong().color(Color32::from_rgb(130, 112, 108)));
                    }
                    let (title, busy) = (self.tools[i].kind.title(), self.tools[i].busy());
                    if nav_item(ui, self.current == i, busy, title, time) {
                        self.current = i;
                    }
                }
                ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                    ui.label(RichText::new("Keys are made locally from the OS's secure random source and never leave this machine unless you copy or save them.").size(11.5).color(Color32::from_rgb(130, 112, 108)));
                });
            });

        // ---------- device picker ----------
        let bulk_tool = self.tools[self.current].kind.bulk();
        egui::TopBottomPanel::top("device")
            .frame(egui::Frame::new().fill(PANEL).inner_margin(Margin::symmetric(24, 12)).stroke(Stroke::new(1.0, BORDER)))
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Run on").color(MUTED));
                    ui.add_space(6.0);
                    let n = self.gpus.len() + 1;
                    let w = ((ui.available_width() - 90.0 - 10.0 * (n as f32 - 1.0)) / n as f32).clamp(190.0, 320.0);
                    for g in &self.gpus {
                        let integrated = g.vendor.to_lowercase().contains("intel");
                        let tag = if Some(g.index) == self.best { "  ·  fastest" } else if integrated { "  ·  integrated, slow" } else { "" };
                        let sub = if bulk_tool { "not used for bulk wallets".to_string() } else { format!("GPU  ·  {:.1} GB{tag}", g.memory_mb as f64 / 1024.0) };
                        let name = g.name.replace("NVIDIA GeForce ", "").replace("AMD Radeon ", "Radeon ").replace("(R)", "").replace("(TM)", "").replace("Laptop GPU", "Laptop");
                        let r = choice_ex(ui, self.dev == Dev::Gpu(g.index) && !bulk_tool, name.trim(), &sub, ORANGE, Vec2::new(w, 50.0), bulk_tool, bulk_tool);
                        if bulk_tool {
                            r.on_hover_text("Bulk wallets run on the CPU only. Pick a vanity tool to use the GPU.");
                        } else if r.clicked() {
                            self.dev = Dev::Gpu(g.index);
                        }
                    }
                    let sub = format!("{} threads", cpu_threads());
                    if choice(ui, self.dev == Dev::Cpu || bulk_tool, "CPU", &sub, ORANGE, Vec2::new(w, 50.0), false) {
                        self.dev = Dev::Cpu;
                    }
                });
                if self.dev == Dev::Cpu || bulk_tool {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Threads").color(MUTED));
                        ui.add(egui::Slider::new(&mut self.threads, 1..=cpu_threads()));
                    });
                }
                if bulk_tool {
                    ui.add_space(4.0);
                    egui::Frame::new().fill(SELECT_FILL).stroke(Stroke::new(1.0, tint(ORANGE, 160))).corner_radius(8).inner_margin(Margin::symmetric(12, 7)).show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("CPU only").strong().color(ORANGE));
                            ui.label(RichText::new("Bulk wallets don't use the GPU: each random key is instant to make, and the time goes into encoding and saving them. 200,000 wallets take about 1–4 seconds.").color(TEXT));
                        });
                    });
                }
                if self.gpus.is_empty() {
                    ui.label(RichText::new("No usable GPU found, so everything runs on the CPU. If this PC has a graphics card, installing its latest driver turns on GPU mode.").size(12.5).color(WARN));
                }
            });

        // ---------- tool ----------
        let (dev, threads) = (self.dev, self.threads);
        let mut notice: Option<String> = None;
        egui::CentralPanel::default().frame(egui::Frame::new().fill(BG).inner_margin(Margin::symmetric(28, 20))).show(ctx, |ui| {
            let t = &mut self.tools[self.current];
            let busy = t.busy();
            let mut copy: Option<(String, String)> = None;
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.set_width(ui.available_width() - 8.0);
                ui.label(RichText::new(t.kind.title()).size(27.0).strong().color(Color32::WHITE));
                ui.label(RichText::new(t.kind.blurb()).size(14.0).color(MUTED));
                ui.add_space(14.0);

                // Inputs.
                card(ui, "", ORANGE, |ui| {
                    if t.kind.bulk() {
                        num_field(ui, "How many wallets", &mut t.bulk_count, 1..=2_000_000, "", 10.0, busy);
                        return;
                    }
                    let full = ui.available_width() - 30.0;
                    if t.kind == Kind::Create2 {
                        text_field(ui, "Deployer / factory", "0x… address that runs CREATE2", &mut t.deployer, full, 16.0, busy);
                        text_field(ui, "Init code hash", "0x… keccak256(init code), or paste the full init code", &mut t.init, full, 16.0, busy);
                        text_field(ui, "Salt prefix", "optional, e.g. your address if the factory requires it", &mut t.salt_prefix, full, 16.0, busy);
                        ui.add_space(4.0);
                    }
                    let half = (ui.available_width() - 24.0) / 2.0 - 26.0;
                    let (ph, sh) = if t.kind.solana() { ("optional", "optional") } else { ("hex after 0x", "hex") };
                    ui.horizontal(|ui| {
                        text_field(ui, "Starts with", ph, &mut t.prefix, half, 23.0, busy);
                        ui.add_space(8.0);
                        text_field(ui, "Ends with", sh, &mut t.suffix, half, 23.0, busy);
                    });
                    ui.add_space(2.0);
                    match t.expected_tries() {
                        Err(e) if !(t.prefix.is_empty() && t.suffix.is_empty()) => {
                            ui.label(RichText::new(e).color(BAD));
                        }
                        Ok(e) => {
                            ui.horizontal(|ui| {
                                ui.label(preview(t.kind, &t.prefix, &t.suffix));
                                ui.label(RichText::new(format!("   1 in {} per try", human_count(e))).size(13.0).color(MUTED));
                            });
                        }
                        _ => {}
                    }
                    ui.add_space(12.0);
                    let w = ((ui.available_width() - 180.0) / 2.0).clamp(200.0, 330.0);
                    let sz = Vec2::new(w, 52.0);
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new("Letter case").size(13.5).color(MUTED));
                            ui.horizontal(|ui| {
                                if t.kind.solana() {
                                    if choice(ui, !t.ignore_case, "Exact", "only as typed", ORANGE, sz, busy) {
                                        t.ignore_case = false;
                                    }
                                    if choice(ui, t.ignore_case, "Either", "any case · much faster", ORANGE, sz, busy) {
                                        t.ignore_case = true;
                                    }
                                } else {
                                    if choice(ui, t.match_case, "Exact (checksum)", "each letter ×2 time", ORANGE, sz, busy) {
                                        t.match_case = true;
                                    }
                                    if choice(ui, !t.match_case, "Either", "any case · fastest", ORANGE, sz, busy) {
                                        t.match_case = false;
                                    }
                                }
                            });
                        });
                        ui.add_space(14.0);
                        num_field(ui, "Stop after", &mut t.max_results, 1..=100_000, "results", 0.2, busy);
                        if t.kind == Kind::Create {
                            ui.add_space(14.0);
                            num_field(ui, "Deploy nonce", &mut t.nonce, 0..=u32::MAX as u64, "", 0.2, busy);
                        }
                    });
                });
                ui.add_space(14.0);

                // Run.
                ui.horizontal(|ui| {
                    if busy {
                        let stopping = t.run.as_ref().is_some_and(|r| r.stop.load(std::sync::atomic::Ordering::Relaxed));
                        if big_button(ui, "■  Stop", MAROON, !stopping && t.run.is_some()) {
                            if let Some(r) = &t.run {
                                r.stop();
                            }
                        }
                    } else if big_button(ui, "▶  Start", Color32::from_rgb(200, 82, 20), true) {
                        if !t.kind.bulk() {
                            t.hits.clear();
                            t.revealed.clear();
                            t.mass = None;
                        }
                        t.start(dev, threads);
                    }
                    let clear = egui::Button::new(RichText::new("Clear").size(15.0)).corner_radius(12).min_size(Vec2::new(86.0, 46.0));
                    if ui.add_enabled(!busy && (!t.hits.is_empty() || t.tried > 0), clear).clicked() {
                        t.hits.clear();
                        t.revealed.clear();
                        t.mass = None;
                        t.tried = 0;
                        t.rate = 0.0;
                        t.elapsed = 0.0;
                    }
                    ui.add_space(8.0);
                    if let Some((_, since)) = &t.pending {
                        ui.spinner();
                        let s = since.elapsed().as_secs();
                        ui.label(RichText::new(if s >= 2 { format!("Preparing the GPU kernel… {s} s (only slow the first time)") } else { "Starting…".into() }).color(MUTED));
                    } else if t.run.is_some() || t.tried > 0 {
                        let state = if t.run.is_some() { "Running on" } else { "Finished on" };
                        ui.label(RichText::new(format!("{state} {}", t.device)).color(MUTED));
                    }
                });

                if t.run.is_some() || t.tried > 0 {
                    ui.add_space(12.0);
                    let rate = if t.rate > 0.0 { format!("{}/s", human_count(t.rate)) } else { "—".into() };
                    let tiles: Vec<(&str, String)> = if t.kind.bulk() {
                        vec![("Speed", rate), ("Made", format!("{} / {}", human_count(t.tried as f64), human_count(t.bulk_count as f64))), ("Elapsed", format!("{:.1} s", t.elapsed))]
                    } else {
                        let each = match (t.expected_tries(), t.rate > 0.0) {
                            (Ok(e), true) => format!("≈ {}", human_duration(e / t.rate)),
                            _ => "—".into(),
                        };
                        vec![("Speed", rate), ("Tried", human_count(t.tried as f64)), ("Found", format!("{} / {}", t.hits.len(), t.max_results)), ("Each result", each)]
                    };
                    let n = tiles.len() as f32;
                    let tw = ((ui.available_width() - 10.0 * (n - 1.0)) / n).max(140.0);
                    ui.horizontal_wrapped(|ui| {
                        for (label, value) in &tiles {
                            stat(ui, label, value, Color32::WHITE, tw);
                        }
                    });
                    ui.add_space(8.0);
                    if t.kind.bulk() {
                        let f = (t.tried as f32 / t.bulk_count.max(1) as f32).min(1.0);
                        ui.add(egui::ProgressBar::new(f).fill(ORANGE).corner_radius(6).desired_height(8.0));
                    } else if let Ok(e) = t.expected_tries() {
                        let lambda = t.tried as f64 / e;
                        let target = t.max_results.max(1) as f64;
                        let found = t.hits.len() as u64;
                        let unlucky = found < t.max_results && lambda > found as f64 + 1.0 && poisson_cdf(found, lambda) < 0.02;
                        ui.add(egui::ProgressBar::new((lambda / target).min(1.0) as f32).fill(if unlucky { WARN } else { ORANGE }).corner_radius(6).desired_height(8.0));
                        let mut cap = format!("{:.0}% of the expected work", lambda / target * 100.0);
                        if unlucky {
                            cap += &format!("  ·  only a {:.2}% chance of being this unlucky; if it continues, try another device", poisson_cdf(found, lambda) * 100.0);
                        }
                        ui.label(RichText::new(cap).size(12.5).color(if unlucky { WARN } else { MUTED }));
                    }
                }
                if let Some(e) = &t.error {
                    ui.label(RichText::new(e).color(BAD));
                }
                ui.add_space(14.0);

                // Results.
                let have = !t.hits.is_empty() || t.mass.as_ref().is_some_and(|m| m.lock().map(|s| !s.is_empty()).unwrap_or(false));
                ui.horizontal(|ui| {
                    ui.label(RichText::new(if t.hits.is_empty() { "Results".to_string() } else { format!("Results  ({})", t.hits.len()) }).size(17.0).strong().color(Color32::WHITE));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let prefix = if t.kind.solana() { "solana" } else { "evm" };
                        let save = |s: &str| egui::Button::new(RichText::new(s).size(13.5)).corner_radius(8).min_size(Vec2::new(0.0, 30.0));
                        if t.kind.solana()
                            && ui.add_enabled(have, save("Keypair files .json")).on_hover_text("One solana-keygen file per wallet, named <address>.json, into a folder you pick. Use for spl-token create-token, Anchor, Metaplex…").clicked()
                        {
                            let (a, k, _, _) = t.export_rows();
                            let pairs: Vec<(String, String)> = a.into_iter().zip(k).collect();
                            match save_keypairs(&pairs) {
                                Ok(Some((dir, w, sk))) => notice = Some(if sk > 0 { format!("Saved {w} keypair files to {dir} ({sk} already there)") } else { format!("Saved {w} keypair files to {dir}") }),
                                Ok(None) => {}
                                Err(e) => t.error = Some(e),
                            }
                        }
                        if ui.add_enabled(have, save("Combined .csv")).clicked() {
                            let (_, _, header, rows) = t.export_rows();
                            let lines: Vec<String> = rows.iter().map(|r| r.join(",")).collect();
                            match save_lines(&format!("{prefix}_wallets.csv"), Some(&header.join(",")), &lines) {
                                Ok(Some(p)) => notice = Some(format!("Saved {} rows to {p}", lines.len())),
                                Ok(None) => {}
                                Err(e) => t.error = Some(e),
                            }
                        }
                        if t.has_secrets() && ui.add_enabled(have, save("Private keys .csv")).clicked() {
                            let (_, k, _, _) = t.export_rows();
                            match save_lines(&format!("{prefix}_private_keys.csv"), Some("private_key"), &k) {
                                Ok(Some(p)) => notice = Some(format!("Saved {} private keys to {p}", k.len())),
                                Ok(None) => {}
                                Err(e) => t.error = Some(e),
                            }
                        }
                        if ui.add_enabled(have, save("Addresses .csv")).clicked() {
                            let (a, _, _, _) = t.export_rows();
                            match save_lines(&format!("{prefix}_addresses.csv"), Some("address"), &a) {
                                Ok(Some(p)) => notice = Some(format!("Saved {} addresses to {p}", a.len())),
                                Ok(None) => {}
                                Err(e) => t.error = Some(e),
                            }
                        }
                        ui.label(RichText::new("Save:").size(13.0).color(MUTED));
                    });
                });
                if t.kind.bulk() && have {
                    ui.label(RichText::new(format!("CSV holds every generated wallet; the list shows the first {}.", addrgen_core::mass::SHOWN)).size(12.5).color(MUTED));
                }
                if t.hits.is_empty() {
                    ui.label(RichText::new(if busy { "Searching… results appear here as soon as they're found." } else { "Nothing yet." }).color(Color32::from_rgb(130, 112, 108)));
                }
                let (skip, pre, suf) = t.hl;
                let mut save_one: Option<(String, String)> = None;
                for (i, h) in t.hits.iter().enumerate() {
                    ui.add_space(6.0);
                    egui::Frame::new().fill(CARD).stroke(Stroke::new(1.0, BORDER)).corner_radius(10).inner_margin(Margin::symmetric(16, 12)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let first = &h.fields[0];
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("{}", i + 1)).size(14.0).color(MUTED));
                            ui.add_space(4.0);
                            ui.label(highlighted(&first.value, skip, pre, suf, ORANGE, 18.0));
                        });
                        egui::Grid::new(("hit", i)).num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
                            for f in &h.fields[1..] {
                                ui.label(RichText::new(f.name).size(13.0).color(MUTED));
                                let v = if f.secret && !t.revealed.contains(&i) { "•".repeat(32) } else { f.value.clone() };
                                ui.label(RichText::new(v).monospace().size(14.0).color(if f.secret { KEY_COLOR } else { TEXT }));
                                ui.end_row();
                            }
                        });
                        ui.add_space(2.0);
                        ui.horizontal_wrapped(|ui| {
                            if chip(ui, &format!("Copy {}", first.name.to_lowercase()), TEXT).clicked() {
                                copy = Some((first.value.clone(), first.name.to_string()));
                            }
                            if let Some(s) = h.fields.iter().find(|f| f.secret) {
                                if chip(ui, "Copy private key", KEY_COLOR).clicked() {
                                    copy = Some((s.value.clone(), "Private key".into()));
                                }
                                if chip(ui, "Copy both", TEXT).clicked() {
                                    copy = Some((format!("{}\n{}", first.value, s.value), "Address + key".into()));
                                }
                                if t.kind.solana() && chip(ui, "Copy keypair JSON", TEXT).on_hover_text("solana-keygen / CLI format").clicked() {
                                    if let Some(j) = addrgen_solana::keypair_json(&s.value) {
                                        copy = Some((j, "Keypair JSON".into()));
                                    }
                                }
                                if t.kind.solana() && chip(ui, "Save keypair .json", ORANGE).on_hover_text("Saves <address>.json for spl-token create-token, Anchor, Metaplex…").clicked() {
                                    save_one = Some((first.value.clone(), s.value.clone()));
                                }
                                let shown = t.revealed.contains(&i);
                                if chip(ui, if shown { "Hide key" } else { "Show key" }, MUTED).clicked() {
                                    if shown {
                                        t.revealed.remove(&i);
                                    } else {
                                        t.revealed.insert(i);
                                    }
                                }
                            } else if chip(ui, "Copy all", TEXT).clicked() {
                                copy = Some((h.fields.iter().map(|f| format!("{}: {}", f.name, f.value)).collect::<Vec<_>>().join("\n"), "Result".into()));
                            }
                        });
                    });
                }
                if let Some((address, key)) = save_one {
                    match save_keypair(&address, &key) {
                        Ok(Some(p)) => notice = Some(format!("Saved keypair to {p}")),
                        Ok(None) => {}
                        Err(e) => t.error = Some(e),
                    }
                }
                ui.add_space(12.0);
            });
            if let Some((text, what)) = copy {
                ctx.copy_text(text);
                notice = Some(format!("{what} copied"));
            }
        });
        if let Some(n) = notice {
            self.notify(n);
        }

        // ---------- toast ----------
        if let Some((msg, at)) = &self.notice {
            if at.elapsed() < Duration::from_secs(4) {
                egui::Area::new(egui::Id::new("toast")).anchor(Align2::RIGHT_BOTTOM, Vec2::new(-24.0, -24.0)).order(egui::Order::Foreground).show(ctx, |ui| {
                    egui::Frame::new().fill(SELECT_FILL).stroke(Stroke::new(1.0, ORANGE)).corner_radius(10).inner_margin(Margin::symmetric(16, 10)).show(ui, |ui| {
                        ui.label(RichText::new(msg).size(14.5).color(Color32::WHITE));
                    });
                });
                ctx.request_repaint_after(Duration::from_millis(500));
            } else {
                self.notice = None;
            }
        }
    }
}
