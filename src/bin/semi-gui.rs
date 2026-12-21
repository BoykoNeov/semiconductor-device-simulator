//! Desktop GUI: serves the embedded interactive UI on 127.0.0.1 and answers
//! /api/sim with the native Rust core. Fully offline, zero crates.
//! Closing this console window stops the simulator.

use semiconductor::circuit::{circuit_to_json, solve_circuit, CircuitParams};
use semiconductor::dd::{dd_to_json, dd_transient_to_json, solve_dd, solve_dd_transient_ext};
use semiconductor::{simulate, spice_to_json, to_json, Input};
use std::io::{Read, Write};
use std::net::TcpListener;

const UI: &str = include_str!("../ui.html");

fn query_param(query: &str, key: &str) -> Option<f64> {
    for pair in query.split('&') {
        let mut it = pair.splitn(2, '=');
        if it.next() == Some(key) {
            return it.next().and_then(|v| v.parse().ok());
        }
    }
    None
}

fn handle(mut stream: std::net::TcpStream) {
    let mut buf = [0u8; 8192];
    let n = match stream.read(&mut buf) {
        Ok(n) => n,
        Err(_) => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let path = req
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("/")
        .to_string();
    let (content_type, body) = if let Some(q) = path.strip_prefix("/api/circuit?") {
        let g = |k: &str, d: f64| query_param(q, k).unwrap_or(d);
        ("application/json", circuit_to_json(&solve_circuit(&CircuitParams {
            kind: g("kind", 0.0) as usize,
            device: g("d", 0.0) as usize,
            era: g("e", 3.0) as usize,
            amp: g("amp", 10.0),
            freq: g("freq", 50.0),
            r_load: g("rload", 1000.0),
            c_filt: g("cfilt", 0.0),
            temp_c: g("t", 25.0),
        })))
    } else if let Some(q) = path.strip_prefix("/api/dd-transient?") {
        let g = |k: &str, d: f64| query_param(q, k).unwrap_or(d);
        let input = Input {
            device: g("d", 0.0) as usize,
            era: g("e", 3.0) as usize,
            v_main: g("v0", 0.7),
            v_ctrl: g("vc0", 0.0),
            temp_c: g("t", 25.0),
            doping_scale: g("dop", 0.0),
            geom_scale: g("geom", 1.0),
            light: g("light", 0.0),
            ..Default::default()
        };
        ("application/json", dd_transient_to_json(&solve_dd_transient_ext(
            &input, g("v0", 0.7), g("vc0", 0.0), g("v1", -5.0), g("vc1", 0.0), g("rmain", 0.0), g("rctrl", 0.0))))
    } else if let Some(q) = path.strip_prefix("/api/dd?") {
        let g = |k: &str, d: f64| query_param(q, k).unwrap_or(d);
        let input = Input {
            device: g("d", 0.0) as usize,
            era: g("e", 3.0) as usize,
            v_main: g("v", 0.7),
            v_ctrl: g("vc", 0.0),
            temp_c: g("t", 25.0),
            doping_scale: g("dop", 0.0),
            geom_scale: g("geom", 1.0),
            light: g("light", 0.0),
            ..Default::default()
        };
        ("application/json", dd_to_json(&solve_dd(&input)))
    } else if let Some(q) = path.strip_prefix("/api/sim?") {
        let g = |k: &str, d: f64| query_param(q, k).unwrap_or(d);
        let input = Input {
            device: g("d", 0.0) as usize,
            era: g("e", 3.0) as usize,
            v_main: g("v", 0.7),
            v_ctrl: g("vc", 0.0),
            temp_c: g("t", 25.0),
            doping_scale: g("dop", 0.0),
            geom_scale: g("geom", 1.0),
            light: g("light", 0.0),
            stress_hours: g("hours", 1000.0),
            esd_kv: g("esd", 0.0),
            dvdt: g("dvdt", 1.0),
        };
        ("application/json", to_json(&simulate(&input)))
    } else if let Some(q) = path.strip_prefix("/api/spice?") {
        let g = |k: &str, d: f64| query_param(q, k).unwrap_or(d);
        ("application/json", spice_to_json(
            g("d", 0.0) as usize,
            g("e", 3.0) as usize,
            g("v", 0.75),
            g("vc", 0.0),
        ))
    } else if path == "/" || path.starts_with("/index") {
        ("text/html; charset=utf-8", UI.to_string())
    } else {
        ("text/plain", "not found".to_string())
    };
    let status = if body == "not found" { "404 Not Found" } else { "200 OK" };
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn open_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let no_open = args.iter().any(|a| a == "--no-open");
    let mut port: u16 = 8765;
    for w in args.windows(2) {
        if w[0] == "--port" {
            port = w[1].parse().unwrap_or(8765);
        }
    }
    let mut listener = None;
    for p in port..port + 30 {
        if let Ok(l) = TcpListener::bind(("127.0.0.1", p)) {
            port = p;
            listener = Some(l);
            break;
        }
    }
    let listener = listener.expect("could not bind a local port");
    let url = format!("http://127.0.0.1:{port}/");
    println!("Semiconductor device simulator (Rust core, offline)");
    println!("Open {url}  — close this window to stop.");
    if !no_open {
        open_browser(&url);
    }
    for stream in listener.incoming() {
        if let Ok(s) = stream {
            std::thread::spawn(move || handle(s));
        }
    }
}
