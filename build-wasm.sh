#!/usr/bin/env bash
# Build the WASM core and embed it (base64) into a single-file browser app.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --lib --target wasm32-unknown-unknown
mkdir -p web
cp target/wasm32-unknown-unknown/release/semiconductor.wasm web/semiconductor.wasm
python3 - <<'PY'
import base64, pathlib
wasm = pathlib.Path("web/semiconductor.wasm").read_bytes()
html = pathlib.Path("src/ui.html").read_text()
assert "__WASM_B64__" in html
out = html.replace("__WASM_B64__", base64.b64encode(wasm).decode())
pathlib.Path("web/index.html").write_text(out)
pathlib.Path("index.html").write_text(out)  # served by GitHub Pages
print(f"web/index.html written ({len(out)//1024} KB, wasm {len(wasm)//1024} KB)")
PY
