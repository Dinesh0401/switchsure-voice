import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

// Exercise the actual build from a project subpath as used by GitHub Pages.
const page = new URL("https://example.org/switchsure-voice/");
const html = await readFile("dist/index.html", "utf8");
const assets = Array.from(html.matchAll(/(?:src|href)="([^"]+)"/g), (match) => match[1]);
assert(assets.some((path) => path.endsWith(".css")), "Missing stylesheet");
assert(assets.some((path) => path.endsWith(".js")), "Missing application");
const scripts = [];
for (const path of assets) {
  const url = new URL(path, page);
  assert(url.href.startsWith(page.href), "Asset escapes the project URL");
  const content = await readFile(join("dist", path), "utf8");
  assert(content.length > 0, "Empty asset");
  if (path.endsWith(".js")) scripts.push(content);
}
assert(scripts.some((script) => script.includes("demo-switchsure-v1")), "Missing prepared review");
