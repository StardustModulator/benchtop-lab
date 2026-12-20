// SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
// SPDX-License-Identifier: Apache-2.0
//
// Builds the offline OpenUI renderer of the HTML report card into the benchtop-grade package, with its licence
// notices and the report font.
//
//   npm run build   write the files
//   npm run check   exit 1 if a committed file is out of date
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

import { options } from "./options.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "../..");
const assets = join(root, "packages/benchtop-grade/src/benchtop_grade/report/assets");
const font = join(root, "docs/assets/fonts/dune-rise");
const MAX_BYTES = 512 * 1024; // Half a MiB for scripts. Full report remains capped at 1,500,000 bytes in pytest.
const ALLOWED = new Set(["MIT", "ISC", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0"]);

const fail = (message) => {
  console.error(`✕ ${message}`);
  process.exit(1);
};

const result = await build({
  ...options,
  absWorkingDir: here,
  entryPoints: ["src/main.jsx"],
  format: "iife",
  metafile: true,
  minify: true,
  platform: "browser",
  target: ["es2022"],
});
const banner = "/* SPDX-License-Identifier: Apache-2.0 AND MIT. Built by tools/report-ui; licences: report-ui-notices.txt */\n";
// The script is inlined in HTML, where these two sequences would change how the page is parsed.
const script = banner + result.outputFiles[0].text.replaceAll("<!--", "\\x3C!--").trimEnd() + "\n";
if (/<\/script/i.test(script)) fail("the bundle contains </script>, which would end the inline script early");
const network = /posthog|cloudfront|\bfetch\s*\(|XMLHttpRequest|sendBeacon|new WebSocket|new EventSource/i.exec(script);
if (network) fail(`the bundle contains network code (${network[0]}); the report must stay offline (ADR-001)`);
if (Buffer.byteLength(script) > MAX_BYTES) fail(`the bundle is ${Buffer.byteLength(script)} bytes, over ${MAX_BYTES}`);

// Only packages whose code is really in the bundle need a notice.
const [output] = Object.values(result.metafile.outputs);
const packages = new Set(
  Object.entries(output.inputs)
    .filter(([, input]) => input.bytesInOutput > 0)
    .map(([path]) => /.*node_modules\/((?:@[^/]+\/)?[^/]+)/.exec(path)?.[1])
    .filter(Boolean),
);
const notices = [
  "Third-party software and font in this report card.",
  "Changed from upstream: @openuidev/lang-core without its telemetry module, zod without its translations.",
];
for (const name of [...packages].sort()) {
  const folder = join(here, "node_modules", name);
  const { license, version } = JSON.parse(await readFile(join(folder, "package.json"), "utf8"));
  if (!ALLOWED.has(license)) fail(`${name} is ${license}, which is not on the allowlist`);
  let text = await readFile(join(folder, "LICENSE"), "utf8").catch(() => null);
  // The OpenUI packages come from one repository; some omit the copy of its licence file.
  if (text === null && name.startsWith("@openuidev/")) {
    text = await readFile(join(here, "node_modules/@openuidev/react-lang/LICENSE"), "utf8");
  }
  if (text === null) fail(`${name} ships no LICENSE file; add its notice by hand`);
  notices.push(`${"-".repeat(72)}\n${name} ${version} (${license})\n\n${text.trim()}`);
}
const fontLicence = await readFile(join(font, "License.txt"));
notices.push(`${"-".repeat(72)}\nDune Rise (OFL-1.1), unmodified\n\n${fontLicence.toString("utf8").trim()}`);
const tidy = (text) => text.replace(/\r\n/g, "\n").replace(/[ \t]+$/gm, "").trimEnd() + "\n";

const files = {
  "report-ui.js": Buffer.from(script),
  "report-ui-notices.txt": Buffer.from(tidy(notices.join("\n\n"))),
  "fonts/Dune_Rise.woff2": await readFile(join(font, "Dune_Rise.woff2")),
  "fonts/License-Dune-Rise.txt": fontLicence,
};
const check = process.argv.includes("--check");
for (const [name, content] of Object.entries(files)) {
  const path = join(assets, name);
  if (check) {
    const current = await readFile(path).catch(() => null);
    if (!current?.equals(content)) fail(`${name} is out of date; run \`npm run build\` in tools/report-ui`);
  } else {
    await mkdir(dirname(path), { recursive: true });
    await writeFile(path, content);
  }
  console.log(`✓ ${name} ${content.length.toLocaleString("en")} bytes`);
}
