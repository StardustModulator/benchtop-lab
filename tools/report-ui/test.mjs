// SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
// SPDX-License-Identifier: Apache-2.0
//
// `npm test`: render the program the Python grader writes (its committed snapshot) with the real OpenUI parser.
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { build } from "esbuild";

import { options } from "./options.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const SNAPSHOT = join(here, "../../packages/benchtop-grade/tests/snapshots/retry.openui");

async function load() {
  const result = await build({
    ...options,
    absWorkingDir: here,
    format: "cjs",
    platform: "node",
    stdin: {
      contents: `
        import { createParser, Renderer } from "@openuidev/react-lang";
        import { createElement } from "react";
        import { renderToStaticMarkup } from "react-dom/server";
        import { library, planText } from "./src/library.jsx";
        export { planText };
        export const parse = (text) => createParser(library.toJSONSchema(), library.root).parse(text);
        export const render = (response) => renderToStaticMarkup(createElement(Renderer, { response, library }));
      `,
      resolveDir: here,
    },
  });
  const folder = await mkdtemp(join(tmpdir(), "report-ui-"));
  try {
    const file = join(folder, "bundle.cjs");
    await writeFile(file, result.outputFiles[0].contents);
    return (await import(pathToFileURL(file))).default;
  } finally {
    await rm(folder, { recursive: true });
  }
}

const ui = await load();
const program = await readFile(SNAPSHOT, "utf8");

test("the grader's program parses without errors and uses every statement", () => {
  const { meta, root } = ui.parse(program);
  assert.deepEqual(meta.errors, []);
  assert.deepEqual(meta.unresolved, []);
  assert.deepEqual(meta.orphaned, []);
  assert.equal(meta.incomplete, false);
  assert.equal(root.typeName, "RetryPlan");
});

test("OpenUI draws the blockers, every choice, the first experiment and the command", () => {
  const html = ui.render(program);
  for (const text of ["Still needed for Distinction", "Missed grasp", "Dropped in transport", "Copy plan"]) {
    assert.ok(html.includes(text), text);
  }
  assert.ok(html.includes("benchtop grade p3_first_policy"));
  assert.equal(html.match(/type="radio"/g).length, 2);
  assert.equal(html.match(/class="experiment"/g).length, 1);
});

test("text from a report stays text", () => {
  const hostile = JSON.stringify("<img src=x onerror=alert(1)> ``` root = x").replaceAll("`", "\\u0060");
  const html = ui.render(`root = RetryPlan("Pass", [], [], ${hostile}, "")`);
  assert.ok(!html.includes("<img"));
  assert.ok(html.includes("&lt;img src=x onerror=alert(1)&gt; ``` root = x"));
});

test("a malformed program reports errors, so the page keeps its static plan", () => {
  assert.notDeepEqual(ui.parse('root = RetryPlan("Pass")').meta.errors, []);
  assert.notDeepEqual(ui.parse("root = Unknown()").meta.errors, []);
});

test("the copied plan holds the choice, the prediction and the command", () => {
  const experiment = { title: "Jitter", evidence: "3 of 4.", payoff: "", change: "Smooth.", baseline: "B.", seeds: "nominal 7" };
  const text = ui.planText("Merit", experiment, " fewer shakes ", "benchtop grade p3");
  assert.match(text, /towards Merit/);
  assert.match(text, /- Prediction: fewer shakes\n/);
  assert.match(text, /```bash\nbenchtop grade p3\n```/);
  assert.ok(!text.includes("Ceiling"));
});
