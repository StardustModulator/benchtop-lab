// SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
// SPDX-License-Identifier: Apache-2.0
//
// esbuild options shared by the build and the tests.
import { readFile } from "node:fs/promises";

// @openuidev/lang-core 1.3.1 carries an opt-in PostHog client. ADR-001 allows no telemetry code at all, so its
// module is replaced by one that reports "off" and has no address to send to. The export names are the ones that
// pinned version uses; the check fails the build if an upgrade changes them.
const NO_TELEMETRY = `
const off = () => false;
export { off as a, off as i, off as o };
export const c = () => ({ id: null, isCI: true });
export const r = () => { throw new Error("telemetry was removed from this build"); };
export const s = () => "";
export const n = 0;
export const t = "";
`;
const SHARED_EXPORTS =
  "export { isTelemetryDisabled as a, detectCI as c, isRuntimeTelemetryEnabled as i, " +
  "TELEMETRY_REQUEST_TIMEOUT_MS as n, isTruthyEnv as o, getPostHogConfig as r, normalizeProjectIdentity as s, " +
  "PROJECT_ID_SALT as t };";

const offline = {
  name: "offline",
  setup(build) {
    build.onLoad({ filter: /@openuidev[\\/]lang-core[\\/]dist[\\/]shared-[\w-]+\.mjs$/ }, async ({ path }) => {
      if (!(await readFile(path, "utf8")).includes(SHARED_EXPORTS)) {
        throw new Error(`${path} changed: review its telemetry code and update options.mjs`);
      }
      return { contents: NO_TELEMETRY, loader: "js" };
    });
    // The inspector is development-only; make sure it can never be pulled in.
    build.onLoad({ filter: /@openuidev[\\/]devtools[\\/]/ }, () => ({ contents: "export {}", loader: "js" }));
    // Zod's 40-odd error translations; the report never shows a Zod message.
    build.onLoad({ filter: /zod[\\/]v4[\\/]locales[\\/]index\.js$/ }, () => ({
      contents: 'export { default as en } from "./en.js";',
      loader: "js",
    }));
  },
};

export const options = {
  bundle: true,
  charset: "utf8",
  define: { "process.env.NODE_ENV": '"production"' },
  jsx: "automatic",
  legalComments: "none", // every licence is in report-ui-notices.txt
  logLevel: "warning",
  plugins: [offline],
  write: false,
};
