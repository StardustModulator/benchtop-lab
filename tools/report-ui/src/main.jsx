// SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
// SPDX-License-Identifier: Apache-2.0
//
// Draws the retry plan with OpenUI and then swaps it in for the static one. The static plan stays on the page
// whenever the program does not parse, a component fails or this script never runs.
import { Renderer } from "@openuidev/react-lang";
import { useState } from "react";
import { createRoot } from "react-dom/client";

import { library } from "./library.jsx";

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // No clipboard API or no permission (some browsers on file://): use the older selection copy.
  }
  const focused = document.activeElement;
  const box = document.createElement("textarea");
  box.value = text;
  box.setAttribute("readonly", "");
  box.style.cssText = "position:fixed;top:0;opacity:0";
  document.body.append(box);
  box.select();
  let copied = false;
  try {
    copied = document.execCommand("copy");
  } catch {
    copied = false;
  }
  box.remove();
  focused?.focus();
  return copied;
}

function App({ program, onSettled }) {
  const [status, setStatus] = useState("");
  // The one action the plan may ask for; anything else in a program is ignored.
  const onAction = async ({ type, params }) => {
    if (type !== "copy_text" || typeof params?.text !== "string") return;
    const copied = await copyText(params.text);
    setStatus(
      copied
        ? `${params.label} copied.`
        : "Copying is blocked in this browser. Select the command above and copy it with the keyboard.",
    );
  };
  return (
    <>
      <Renderer response={program} library={library} onAction={onAction} onError={(errors) => onSettled(!errors.length)} />
      <p className="retry-status" role="status">{status}</p>
    </>
  );
}

const live = document.getElementById("retry-live");
const fixed = document.getElementById("retry-static");
if (live && fixed) {
  const onSettled = (ok) => {
    live.hidden = !ok;
    fixed.hidden = ok;
  };
  createRoot(live, { onUncaughtError: () => onSettled(false) }).render(
    <App program={live.dataset.program} onSettled={onSettled} />,
  );
}
