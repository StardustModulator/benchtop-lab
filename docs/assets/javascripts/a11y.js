// SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
// SPDX-License-Identifier: Apache-2.0
//
// Keyboard access for wide tables and code (WCAG 2.1.1). Material wraps each table in `.md-typeset__scrollwrap`.
// When a table or a code block is wider than the column (phones, long reference tables), only a pointer could
// scroll it. An element that overflows becomes focusable (a table also becomes a labelled region), so Tab
// reaches it and the arrow keys scroll it; one that fits stays out of the tab order. Runs on first load, after
// every instant navigation and on resize.
(function () {
  function label(wrapper) {
    const caption = wrapper.querySelector("caption");
    const text = caption ? caption.textContent.trim() : "";
    return text ? "Table: " + text + " (scrolls sideways)" : "Table (scrolls sideways)";
  }

  // Make `element` focusable while it overflows (and `allowed` is not false). Only attributes this script added
  // are ever removed, so anything Material itself marks focusable stays that way.
  function toggle(element, attributes, allowed) {
    // Any overflow counts: a box one pixel too wide (subpixel table widths) still scrolls, so it needs a tab stop.
    const overflows = allowed !== false && element.scrollWidth > element.clientWidth;
    if (overflows && !element.hasAttribute("tabindex")) {
      element.dataset.a11yScroll = "true";
      Object.keys(attributes).forEach(function (name) {
        element.setAttribute(name, attributes[name]);
      });
    } else if (!overflows && element.dataset.a11yScroll === "true") {
      delete element.dataset.a11yScroll;
      Object.keys(attributes).forEach(function (name) {
        element.removeAttribute(name);
      });
    }
  }

  function update() {
    document.querySelectorAll(".md-typeset__scrollwrap").forEach(function (wrapper) {
      toggle(wrapper, { tabindex: "0", role: "region", "aria-label": label(wrapper) });
    });
    // Code, display maths, diagrams and long tab bars scroll inside their own box on narrow screens.
    document.querySelectorAll(".md-typeset :is(pre > code, div.arithmatex, .katex-display, .mermaid, .tabbed-labels)").forEach(function (box) {
      // One tab stop per equation: skip the inner KaTeX box when its arithmatex wrapper already scrolls.
      const wrapper = box.matches(".katex-display") ? box.closest("div.arithmatex") : null;
      if (wrapper && wrapper.dataset.a11yScroll === "true") {
        toggle(box, { tabindex: "0" }, false);
        return;
      }
      toggle(box, { tabindex: "0" });
    });
  }

  let pending = 0;
  window.addEventListener("resize", function () {
    window.cancelAnimationFrame(pending);
    pending = window.requestAnimationFrame(update);
  });
  document$.subscribe(update);
  // Web fonts can arrive after the first pass and change which blocks overflow.
  if (document.fonts) {
    document.fonts.ready.then(update);
  }
})();
