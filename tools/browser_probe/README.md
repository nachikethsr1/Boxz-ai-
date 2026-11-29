# browser_probe

A deliberately small harness that lets the evaluation suite ask behavioural
questions about generated HTML/JavaScript: *does clicking this button actually
change that element?*

## Why jsdom and not a real browser

Measured on the build machine (see `reports/SUITE3A1_REPORT.md`):

| Option | Availability | Cost |
|---|---|---|
| Chromium / Firefox | **absent** from the environment | — |
| Playwright download | CDN unreachable from the sandbox | — |
| Selenium / pyppeteer | not installed (pip install not authorised) | — |
| **jsdom 31.0.1** | installs from the npm registry in **2.5 s** | **275 KB** tarball, **23 MB** installed, 28 packages |
| | runtime cost | **7.7 ms** per fresh document |

## What it can and cannot verify

Verified by probe, not assumed:

| Capability | jsdom |
|---|---|
| `querySelector`, `createElement`, `appendChild`, `classList`, `innerHTML` | yes |
| `addEventListener`, `.click()`, `preventDefault` | yes |
| computed styles from a `<style>` sheet (`color`, `padding`, ...) | **yes** |
| `localStorage` (when given an origin) | yes |
| `setTimeout` | yes |
| layout geometry (`getBoundingClientRect`, `offsetWidth`) | **no — returns 0** |
| canvas 2D | **no** |
| `fetch` | **no** |

So the suite may claim "the click handler updated the DOM" and "the computed
colour is red". It may **not** claim "the element is 200 px wide" or "the canvas
drew a circle". Composition tasks that need canvas are graded on the code they
contain, not on painted output.

## Installation

Optional. The suite runs without it; DOM graders report `unavailable` rather
than silently passing.

```bash
npm install --prefix tools/browser_probe
```

`node_modules/` is gitignored: the pinned version lives in `package.json`.
