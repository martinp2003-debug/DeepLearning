# UX review: a first-time student

Walkthrough of the whole UI in a real browser, playing a student who has never opened the app and has an
exam soon. Journeys:

1. Build the reference CNN from scratch and explain the numbers
2. Change one hyperparameter and understand the new shape
3. PyTorch vs Keras for a 2-layer bidirectional LSTM
4. Multi-head attention shapes (Transformer encoder preset)
5. Paste course PyTorch code
6. Make mistakes and recover from the messages alone
7. Keyboard only: 3-layer MLP
8. 1024 px and 1920 px wide, light and dark

**Severity.** *Blocker*: wrong answer, lost work, or the student is stuck. *Friction*: hesitation, hidden
step, extra clicks. *Polish*: small roughness.

**Status.** Every finding in the tables below is fixed. See *Not fixed* for what was left out and why.

## Blockers

| # | Journey | What happened | Fix |
|---|---|---|---|
| B1 | 6 | Conv2d then Linear without Flatten gives `(16, 64, 126, 128)` and 18 048 parameters with no visible sign that something is off. The note is hidden in the collapsed row. | Show the note on the layer card and under the table row. |
| B2 | 1, 7 | After adding a layer the dialog keeps the old search: typing `maxpool` next gives `convmaxpool`, "No layer found". | Clear the search every time the dialog closes. |
| B3 | 1, 7 | With an image input, `conv` + Enter adds **Conv1d**, which fails. Nothing shows which entry Enter will pick, and arrow keys do nothing. | Rank matches by the rank of the current tensor, highlight the active entry, support ↑ ↓. |
| B4 | 1, 7 | Focus drops to the page after adding a layer: a keyboard user restarts from the top bar each time. Duplicate and Delete have the same kind of problem. | Focus the first field of the new row; after Delete, focus the neighbour. |
| B5 | 1 | Clear, build a new network, then Undo: the new network is destroyed and cannot be recovered. Deleting a layer cannot be undone at all. | Undo is reversible, says what it undoes, and covers Delete. |
| B6 | 6 | The error list is frozen: it still lists fields already fixed and layers already deleted. It is at the top of the panel, with no link to the fields, so the faulty field can be off screen. | Derive the list from the live errors, make each entry jump to its field, scroll to the first one, repeat the message on the card. |
| B7 | 6 | When a layer fails, the summary reads "Output —, Trainable params 0", as if the network had no parameters. | Say which layer stopped the calculation, link to it, and mark the totals as partial. |
| B8 | 5 | Code without a `# input:` comment silently keeps the current input. After a Transformer preset, an imported CNN fails at layer 1 on `[16,64]`. | Input shape field in the import dialog, with a warning when its rank does not fit the first layer. |
| B9 | 5 | The list of skipped lines disappears with the dialog, so the results look complete when layers are missing. | Keep a dismissible notice listing the skipped lines next to the layers. |

## Friction

| # | Journey | What happened | Fix |
|---|---|---|---|
| F1 | 1 | First visit: a full CNN and a table of numbers, with no hint of where to start or that rows open. | One dismissible "how it works" line, and a chevron on each table row. |
| F2 | 1, 2 | `stride`, `dilation`, `groups`, `count_include_pad`, `affine`, `norm_first`… have no help; two tooltips are in French; nothing shows that a tooltip exists. | Glossary for every parameter, dotted underline on labels. |
| F3 | 2 | Formulas use p, d, k, s, g without saying which field each one is. | "Where" line under the formulas. |
| F4 | 2 | After Calculate, the previous value is gone, so the effect of the change must be remembered. | The explanation shows the shape and count before the last change. |
| F5 | 3 | Switching to Keras changes the count by 1 024 with no reason given. The student must diff two tables from memory. | The explanation gives the other framework's count and why it differs. |
| F6 | 3 | Raw TeX in a label: `D·H_{out} = 2\cdot64`. | Plain-text label. |
| F7 | 6 | Messages state the problem but not the way out: `H output = -71 < 1`, `[16,3,128,128]`, `integers expected`. | Reword with the cause and the fix. |
| F8 | 6 | Layers after the failing one show only "—". | "Waiting for layer N to be fixed". |
| F9 | 1 | After Clear and one Add, the table still says "The network has no layers". | Message for "layers added, not calculated yet". |
| F10 | 8 | At 1024 px the first keystroke makes the "Not calculated yet" badge wrap, which pushes the whole page down while typing. | Move the badge to the results toolbar, which has a fixed height. |
| F11 | 8 | At 1024 px formulas are cut on the right, because the explanation is as wide as the scrolled table. | The explanation keeps the width of the visible panel. |
| F12 | 5 | Import dialogs are 384 px wide (a base class wins over the intended width), so code wraps badly. | Use the intended width. |
| F13 | 4 | `N·h·L·S` and `θ` are never defined. | Symbol line next to the facts, "Parameters (θ)". |
| F14 | 1 | Keras students search for `dense`, `fc` or `batch norm` and find nothing. | Search aliases, spaces ignored. |

## Polish

| # | Journey | What happened | Fix |
|---|---|---|---|
| P1 | 8 | Outdated shapes on the cards have a contrast of 2.4:1 (light) and 3.0:1 (dark). | Full muted colour (≥ 4.5:1). The inactive tab label (4.2:1 in light) too. |
| P2 | 1 | Pooling layers use the convolution colour although the palette has a pooling green. | Pooling category in the UI. |
| P3 | – | The browser requests a missing favicon (404 in the console). | Inline SVG icon. |

## Not fixed

| Journey | What remains | Why |
|---|---|---|
| 5 | `forward()` is not followed: a `pool` called twice, `F.relu` or `torch.flatten` are missing from the imported network. They are listed as skipped lines, except the second use of a module. | Needs a data-flow reader in `src/engine/io/pytorch.ts`: a feature, not a UI fix. Most course code is written this way, so it is the best next step. |
| 5 | `nn.Linear(512, num_classes)` is skipped even when `num_classes=10` is a default argument. | Same parser work. |
| 5 | When the code says `nn.Linear(28800, …)` but the computed size differs, only a collapsed note mentions the declared size. | Needs the declared sizes in the import result. Would catch most missing Flatten or pooling layers. |
| 8 | Below about 1270 px the table scrolls sideways (Cumulative, Activations). | Dropping columns would hide figures that exercises ask for. |
| 8 | No phone layout. | Outside the stated range (1024 px and up). |

## Tests

`tests/e2e/student.spec.ts` replays journeys 1, 2, 3, 5, 6, 7 and 8, plus undo. `layerSearch.test.ts`,
`messages.test.ts` and `labels.test.ts` cover search order, message wording and labels.
