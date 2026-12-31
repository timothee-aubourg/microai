# Working on microAI

This file is for anyone changing the course, people and coding agents alike.
Read it before you edit a chapter.

## What the course is

`docs/` is the website (GitHub Pages serves it from `main`, folder `/docs`).
Each chapter is one HTML page plus a Python script in `code/` that implements
the idea with numpy. The shared runtime is `docs/assets/micro.js` (page chrome,
widgets, and a GPT forward pass that runs the trained weights in the browser).
The chapter list and the top bar live in `M.chapters` in that file.

## How a chapter teaches

Chapters 1 and 2 are the reference for the house style. Each section follows
this order:

1. **Question.** The problem in plain words.
2. **Worked example by hand.** Something small enough to follow on paper.
3. **Diagram.** An inline SVG figure (`<figure class="fig">`) drawn with the
   page's own colours (`.bx`, `.bx-fwd`, `.ln`, `.t-muted` …), so it works in
   dark mode.
4. **Definition at first use.** Every new term gets a `<div class="def">` box
   with `<dfn>term</dfn>` where it first appears, and an entry in
   `docs/assets/glossary.js`. Later uses link to it:
   `<a class="term" href="glossary.html#key">term</a>`.
5. **Experiment.** A `<section class="bench">` with a "Try this" line, followed
   by a **"What you should have seen"** paragraph that explains the result.
6. **Formula,** introduced only after the idea, with each symbol explained.
7. **Code** from `code/`, with a sentence on what each function does.
8. **Recap.** A `<div class="recap">` with three to five bullets at the end.

Two more pieces come from the
table `M.lesson` in `docs/assets/micro.js` (one entry per chapter):

- **A first question.** It opens the list of questions and answers at the end of
  the chapter.
- **The closing sentence.** It stands in large type where the explanation ends.

A new chapter needs an entry in that table. The answer and the line to keep
must follow from the chapter's own text and numbers.

Every chapter now has the definition boxes, worked examples, glossary
entries and recap of chapters 1 and 2. A new chapter is not finished without
them.

**Make it stick.** Reading an idea is not having it. The point of the
activities is to make the reader rebuild the mechanism from memory, so every
one of them comes from the chapter's central idea, in the forms that work:

- **Predict, then work it out.** Every chapter has one task for paper and a
  pencil in a `<section class="yourturn">` (see chapter 1 for the markup). It
  opens with `<p class="predict">`: a guess the reader commits to in ten
  seconds about the task's punchline. Then two to four steps, and the full
  working in `<details class="answer">` as an `<ol class="worked">` with one
  item per step (the page reveals them one at a time), closing with "Your
  prediction:" and the answer. It practises the central idea on new, small
  numbers, not the worked example again. In the chapters about agents the
  task is to trace, count or decide on paper.
- **Act it out,** only where the mechanism has a natural physical form:
  a `<section class="actout">` with roles or objects, two to four steps, and
  what playing it shows. It must follow the mechanism faithfully.

Every number in a task and its answer is checked by running it. Made-up
example data is labelled as such. Answers and controls are hidden when printed.

Optional maths goes in a folded `<details class="refresher">`. Step-by-step
animations use `M.stepper` (see the BPE walkthrough in chapter 2).

Every number quoted in the text must come from running the code or the data,
not from memory. If a widget's behaviour is described, check it in the browser.

The course does not credit named individuals as inspiration.

## How a page looks

White paper, one typeface (Libre Franklin), and one dark picture beside the text.
The colours are variables at the top of `docs/assets/style.css`.

- **The layout is made by the shared script.** A chapter is written as a plain
  list of paragraphs, figures, experiments and exercises. `form()` in
  `docs/assets/micro.js` puts every figure, film, experiment or long listing on
  the right, where it stays in view while the paragraphs around it are read. On
  a phone the picture follows its paragraphs. A listing of up to eight lines
  stays in the text, and a table moves to the right only when its section has no
  other picture.
- **The end of a chapter holds what is not the explanation**: the closing
  sentence, the exercises, the questions with their answers, a summary, the code
  under "Build it" and what the chapter leaves out. All but the first are folded.
- **Write for that layout.** One idea for each section, and one picture for each
  idea. The paragraph after an experiment says what it shows. The labels "Try
  this" and "What you should have seen" are not displayed.
- **Three colours carry meaning** in the pictures: blue (`--fwd`) for values
  flowing forward and for the selected thing, pink (`--grad`) for gradients and
  errors, amber (`--prob`, `--prob-fill`) for probabilities. Never write a colour
  value in a page: use the variables, and `M.css('--fwd')` inside a canvas. The
  pictures are always dark, so call an arrow white and not black.
- **Four more colours say "which one".** `--pig1` to `--pig4` tell apart several
  things of the same kind. They never encode a value, and each use also carries a
  number or a label.
- **Light and dark.** The page follows the setting of the device until the reader
  chooses in "Contents"; `docs/assets/theme.js` applies the choice before the page
  is drawn.
- **Phone first.** Check every change at a width of 390 px, and make sure the page
  does not scroll sideways.

### A chapter in lesson form

Chapter 4 is written for this design from the start, and the other chapters will
follow. Its text is cut into lessons, each lesson into steps, and every step has
its own picture that the reader can change. The text is the JSON block `#book` in
the page, the pictures are in `docs/assets/ch04.js`, and `docs/assets/guide.js`
shows them. A new chapter in this form needs the same three pieces.

### How the text is written

Say in the first lines what the chapter explains. Use plain sentences with real
reasons between them. Leave out riddles, sentences of the form "not x but y",
closing punchlines, repeated patterns of three, and words such as "simply" or
"crucial" that add nothing.

## Code listings, figures and phones

- **A listing folds, and has an outline.** The shared script wraps every
  `<pre class="code" data-src="...">` in a cell with two views. "Code" is the
  listing. "Outline" is drawn from the listing itself: one box per function
  with the first line of its docstring, one step per commented line, and loops
  and tests with what they govern indented under them. A phone opens on the
  outline, a wide screen on the code, and the reader's last choice is kept.
  So the comments are the outline. Give each function a one-line docstring and
  put a short trailing comment on the lines that carry the idea. Do not write
  a separate summary of the code in the page.
- **A figure opens to fill the screen.** On a phone every `<figure class="fig">`
  gets an "Enlarge" button, and a wide diagram is turned on its side. Draw
  figures on the usual 760-wide grid and they need nothing else.
- **Readers find things by your headings.** `tools/build_site.py` collects the
  `<h2>` of every chapter into `docs/assets/search.js`. The search box of the
  contents page looks through those headings, the chapter titles and one-line
  summaries in `M.chapters` and `M.blurbs`, and the glossary. So a heading
  should say what its section is about, and a new term needs its glossary
  entry to be found. The contents page also offers a returning reader the
  chapter they opened last. All of that is kept in the reader's browser and nowhere else.
- **The site stays plain files.** No framework and no build step for the
  pages: a page must open from a folder with no server. A manifest and a small
  worker (`docs/manifest.webmanifest`, `docs/sw.js`) let a phone install the
  course and keep it for use without a network. The worker saves every file
  under `docs/` when it installs, from the list in `docs/sw-files.js`; after
  any change under `docs/` run `python3 tools/build_sw_manifest.py` (the check
  fails on a stale list). The worker asks the network first, so it never serves
  an old page to a reader who is online.

## Checking your change

```bash
python3 tools/check_site.py          # links, glossary keys, JS/Python parity,
                                     # and every page in headless Chromium
python3 tools/check_site.py --fast   # the same without the browser pass
```

Both must pass before a pull request is merged.

## Pull requests

Work on a branch named `type/short-slug` (`docs/`, `feat/`, `fix/`, `test/`)
and open a pull request with a conventional-commit title. Do not push to
`main`. One topic per pull request.
