# Working on microAI

This file is for anyone changing the course, people and coding agents alike.
Read it before you edit a chapter.

## What the course is

`docs/` is the website (GitHub Pages serves it from `main`, folder `/docs`).
Each chapter is one HTML page plus a Python script in `code/` that implements
the idea with numpy. The shared runtime is `docs/assets/micro.js` (page chrome,
widgets, and a GPT forward pass that runs the trained weights in the browser).
The chapter list and the top bar live in `M.chapters` in that file.

## The form of a chapter

A reader sees one step at a time: a heading, a short text and one picture, with a bar at the
bottom that goes to the next step. `form()` in the shared script makes the steps from a plain
page, one step for each `<h2>`.

1. **Opening.** Two or three sentences say what the chapter explains. A small example with a
   picture follows. No quiz, no question to the reader, no story about a wall or a mystery.
2. **Steps.** Six to thirteen steps with 60 to 120 words each and at most one picture, film or
   experiment. The heading is a sentence that states what the step shows ("A learning rate that
   is too large makes the loss grow"). Each step uses only what the steps before it have
   explained. A step with more than 175 words is divided by the script, which is a sign that it
   should be written again.
3. **Experiments.** The text of the step says what to press, which numbers appear and what they
   mean. There is no separate "Try this" and "What you should have seen".
4. **Terms.** A new term stands in `<dfn>` in the sentence that explains it, and has an entry in
   the glossary. Later uses link to it.
5. **The end.** Three to five sentences to remember stand open. Exercises, questions with their
   answers, formulas, code and what the chapter simplifies are folded under them.

Before writing, put the reasoning down as numbered statements and check that each one follows
from the ones before it. Write the text from this list.

## How the text is written

- Use plain sentences. "So", "because" and "therefore" stand only where the second statement
  really follows from the first.
- Leave out: "not x but y", closing punchlines, repeated patterns of three, questions that the
  text answers itself, announcements ("here is the key point"), comparisons with people, and
  words such as "simply", "crucial", "powerful", "everything", "exactly".
- One comparison with an everyday object is enough for an idea, and the text returns from it to
  the thing itself.
- Every number comes from the program, the data or the experiment on the page. Run it and look.

## What to check before publishing

- Every step at a width of 320, 390 and 1280 pixels: no text cut or on top of another text, no
  button lower than 32 pixels, no page wider than the screen, at most about two screens for a
  step on a phone.
- Contrast of every text in the light and the dark theme, on buttons and inside pictures too: at
  least 4.5 to 1.
- Drawings on the 760-wide grid become small on a phone. Prefer two narrow drawings to a wide one.

## Exercises

A chapter has one task for paper and pencil in a `<section class="yourturn">` with the full working
in `<details class="answer">`. It uses new, small numbers. A `<section class="actout">` is there only
where the mechanism has a natural physical form. Every number in a task is checked by running it.
Made-up example data is labelled as such. The table `M.lesson` in `docs/assets/micro.js` has one entry
for each chapter with the first question of the end and the closing sentence.

## How a page looks

White paper, one typeface (Libre Franklin), and one dark picture for each step.
The colours are variables at the top of `docs/assets/style.css`.

- **The layout is made by the shared script.** A wide window has three columns. On the left stand the
  contents of the course. In the middle stands the open step: its film comes directly under the
  heading, a drawing after the first paragraph, an experiment after the text that explains it. When
  the middle is at least 1,100 px wide, text and picture stand side by side. On the right stand the
  things of the open step and, below them, a timeline of the concepts of the chapter. Below 1,280 px the right
  column becomes a drawer, below 1,000 px the left one too. On a phone two buttons at the top open them.
- **A release shows at once.** `build_sw_manifest.py` writes the version of the style and script files
  into every page (`style.css?v=…`). Without it, some browsers join a new page with old files.
- **The timeline writes itself.** A word in `<dfn>` appears at the step that defines it. A step without
  one appears with its heading. So mark each new term once, where it is explained.
- A listing of up to eight lines stays in the text.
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

### Chapter 4

Chapter 4 looks like the others but is stored in another way. Its text is the JSON block `#book`
in the page, divided into two lessons. Its pictures are in `docs/assets/ch04.js`, and
`docs/assets/guide.js` shows them. Write new chapters as plain pages, as described above.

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
