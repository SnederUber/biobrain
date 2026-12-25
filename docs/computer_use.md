# Using a computer like a person: eyes on the screen, keyboard, mouse, skill work

`include/biobrain/agent.hpp`, `src/agent.cpp`, `include/biobrain/pc.hpp`,
`src/pc.cpp`. Three layers:

1. **Skill engine** — what the person actually produces: code, science
   simulations, brand design, websites, data analysis, writing, grounded QA.
2. **Virtual desktop + computer-use agent** — a 960×600 desktop with editor,
   terminal, canvas and browser windows, rendered to 64×64, fed into the same
   eyes (retina → LGN → V1 → streams → IT) every step. The agent opens apps,
   focuses windows with clicks, types text line by line via the keyboard,
   presses Ctrl+S / Enter / Ctrl+C, runs commands in a terminal, and records
   each percept → action → result step. Used by the work "studio" business
   and by the life sim on computer days.
3. **Real desktop on the host** — `PcHost` Windows SendInput / Linux xdotool
   input plus real screen capture (Windows GDI BitBlt, Linux ImageMagick
   `import` / `ffmpeg` fallback), driven by `--computer-use`.

## Skills

Every task goes through `SkillEngine::do_task(request, kind_hint)`. Routing
is keyword-based (`route`) unless a kind is given. Results always carry
`ok`, `verification`, `confidence`, `score`, `files`, `source_title/url`,
and practice the matching `SkillBook` skill (XP → level → proficiency, which
scales the result score and confidence over time).

| skill | what it does | verification |
|-------|--------------|--------------|
| `code` | writes a Python program (fizzbuzz, prime sieve, fibonacci, factorial, gcd, palindrome, binary search, insertion sort, matrix multiply, word count, temperature, hello) to `code/<name>.py` and runs it | program asserts its own results; python/python3 exit code 0 |
| `science` | projectile motion, nonlinear pendulum, Ohm's law, radioactive/carbon decay, ideal gas, logistic growth, free fall, Snell refraction; writes `science/<topic>.md` | analytic vs numeric residual (Euler/RK integration, energy or consistency checks) below 0.02; cites a curated feed article only when its title/topic actually matches, otherwise states no directly matching source |
| `web` | responsive site for the requested theme: `index.html`, `styles.css` (design tokens, grid, `@media`), `preview.ppm` (480×320 render), `README.md` | theme colours generated in HSL, text/button/muted contrast adjusted to WCAG AA (≥ 4.5), tag balance, viewport meta, tokens and media query present |
| `design` | brand design system: palette, contrast table, modular type scale, component notes, geometric `logo.svg` | ink/paper and light-on-primary contrast ≥ 4.5, SVG structure |
| `data` | mean, median, sample std, quartiles, linear trend over the `data:` values (or feed word counts) | sum/mean residual recomputed |
| `writing` | grounded summary/draft from the curated feed with inline citations | ≥ 1 real citation; brainrot requests refused |
| `qa` | grounded answer with citation, abstains when retrieval is weak | TF-IDF retrieval score, refusal/abstention paths |

Brainrot / short-form requests are refused before routing (`Feed::is_brainrot`).

CLI:

```
./build_cpu/biobrain --skill "write python code for primes below 200" --pc skills_out --feed data/feed
./build_cpu/biobrain --skill "design a responsive website for mountain coffee roasters" --pc skills_out --feed data/feed
./build_cpu/biobrain --skill "simulate projectile motion v0=25 angle 40" --pc skills_out --feed data/feed
./build_cpu/biobrain --skill "Whatever" --skill-kind design --pc skills_out --feed data/feed
```
The sandbox root defaults to `skill_workspace` when `--pc` is omitted.
Exit code 0 = verified ok, 2 = verification failed or refused.

## Virtual desktop and the humanlike loop

`VirtualDesktop`: windows (kind, title, x/y/w/h, line buffer, focus),
cursor, clipboard, actions counter; `render(w,h)` draws background, taskbar,
each window (title bar, focus highlight, text lines rendered as glyph-like
density from hashed characters), and a white cursor crosshair.

`ComputerAgent`:
- `look()`: renders the desktop at 64×64, runs `VisualSystem::see`, counts
  frames/saccades and detects screen changes by 8×8 luminance signature.
- `open_app(kind, title)`: opens editor/terminal/canvas/browser, looks.
- `write_in_app(win, text, save_rel, pc)`: focuses the window, types the text
  line by line (`type_text` + Enter) through the virtual keyboard, looks
  after each line, presses Ctrl+S, saves the same content through the PC
  sandbox.
- `run_in_terminal(term, cmd, pc)`: focuses terminal, types the command,
  Enter, runs it through the sandboxed shell (code tasks really execute
  `python <file>`), echoes output lines into the terminal window, looks.
- `run_task(kind, request, skills, pc, res)`: `do_task` → open editor →
  type artifact → save → (web: second editor for CSS + canvas preview;
  code: terminal run; design: canvas for the SVG; others: terminal) → look.
- `log_json()`: frames, visual_changes, saccades, windows_open, actions, and
  the step log `{percept, action, result, salience, changed}`.

## Real desktop (`--computer-use`)

```
./build_cpu/biobrain --computer-use --pc cu_out --pc-desktop
./build_cpu/biobrain --computer-use --pc cu_out --pc-desktop \
    --computer-actions "capture;move:960,540;wait:200;scroll:-2;key:ctrl+l;type:hello;capture" \
    --report cu.json
```

Grammar (`;`-separated, default `capture`): `capture`, `move:X,Y`, `click`,
`rclick`, `dclick`, `scroll:N`, `key:COMBO` (ctrl/alt/shift/win + key or F1..F12,
enter, tab, esc, space, backspace, delete, arrows, home, end, pageup/pagedown,
printscreen), `type:TEXT`, `wait:MS`. After every action the screen is
captured, box-downscaled to 64×64 and passed through the eyes; the percept
(brightness, contrast, saturation, pupil, blink, ipRGC, LGN gate/spikes, V1
spikes, orientation energy/OSI/mean orientation, motion, ...) is logged next
to the action. `--quiet` prints only the JSON log; `--report FILE` writes it.

Safety: `--computer-use` requires both `--pc DIR` (workspace + audit log) and
`--pc-desktop`. Actions run exactly as typed in `--computer-actions` — no
autonomous clicking on the real machine; text typing only happens for an
explicit `type:` action. The sandbox shell keeps its forbidden-command
deny-list (shutdown/reboot/format/rm -rf/registry writes/etc.), which is a
policy filter, not an OS-level sandbox: run it under the account whose
permissions you are willing to grant.

## In the training world

- **Work v2**: `--business studio` ("Bright Pixel Studio", digital projects at
  140 EUR, 22 EUR unit cost, 35 EUR/day rent) makes every customer order a
  skill request routed across code/science/web/design/data/writing/qa.
  With `--work owner|employee` the studio runs through `ComputerAgent`
  (virtual desktop + eyes) and writes artifacts, answer sheets
  (`business/answers/<id>.md`), the studio brief (`business/studio.md`),
  ledger and notes into the PC sandbox. Any business also accepts tasks with
  `"kind":"code"|"science"|"web"|"design"|"data"|"writing"|"qa"` in
  `--tasks`, routed through the skill engine, and `--ask` uses the router.
  Reports add `skills`, `artifacts`, `agent`, and outputs add `skill`,
  `files`.
- **Life v1**: studying curated articles practices the related skill
  (`skill_for_topic`); from age 13, on a computer focus day every 40th focus
  day, `do_skill_task` performs one skill task (up to 40 across a lifetime)
  through the computer-use agent on the life PC sandbox. Reports add
  `skills`, `skill_tasks`, `artifacts`, `computer_agent`.

```
./scripts/run_studio_2026.sh 3 1 owner   # 3h shift, 1 day, owner
./scripts/run_studio_2026.sh 8 1 employee
```

## Honest limits

- The skill engine is a deterministic procedural producer (templates +
  numeric solvers + validators), not a general code/design intelligence: it
  handles the listed task families, and anything outside them falls back to
  grounded QA or abstains. It does not invent new algorithms, does not
  translate arbitrary prose into websites, and writes one-page sites rather
  than multi-page apps.
- Science reports are single-topic closed-form/numeric checks, not research.
- The virtual desktop is a simulated UI: there is no real window manager, OCR
  or DOM inside it; the eyes perceive the rendered desktop at 64×64 and the
  agent acts via the desktop API. On the real desktop the eyes perceive the
  screen (brightness, contrast, orientation, motion, saliency, pupil...) but
  there is no general OCR/screen-text understanding and no closed-loop
  planner: a human (or script) supplies the action sequence; "humanlike"
  here means the same percept → pointer/keyboard → confirm loop, not
  human-level judgment about what to click.
- The real-desktop capture was verified live on Windows 11 (3440×1440 frame
  perceived by the eyes); virtual key presses go through SendInput and are
  not auto-planned.
