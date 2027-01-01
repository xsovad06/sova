---
name: dashboard-design
description: SOVA dashboard UI design system and quality guardrails (Catppuccin Mocha dark theme, Tailwind CSS, Jinja2 templates, component macros). Anti-slop rules, visual hierarchy discipline, spacing/motion quality. Auto-activates when creating or modifying dashboard templates, CSS, or JavaScript.
allowed_tools: Read, Grep, Glob, Bash, Edit, Write
---

# SOVA Dashboard Design System + Quality Protocol

Read this skill BEFORE writing any template HTML, CSS, or frontend JavaScript under `sova/dashboard/`. It combines the design system reference with quality-of-execution rules that prevent generic AI output.

## 0. Reference Files

Before making changes, read these:

1. `sova/dashboard/static/style.css`: CSS variables (Catppuccin Mocha), component classes
2. `tailwind.config.js` (repo root): Tailwind config. Run `make css` after adding or removing a class: the page loads a prebuilt file
3. `sova/dashboard/templates/_icons.html`: SVG icon macro (Heroicons v2 outline)
4. `sova/dashboard/templates/_components.html`: Jinja2 component macros (stat_card, card_header)
5. `docs/design-system.md`: full design system reference

## 1. Design Dials

Three dials control output. SOVA defaults (do not change without explicit user instruction):

| Dial | Value | Effect |
|------|-------|--------|
| **DESIGN_VARIANCE** | 3 (Predictable) | Symmetrical grids, equal paddings. Developers need trust, not surprise. |
| **MOTION_INTENSITY** | 2 (Static) | CSS `:hover`/`:focus` only. No scroll-triggered reveals, no auto-animations. Agent status data should feel stable. |
| **VISUAL_DENSITY** | 6 (Dense App) | Tighter spacing (`p-4` to `p-8`). Dashboard is information-dense by nature. |

These dials mean: no masonry layouts, no parallax, no staggered scroll reveals, no ambient background motion.

## 2. Anti-Slop Rules (Banned Patterns)

If your generated code includes ANY of these, the output fails quality checks:

### Layout
- Generic 3-equal-column grids with identical cards (the "SaaS landing page" look)
- Cards with no visual hierarchy: all same padding, same font size, same weight
- Full-width sections with no constraint (content stays within the `ml-64 p-8` main area, or the 16 px gutters of the phone shell under 768 px)
- Centered text blocks wider than `max-w-2xl`

### Color
- Any color outside Catppuccin Mocha palette (no hardcoded hex, rgb, hsl)
- Gradient backgrounds or translucent, blurred surfaces on containers or sections (SOVA is flat, not glassmorphic). The one exception is the phone tab bar's translucent blur, approved with the phone mockups; nothing else gets `backdrop-filter`
- Random opacity values: use the established scale: `text-gray-500` for muted, `/30` for borders, `/20` for subtle fills, `/10` for faint backgrounds
- `rgba(0,0,0,...)` or similar generic shadows: use Catppuccin surface colors

### Typography
- More than the 6 established type roles (page heading, section heading, label, body, caption, data)
- Font sizes below 12px (`text-xs` is the minimum)
- `font-bold` on body text or captions (bold is for headings and data values only)
- ALL-CAPS text except for badge labels and `text-xs uppercase tracking-wider` eyebrow tags
- Mixing font weights within the same visual role

### Components
- Inventing new button variants beyond `.sova-btn-primary|success|danger|warning|purple|secondary|ghost` (sizes: `.sova-btn-xs|md|icon`)
- Using Tailwind shadow classes (`shadow-md`, `shadow-lg`): use border-based depth
- Inline SVGs for icons that exist in `_icons.html` (use `{{ icon("name", "w-5 h-5") }}`)
- Native browser elements without `.sova-input`, `.sova-table` classes
- ASCII characters as icons (arrows, dots, checks): use Heroicon SVGs

### Motion
- `transition: all` (always specify properties: `transition-colors`, `transition-opacity`)
- `linear` or `ease-in-out` on interactive elements (use `ease` or `transition-colors`)
- Scroll-triggered animations or `IntersectionObserver` reveals
- `animation` on content elements (only for loaders and `animate-pulse` status indicators)
- Transition durations longer than 300ms on interactive elements

### Content
- Placeholder text ("Lorem ipsum", "John Doe")
- AI copywriting cliches ("Seamless", "Elevate", "Unleash", "Next-Gen")
- Emojis anywhere in templates, code, or UI text

### Jinja2/JS
- `{{ variable }}` without `escapeHtml()` in JS string contexts
- Inline `<script>` without being in the page's main script block
- `innerHTML` with user-controlled data without escaping

## 3. Visual Hierarchy Rules

Every page element must have a clear place in the visual hierarchy.

### The 3-Level Rule

Every content section needs exactly 3 levels of visual weight:

1. **Primary**: the thing the user came to see (stat value, agent status, PR state). Largest, boldest, highest contrast.
2. **Secondary**: context and labels (stat titles, column headers, issue titles). Medium size, medium weight.
3. **Tertiary**: metadata and actions (timestamps, badges, action buttons). Smallest, lightest, most muted.

If everything is the same size and weight, nothing stands out. If there are more than 3 levels, the hierarchy is noisy.

### Applying to SOVA Components

| Component | Primary | Secondary | Tertiary |
|-----------|---------|-----------|----------|
| Stat card | `.sova-stat-value` (30px, bold; `-md` 24px, `-sm` 20px) | `.sova-stat-label` (text-xs, uppercase) | `.sova-stat-detail` (text-xs, text-gray-500) |
| Task row | Issue title (text-sm, text-white) | Issue number (text-xs, font-bold, text-accent) | Badges, timestamps (text-xs, muted) |
| Agent card | Role + issue (font-semibold) | Status + step (text-sm) | Cost, duration (text-xs, text-gray-500) |
| Table | Data cells (text-sm) | Column headers (text-xs, font-medium, uppercase) | Action icons (text-xs, muted) |

### Spacing Hierarchy

Spacing must follow a consistent scale:

| Context | Gap | Usage |
|---------|-----|-------|
| Between page sections | `mb-8` | Major sections on a page |
| Between cards | `gap-4` to `gap-6` | Card grids, stat rows |
| Inside cards | `p-4` to `p-6` | Card content padding |
| Between list items | `gap-2` to `gap-3` | Task rows, agent cards |
| Between related items | `gap-1` to `gap-2` | Badge groups, icon+text |

Never use arbitrary spacing values (`p-[13px]`, `gap-[7px]`). Round to the nearest standard value.

## 4. Interaction Quality

With MOTION_INTENSITY at 2 (Static), interactions should be:
- Hover: subtle background shift (`hover:bg-surface-hover`), `transition-colors` 150ms
- Active/pressed: slightly darker background
- Focus: accent ring for keyboard navigation
- Disabled: `opacity-50`, `cursor-not-allowed`, `pointer-events-none`

### Clickable Element Rules
- Every clickable element must have a visible hover state change
- `cursor-pointer` on all non-link clickable elements
- All nested interactive elements inside clickable containers must call `event.stopPropagation()`
- Links to external sites (GitHub) must use `target="_blank" rel="noopener"`
- Use `data-tooltip="text"` for hover context (not native `title`)

### Polling & Dynamic Content
- Polling `innerHTML` refresh kills open dropdowns: track interactive state flags, skip re-renders while menus are open
- Clear stale UI on negative polling path (state gone = clear innerHTML or add `hidden`)
- A redraw that replaces the focused control drops keyboard focus to the body: record its `data-action` and `data-args` first, then call `focus({ preventScroll: true })` on the match (`_focusedControl()` and `_restoreFocus()` in `pages/work/board.js`). A plain `focus()` scrolls the page back to the control on every background redraw. A control redrawn `disabled` takes no focus, so keep the record and restore the focus on the redraw that enables it again
- `parseFloat(value || 0).toFixed(N)` for all API cost fields (Decimal serializes as string)

## 5. Color System Quick Reference

### Catppuccin Mocha Palette

| Token | Usage |
|-------|-------|
| `bg-surface` / `--ctp-mantle` | Page background |
| `bg-surface-card` / `--ctp-base` | Card background |
| `bg-surface-hover` / `--ctp-surface0` | Hover states |
| `text-accent` / `--ctp-blue` | Links, primary actions |
| `text-accent-green` / `--ctp-green` | Success, done |
| `text-accent-red` / `--ctp-red` | Error, failed |
| `text-accent-yellow` / `--ctp-yellow` | Warning, running |
| `text-accent-purple` / `--ctp-mauve` | Metadata, researcher |
| `text-gray-500` / `--ctp-overlay1` | Muted text |

### Semantic Rules
- Blue = primary accent, links, developer role
- Green = success, done states, money
- Red = error, failed, danger actions
- Yellow/peach = warning, running, action needed
- Purple/mauve = metadata, researcher role
- Never use semantic colors on UI chrome (only on data indicators)

## 6. Component Quick Reference

### Buttons
`.sova-btn .sova-btn-primary|success|danger|warning|purple|secondary|ghost`, sized with `.sova-btn-xs|md|icon` (icon-only needs an `aria-label`): never invent variants. Build them with the `btn()` macro or `sovaBtn(label, opts)` in JS (an icon goes in `opts.iconHtml`, trusted markup, never a text glyph); both default to `type="button"`. Extra layout classes go in `cls="..."` (macro) or `opts.className` (JS), never in `attrs.class`, which is merged rather than emitted as a second `class=`

### Cards
`.sova-card` container, `.sova-card-header` or `card_header()` macro

### Stats
`stat_card(label, value_id, size="lg"|"md"|"sm", detail="fixed unit text")` macro, or `statCardHtml(label, valueId, {size, detail})` in JS (`detail_id`/`detailId` for a line a script fills); never hand-write the `.sova-stat` classes or `text-2xl font-bold`. Recolour a rendered stat value or badge with `setColorClasses(el, colorClasses)`, never a `className` write (it drops the size class)

### Capacity and quota meters
Use the fuel-gauge model: a full bar means all capacity is available, an empty bar means it is depleted. Compute the fill as `remaining / total * 100`, never `consumed / total * 100`, and label it "X of Y available" or "X remaining", not "X / Y consumed". A filling-up bar next to "0 / 4 reviews" reads as contradictory (a full green bar with nothing used). Applies to every remaining-capacity widget: CodeRabbit quota, CI budget, agent slots.

### Icons
`{{ icon("name", "w-5 h-5") }}`: never use ASCII characters for icons

### Badges
`rounded-full` for other read-only pills, `rounded` for clickable buttons. `.sova-badge` is the tag form for a state indicator (0.25rem radius, the same `text-xs px-2 py-0.5 rounded` shape `statusBadge()` renders, not a `rounded-full` pill) and its text is 12px; build it with the `badge(label, color)` macro or `badgeHtml(label, {color})` (both take `cls`/`className` for extra classes), where `color` is a state color token (`STATE_BADGE_CLASSES`)

### Empty states
`empty_state(title, hint)` macro or `emptyStateHtml(title, hint)` (`.sova-empty`), both plain text (a `{% set %}` block passes Markup as the hint); its page-level padding does not fit a compact table row or palette, which keep a one-line note

### Tooltips
`data-tooltip="text"` with optional `data-tooltip-pos="top|bottom|left|right"`; it shows on hover and on keyboard focus, never use a native `title=`

### Notifications
- Ephemeral: `showToast(message, type)` (types: info, warning, error, success)

### Dialogs
Never native `confirm()`/`alert()`/`prompt()`. `sovaConfirm(message, opts)` returns a Promise: `confirmClass: 'danger'` for destructive actions, `'warning'` for proceeding past a known problem, `details: [...]` lists items under the message. A page modal is template markup (`.sova-modal-backdrop` with `hidden`, `.sova-modal-dialog` and the `.sova-modal-header|body|footer` layout) opened and closed with `sovaModalOpen(backdrop, opts)` / `sovaModalClose(backdrop, reason)`, which own Escape, backdrop click, the Tab trap, focus return, ARIA and the fade; never a hand-written `fixed inset-0` overlay (docs/design-system.md, "Modal Dialogs").

### Owl avatar
Never clip the SOVA owl into a circle: the circle is a backdrop and the ears overflow it. Use `owl_avatar(size)` or `owlAvatarHtml(size)` (docs/design-system.md, "Owl Avatar").

### Clickable containers and removed pages
- Never nest `<a>` tags: a link inside a clickable container needs a non-anchor container.
- When removing a page, update its redirect, `NAV_PAGES`, in-page links, the page counts in the docs and both `visual-audit` skill copies, and delete helpers only that page called.

## 7. AI-Tell Detection

Common patterns that reveal AI-generated code:

| Tell | Fix |
|------|-----|
| Side-stripe `border-l-4 border-accent` on cards | Remove; use heading weight for hierarchy |
| Gradient text `bg-clip-text text-transparent` | Use solid `text-accent` |
| Ghost-card `border-dashed` as "add new" placeholder | Use a proper `.sova-btn` |
| Identical triplet cards in a row | Vary sizes, use stat cards, or merge into a list |
| Rainbow tags (4+ hues in one row) | Use Catppuccin semantic colors only |
| Over-rounded `rounded-3xl` on cards | `rounded-lg` is the SOVA standard (`.sova-card`) |
| Gratuitous `<hr>` dividers everywhere | Use spacing (margin/padding) for separation |
| Generic `transition: all` on everything | Specify: `transition-colors`, `transition-opacity` |

## 8. Phone Shell (under 768 px)

`base.html` swaps the sidebar for a top bar, a tab bar with the owl in its centre and a More sheet; side panels become full-screen sheets (docs/design-system.md, "Phone Shell").

- A new page goes in `NAV_PAGES` (`sova/dashboard/navigation.py`): the sidebar, the tab bar and the More sheet all render from it. Never hand-write a nav link in a template.
- Check every UI change at 375 px, 425 px and a desktop width, with long labels and a running card in the data. Nothing scrolls the page sideways: a wide table scrolls inside its own box (`max-md:overflow-x-auto` where the box is missing, so 768 px and wider keep their layout), and a header row that cannot fit wraps below 768 px only (`max-md:flex-wrap`), leaving the desktop layout as it was.
- Controls are at least 44 px tall and text fields use 16 px text under 768 px; the shared classes do this, so a page rule must not shrink them back.
- Height uses `dvh`, never `vh`, and anything fixed to an edge pads itself with `env(safe-area-inset-*)`.
- A tooltip is hover help only: on a touch screen it shows on keyboard focus, so never put information only in a tooltip.
- Reuse a page's modules at phone width rather than forking phone copies: Home runs the Work header and search with the same element ids, and the Work board shows one stage per screen through scroll snap on its own scroller. A drag needs a button that does the same, since a touch screen drags nothing.
- A page that needs its own phone layout reorders with CSS `order` in the phone block (Supervisor), opens a wide part as a sheet on the shared side panel that the page's own element moves into with `trackMove()`/`placeMoves()` (the Supervisor's graph), or shows one view at a time from a `data-view` attribute the phone block keys on and a wide screen ignores (Settings). Never hide a setting or a control on the phone: give it a place.

## 9. Overflow Rule

Never set `overflow: hidden|auto|scroll` on containers with absolutely-positioned children (tooltips, popovers, notification panel). CSS computes the other axis to `auto`, clipping popouts. Use `max-width` and opacity transitions on individual children instead.

## 10. Script Layout (static/js)

- `static/js/core/`: the shared classic scripts, loaded in the order `templates/_core_scripts.html` lists (`base.html`, `home.html` and `setup.html` include it before any page script). Their top-level names are globals that page modules call without importing: keep a name when moving it, and never declare it again elsewhere. A shared helper goes in the core file of its concern; a new core file goes in the load list below everything it uses and opens with an `Exports:` comment.
- `static/js/components/` (shared UI pieces), `static/js/feed/` (the feed panel) and `static/js/pages/<page>/` (one folder per page) hold ES modules, loaded with `import()`. The corner widgets and `components/reconnect-flow.js` are the only classic scripts outside `core/`.
- A page's template holds markup only, plus at most one `<script type="application/json" id="page-data">{{ {...}|tojson }}</script>` block for the server values its script needs (read with `readPageData()`; none when it needs none), and loads `pages/<page>/index.js` with one `<script type="module" src>`. `index.js` imports the page's modules and starts each `init()` through `initPageModules(page, [[name, init], ...])`, the shared dispatcher `components/actions.js` first. No Jinja inside JavaScript (only `base.html`'s `window.SOVA_*` globals), no inline `on*` handler: markup names a `data-action` (`btn(..., attrs={"data-action": "x"})`, `actionAttrs(name, args)` in JS) that a module registers with `registerActions()` under a name unique across pages. API paths use `apiUrl()`; build a page link with `pageUrl(path)` (`core/api.js`) and HTML-escape it for an `href`. Timers go through `visibilityAwarePoll()`. `tests/test_template_inline_script.py` enforces this for every template.
- No script sits at the top of `static/`. `make lint-js` checks what a template loads with a plain `<script src>` as a classic script and everything else as a module (docs/design-system.md, "Script Layout").

## 11. Pre-Flight Checklist

Before delivering UI work:

- [ ] All colors reference Catppuccin CSS variables (no hardcoded hex)
- [ ] Buttons use `.sova-btn-*` variants only
- [ ] Cards use `.sova-card` or equivalent
- [ ] Typography follows the 6-role scale
- [ ] Icons use the `_icons.html` macro
- [ ] No text smaller than `text-xs` (12px)
- [ ] Every content section has 3 levels of visual weight
- [ ] Spacing uses standard Tailwind increments
- [ ] Every clickable element has visible hover state
- [ ] Transitions specify properties (not `transition: all`)
- [ ] No scroll-triggered animations
- [ ] Tooltips use `data-tooltip`, not native `title`
- [ ] No AI-tell patterns (side-stripes, gradient text, identical triplets)
- [ ] At 375 and 425 px the page does not scroll sideways, no label leaves its card and controls are 44 px tall; at 768 px and wider it is unchanged
- [ ] No emojis, no placeholder text, no AI cliches
