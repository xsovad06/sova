/* Agent output: one renderer and one stream helper (#1052), shared by the Work page log viewer and the run page.
   sovaOutputRenderer() appends one row per line and sovaOutputStream() feeds it from the snapshot, the SSE stream
   and the polling fallback. Both are plain closures: each instance owns its own state, and stop() releases its
   EventSource, timers and listener.

   Exports: sovaOutputRenderer, sovaOutputStream */

var _OUTPUT_POLL_BASE_MS = 1000;
var _OUTPUT_POLL_MAX_MS = 5000;
// A backfill still unanswered after this long is aborted: its rejection falls back to polling instead of holding the
// live lines back for as long as the request hangs.
var _OUTPUT_BACKFILL_TIMEOUT_MS = 15000;
// How long a backfilled stream waits for its "connected" event before giving up on SSE for polling.
var _OUTPUT_CONNECT_WAIT_MS = 3000;
// A pane within this many pixels of its bottom counts as following the tail.
var _OUTPUT_TAIL_SLACK_PX = 24;
// A block of same-kind lines longer than this collapses into a summary (see sovaOutputRenderer()).
var _OUTPUT_FOLD_OVER = 20;
// The renderer holds at most this many lines (the server keeps 5000 per run too); it trims in steps of the slack so
// a long run does not redraw the pane on every line.
var _OUTPUT_MAX_ENTRIES = 5000;
var _OUTPUT_TRIM_SLACK = 500;
// A tool call is "[Name] argument" and an errored tool result "[tool error] detail" (sova/ipc/claude_stream.py).
// The line carries no type, so only a known Claude Code tool name, an MCP tool (mcp__server__tool) or the producer's
// "[tool]" fallback counts as a call: agent prose such as "[Note] check the migration" stays visible text.
var _OUTPUT_TOOL_NAMES = [
  'Agent', 'Task', 'Bash', 'BashOutput', 'KillShell', 'Read', 'Write', 'Edit', 'MultiEdit', 'Glob', 'Grep', 'LS',
  'NotebookEdit', 'NotebookRead', 'WebFetch', 'WebSearch', 'TodoWrite', 'TodoRead', 'Skill', 'SlashCommand',
  'ToolSearch', 'ExitPlanMode', 'EnterPlanMode', 'AskUserQuestion', 'Monitor', 'TaskOutput', 'TaskStop',
  'ListMcpResourcesTool', 'ReadMcpResourceTool', 'tool'
];
var _OUTPUT_TOOL_RE = new RegExp('^\\[(?:' + _OUTPUT_TOOL_NAMES.join('|') + '|mcp__[\\w-]+)\\](?: |$)');
var _OUTPUT_ERROR_RE = /^(?:\[tool error\]|\[ERROR\]|ERROR:)/;
var _OUTPUT_RESULT_RE = /^\s*--- Result/;
var _OUTPUT_PREFIX_RE = /^\[(stderr|stdout)\]\s?(.*)$/;
var _OUTPUT_STRUCT_RE = /^(\d{4}-\d{2}-\d{2}T[\d:.]+Z?)\s+\[\s*(\w+)\s*\]\s*(.*)$/;
var _OUTPUT_CTX_RE = /\s([A-Za-z_][\w.]*)=/;
// "[Name] argument": the tool name and what the call is about (_OUTPUT_TOOL_RE has already vouched for the name).
var _OUTPUT_TOOL_PARSE_RE = /^\[([^\]]+)\](?: ([\s\S]*))?$/;
// One key=value pair of structlog's context: a bare word, a quoted string or a bracketed list or dict.
var _OUTPUT_KV_RE = /([A-Za-z_][\w.]*)=("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\[[^\]]*\]|\{[^}]*\}|\S+)/g;
// A pause between two rows of more than this is drawn as a "quiet for" divider.
var _OUTPUT_GAP_MS = 60000;
// A log line written more than this after the time it carries was held back by its process (an inner run's stderr
// dumped at the end), and one carrying a time more than this ahead of its write time came from a skewed clock: either
// way its own time and its write time describe different moments, so the group is labelled.
var _OUTPUT_REPLAY_MS = 60000;
// A Python traceback's opening line, after the stream prefix is stripped: plain, or an exception group's
// ("  + Exception Group Traceback ..."), and a sub-exception's inside one ("    | Traceback ...").
// The exception line that ends it is found by position, not by name: the first line after the header that, once an
// exception group's "  | " margin is stripped, starts at column 0 with a dotted name followed by a colon or nothing
// ("Exception: boom", "httpx.ReadTimeout: timed out", "StopIteration", "KeyboardInterrupt"). Frame and source lines
// are indented, and a chaining sentence ("During handling of the above exception, ...") has a space after its first
// word, so neither matches. A folded block that holds a traceback summarises with its exception line rather than
// whatever stderr printed after it.
var _OUTPUT_TRACEBACK_RE = /^[\s|+]*(?:Exception Group )?Traceback \(most recent call last\):/;
var _OUTPUT_GROUP_MARGIN_RE = /^\s*[|+] ?/;
var _OUTPUT_EXCEPTION_RE = /^[A-Za-z_][\w.]*(?::|$)/;
// Agent prose is rendered as markdown only when it shows a markdown signal: an inline code span, bold, a list item,
// a heading, a quote or a link target ("]("). Plain text, padded columns and pasted command output stay as written.
var _OUTPUT_MD_RE = /`|\*\*|^\s{0,3}(?:[-*+]|\d+\.)\s+\S|^\s{0,3}#{1,6}\s+\S|^\s{0,3}>\s|\]\(\S/m;

var _OUTPUT_ERROR_LEVELS = ['error', 'critical', 'exception'];

// A SOVA log line is classified after its [stderr]/[stdout] prefix is stripped: structlog writes to stderr, so
// nearly every one carries the prefix. An error-level one is an error row (it stays visible outside any fold);
// only unstructured stderr text, such as a traceback, is a stderr line.
function _outputKind(text) {
  var prefixed = _OUTPUT_PREFIX_RE.exec(text);
  // An error line stays an error row (outside any fold) whether or not the process stream tagged it first.
  if (_OUTPUT_ERROR_RE.test(text) || (prefixed && _OUTPUT_ERROR_RE.test(prefixed[2]))) return 'error';
  if (_OUTPUT_TOOL_RE.test(text)) return 'tool';
  if (_OUTPUT_RESULT_RE.test(text)) return 'result';
  var sm = _OUTPUT_STRUCT_RE.exec(prefixed ? prefixed[2] : text);
  if (sm) return _OUTPUT_ERROR_LEVELS.indexOf(sm[2].toLowerCase()) >= 0 ? 'error' : 'log';
  if (prefixed && prefixed[1] === 'stderr') return 'stderr';
  return 'text';
}

// Whether a line is agent prose to render as markdown: a plain text row (no stream prefix, so not a SOVA log line or
// stderr) that shows a markdown signal. A tool call, result, error or log row never is.
function _outputIsProse(kind, raw) {
  return kind === 'text' && !_OUTPUT_PREFIX_RE.test(raw) && _OUTPUT_MD_RE.test(raw);
}

// The structlog match of a line (timestamp, level, body) after its [stderr]/[stdout] prefix, or null for any other line.
function _outputStruct(text) {
  var pm = _OUTPUT_PREFIX_RE.exec(text);
  return _OUTPUT_STRUCT_RE.exec(pm ? pm[2] : text);
}

// The lowercase level of a structlog line ('' for any other line).
function _outputLevel(text) {
  var sm = _outputStruct(text);
  return sm ? sm[2].toLowerCase() : '';
}

// When a structlog line says it was logged, as epoch milliseconds; null for a line without a time that names its zone
// (the UTC `...Z` form SOVA logs), which cannot be compared with a write time.
function _outputLoggedMs(text) {
  var sm = _outputStruct(text);
  return sm && /[zZ]$/.test(sm[1]) ? _outputTimeMs(sm[1]) : null;
}

// The clock a structlog line says it was logged at, for a row with no write time (a legacy row): a zoned time in the
// viewer's zone, a time with no zone as written. '' for any other line.
function _outputLoggedClock(text) {
  var sm = _outputStruct(text);
  if (!sm) return '';
  var ms = _outputLoggedMs(text);
  if (ms !== null) return _outputClock(ms);
  var hm = /T(\d{2}:\d{2}:\d{2})/.exec(sm[1]);
  return hm ? hm[1] : '';
}

// "45s", "4m 34s", "2h 5m".
function _outputDuration(ms) {
  var secs = Math.round(ms / 1000);
  if (secs < 60) return secs + 's';
  var mins = Math.floor(secs / 60);
  if (mins < 60) return mins + 'm ' + (secs % 60) + 's';
  return Math.floor(mins / 60) + 'h ' + (mins % 60) + 'm';
}

// The one-line form of a row for a fold summary: no stream prefix, and a SOVA log line as "LEVEL event" without its time.
function _outputSummaryText(text) {
  var sm = _outputStruct(text);
  if (sm) return sm[2].toUpperCase() + ' ' + sm[3];
  var pm = _OUTPUT_PREFIX_RE.exec(text);
  return pm ? pm[2] : text;
}

// A tool name's chip colour group.
function _outputToolClass(name) {
  var n = name.toLowerCase();
  if (n === 'bash' || n === 'bashoutput' || n === 'killshell') return 'out-tool-exec';
  if (/^(?:edit|multiedit|write|notebookedit)$/.test(n)) return 'out-tool-write';
  if (/^(?:agent|task|skill|slashcommand|taskoutput|taskstop)$/.test(n)) return 'out-tool-agent';
  if (n.indexOf('mcp__') === 0) return 'out-tool-mcp';
  return 'out-tool-read';
}

// structlog's key=value context as one chip per pair. A context that is not only pairs stays one muted string, so no
// text is lost.
function _outputContextHtml(context) {
  var chips = [];
  var left = context.replace(_OUTPUT_KV_RE, function(m, key, value) {
    chips.push('<span class="out-kv"><span class="out-k">' + escapeHtml(key) + '</span>' + escapeHtml(value) + '</span>');
    return '';
  });
  if (chips.length === 0 || left.trim() !== '') return '<span class="out-ctx">' + escapeHtml(context) + '</span>';
  return chips.join('');
}

// The inner HTML of one line's text. kind is the row's kind, or 'prose' for agent prose (_outputIsProse()), which goes
// through renderMarkdown() as untrusted text (sanitized, with no image or other load on render and links opening a
// new tab; escaped when the helper is missing); a tool call
// is a coloured name chip and its argument; a line that follows structlog's ConsoleRenderer layout (timestamp, level,
// event, then key=value context, prefixed [stderr]/[stdout] by agent_output.py) is a level badge, the event and
// context chips, its own time always dropped from the text: the time column shows when it was written (or, for a row
// with no write time, the logged clock itself), and the badge's tooltip keeps the logged time, a zoned one as a
// clock in the viewer's zone and one that names no zone (which cannot be compared with a write time) as written.
// Every other line is escaped plain text, so a traceback or an agent's padded columns survive untouched.
function _outputTextHtml(raw, kind) {
  if (kind === 'prose' && typeof renderMarkdown === 'function') {
    return '<div class="out-md">' + renderMarkdown(raw, { untrusted: true }) + '</div>';
  }
  var tm = kind === 'tool' ? _OUTPUT_TOOL_PARSE_RE.exec(raw) : null;
  if (tm) {
    return '<span class="out-chip ' + _outputToolClass(tm[1]) + '">' + escapeHtml(tm[1]) + '</span>' +
      (tm[2] ? ' <span class="out-arg">' + escapeHtml(tm[2]) + '</span>' : '');
  }
  var stream = '';
  var rest = raw;
  var pm = _OUTPUT_PREFIX_RE.exec(raw);
  if (pm) { stream = pm[1]; rest = pm[2]; }
  var sm = _OUTPUT_STRUCT_RE.exec(rest);
  if (!sm) return (stream ? '<span class="out-stream">' + stream + '</span> ' : '') + escapeHtml(rest);
  var ts = sm[1], level = sm[2].toLowerCase(), body = sm[3];
  var badge = level === 'warning' ? 'warn' : (level === 'critical' ? 'crit' : level);
  var ctxMatch = _OUTPUT_CTX_RE.exec(body);
  var event = ctxMatch ? body.slice(0, ctxMatch.index).trim() : body.trim();
  var context = ctxMatch ? body.slice(ctxMatch.index).trim() : '';
  var loggedMs = _outputLoggedMs(rest);
  var logged = loggedMs !== null ? _outputClock(loggedMs) : (/[zZ]$/.test(ts) ? '' : ts + ' (no zone)');
  var title = logged ? ' data-tooltip="logged ' + escapeHtml(logged) + '"' : '';
  return '<span class="out-lvl out-lvl-' + escapeHtml(level) + '"' + title + '>' + escapeHtml(badge.toUpperCase()) +
    '</span> ' +
    '<span class="out-event">' + escapeHtml(event) + '</span>' +
    (context ? ' ' + _outputContextHtml(context) : '');
}

// Epoch milliseconds of an ISO time, or null for a missing or unparseable one (a legacy row has no time).
function _outputTimeMs(iso) {
  if (iso === null || iso === undefined) return null;
  var ms = Date.parse(iso);
  return isNaN(ms) ? null : ms;
}

function _outputClock(ms) {
  var d = new Date(ms);
  return [d.getHours(), d.getMinutes(), d.getSeconds()].map(function(n) { return String(n).padStart(2, '0'); }).join(':');
}

// Appends agent output to a pane, one row per line, never rebuilding what is already there:
//  - a row carries its write time only when the second changed since the previous visible row, and the pane shows
//    the time column only once its times show more than one whole second (rows stored before write times were
//    recorded all share the flush time, and a legacy file has none, so such a run shows no column);
//  - a block of consecutive same-kind lines (agent text, tool calls, results, stderr, SOVA log lines) is drawn
//    open; once it passes _OUTPUT_FOLD_OVER lines it collapses once into a summary (count and last line, both
//    updated in place as it grows), and the reader's own toggle is kept after that. An error row ends the block and
//    stays visible outside it;
//  - the pane follows the tail only while the reader is at the bottom, on a redraw too;
//  - a pause of more than _OUTPUT_GAP_MS between rows is drawn as a "quiet for" divider outside any block (a pause
//    inside a same-kind run ends that block and opens a new one, so a folded block never hides a divider). A chain of
//    slow calls a minute or more apart therefore never folds: each call keeps its own row and the divider after it
//    says how long it ran. That is deliberate, as the dividers are the information there, and a chain that slow adds
//    at most two lines a minute, so it cannot flood the pane the way a burst does. A log
//    line whose own time is far from its write time starts a labelled group, so a row's time column is always the
//    write time (a legacy row with none shows the time its log line carries, marked as such);
//  - at most _OUTPUT_MAX_ENTRIES lines are held: older ones are dropped and a marker says how many.
// The renderer keeps the lines it was given, so setTarget() can draw them into a rebuilt pane.
function sovaOutputRenderer() {
  var pane = null;
  var entries = [];
  // Lines dropped off the front of entries (over the cap): the run's line number of entries[0].
  var dropped = 0;
  // A read has landed since the last clear(), even an empty one, so a rebuilt pane is redrawn (its placeholder goes).
  var filled = false;
  var view = freshView();

  function freshView() {
    // lastMs: the write time of the previous row of any kind (a quiet gap is measured from it); replayAt: the write
    // time of the last row of an open replayed-log group, or null; replayEarly: whether that group's lines carry a
    // time ahead of their write time (a skewed clock) rather than behind it.
    return { prevSec: null, minMs: null, maxMs: null, block: null, lastMs: null, replayAt: null, replayEarly: false };
  }

  function atTail() {
    var gap = pane.scrollHeight - pane.scrollTop - pane.clientHeight;
    return !(gap > _OUTPUT_TAIL_SLACK_PX);
  }

  // scope is the block the row joins, or the view itself for a row outside any block. A row inside a folded block
  // is not visible, so it must neither take the clock label for its second nor use up the label of the row after
  // the block: it tracks its own previous second.
  function rowHtml(entry, kind, scope) {
    var sec = entry.ms === null ? null : Math.floor(entry.ms / 1000);
    var label = '';
    var timeAttr = '';
    if (sec !== null) {
      var prev = scope.folded ? scope.prevSec : view.prevSec;
      if (sec !== prev) label = _outputClock(entry.ms);
      scope.prevSec = sec;
      if (!scope.folded) view.prevSec = sec;
    } else {
      // A row with no write time (stored before they were recorded) keeps the time its log line carries, so an old
      // run's SOVA log lines are not left with no clock at all. The column is shown for it, marked as a logged time.
      label = _outputLoggedClock(entry.text);
      if (label) {
        timeAttr = ' data-tooltip="logged time (no write time recorded)"';
        pane.classList.add('out-has-times');
      }
    }
    var prose = _outputIsProse(kind, entry.text);
    var extra = '';
    if (prose) extra = ' out-prose';
    else if (kind === 'log' && _outputLevel(entry.text).indexOf('warn') === 0) extra = ' out-warn';
    return '<div class="out-row out-' + kind + extra + '"><span class="out-time"' + timeAttr + '>' + label + '</span>' +
      '<span class="out-text">' + _outputTextHtml(entry.text, prose ? 'prose' : kind) + '</span></div>';
  }

  // The divider before a row that follows a pause, and the bookkeeping for the next one. It names the length and
  // nothing more: a long build can print nothing for minutes, so the reader judges whether that is a problem. The
  // baseline only moves forward, so a row stamped earlier than the one before it cannot fake a pause after it.
  function gapHtml(entry) {
    if (entry.ms === null) return '';
    var html = '';
    if (view.lastMs !== null && entry.ms - view.lastMs > _OUTPUT_GAP_MS) {
      html = '<div class="out-gap"><span>quiet for ' + _outputDuration(entry.ms - view.lastMs) + '</span></div>';
    }
    view.lastMs = view.lastMs === null ? entry.ms : Math.max(view.lastMs, entry.ms);
    return html;
  }

  // The label that opens a group of log lines whose own time is more than _OUTPUT_REPLAY_MS from their write time:
  // replayed lines logged earlier, or lines from a clock running ahead. The group stays open for the unstructured
  // lines between its log lines (a traceback has no time) and ends at a log line written on time, one off the other
  // way, or one written more than a minute after the last of the group.
  function replayHtml(entry) {
    var logged = _outputLoggedMs(entry.text);
    if (logged === null) return '';
    var off = entry.ms === null ? 0 : entry.ms - logged;
    if (Math.abs(off) <= _OUTPUT_REPLAY_MS) {
      view.replayAt = null;
      return '';
    }
    var early = off < 0;
    var open = view.replayAt !== null && view.replayEarly === early && entry.ms - view.replayAt <= _OUTPUT_REPLAY_MS;
    view.replayAt = entry.ms;
    view.replayEarly = early;
    if (open) return '';
    var times = 'logged ' + _outputClock(logged) + ', written ' + _outputClock(entry.ms) + ' (' +
      _outputDuration(Math.abs(off)) + (early ? ' early)' : ' late)');
    return '<div class="out-cluster">' + (early ? 'Log clock ahead: ' : 'Replayed log: ') + times + '</div>';
  }

  function noteTime(ms) {
    if (ms === null) return;
    view.minMs = view.minMs === null ? ms : Math.min(view.minMs, ms);
    view.maxMs = view.maxMs === null ? ms : Math.max(view.maxMs, ms);
    // Whole seconds, as rowHtml() labels them: 12:00:00.900 and 12:00:01.100 show two different clocks.
    if (Math.floor(view.maxMs / 1000) !== Math.floor(view.minMs / 1000)) pane.classList.add('out-has-times');
  }

  function openBlock(kind) {
    pane.insertAdjacentHTML('beforeend',
      '<details class="out-fold out-fold-' + kind + '" open><summary class="out-fold-summary">' +
      '<span class="out-fold-count"></span><span class="out-fold-last"></span></summary>' +
      '<div class="out-fold-body"></div></details>');
    var el = pane.lastElementChild;
    view.block = {
      kind: kind,
      el: el,
      body: el.querySelector('.out-fold-body'),
      count: el.querySelector('.out-fold-count'),
      last: el.querySelector('.out-fold-last'),
      n: 0,
      folded: false,
      prevSec: null,
      // inTrace: a traceback has opened and its exception line is not seen yet; exception: the latest such line.
      inTrace: false,
      exception: null
    };
    return view.block;
  }

  // Remembers the exception line of the latest traceback in a block, so its summary names the failure even when
  // stderr goes on printing after it (a make error, a cleanup message).
  function noteTraceback(block, line) {
    if (_OUTPUT_TRACEBACK_RE.test(line)) {
      block.inTrace = true;
      return;
    }
    if (!block.inTrace) return;
    var bare = line.replace(_OUTPUT_GROUP_MARGIN_RE, '');
    if (_OUTPUT_EXCEPTION_RE.test(bare)) {
      block.exception = bare;
      block.inTrace = false;
    }
  }

  function summarize(block, line) {
    var noun = block.kind === 'tool' ? (block.n === 1 ? ' tool call' : ' tool calls') : ' lines';
    block.count.textContent = block.n + noun;
    block.last.textContent = ' ' + (block.exception !== null ? block.exception : line);
  }

  function draw(entry) {
    var kind = _outputKind(entry.text);
    noteTime(entry.ms);
    var gap = gapHtml(entry);
    var label = replayHtml(entry);
    if (kind === 'error') {
      view.block = null;
      pane.insertAdjacentHTML('beforeend', gap + label + rowHtml(entry, kind, view));
      return;
    }
    var block = view.block;
    if (block === null || block.kind !== kind || gap + label !== '') {
      // A new block, or a quiet divider or replayed-group label, which ends the open one: they sit outside any block,
      // so a block that folds never hides one.
      if (gap + label !== '') pane.insertAdjacentHTML('beforeend', gap + label);
      block = openBlock(kind);
    }
    block.body.insertAdjacentHTML('beforeend', rowHtml(entry, kind, block));
    block.n += 1;
    var line = _outputSummaryText(entry.text);
    noteTraceback(block, line);
    if (!block.folded && block.n > _OUTPUT_FOLD_OVER) {
      // Collapse once. The row after the block is labelled whatever its second, as the block hides its own rows.
      block.folded = true;
      block.el.open = false;
      block.el.classList.add('out-folded');
      view.prevSec = null;
    }
    if (block.folded) summarize(block, line);
  }

  function drawAll() {
    var follow = atTail();
    var top = pane.scrollTop;
    view = freshView();
    pane.textContent = '';
    pane.classList.remove('out-has-times');
    if (dropped > 0) {
      pane.insertAdjacentHTML('beforeend', '<div class="out-trimmed">' + dropped + ' earlier lines not shown</div>');
    }
    entries.forEach(draw);
    pane.scrollTop = follow ? pane.scrollHeight : top;
  }

  function toEntry(text, time) {
    return { text: text, ms: _outputTimeMs(time) };
  }

  // Replaces everything with a full read of the run; times is parallel to lines and may be missing. A read that
  // only extends what is held draws just the new lines, so a tab return leaves the open folds and the scroll alone.
  function replace(lines, times) {
    var next = lines.map(function(text, i) { return toEntry(text, Array.isArray(times) ? times[i] : null); });
    var cut = Math.max(0, next.length - _OUTPUT_MAX_ENTRIES);
    if (cut > 0) next = next.slice(cut);
    var extend = pane !== null && filled && entries.length > 0 && cut === dropped && next.length >= entries.length &&
      entries.every(function(e, i) { return e.text === next[i].text; });
    var added = extend ? next.slice(entries.length) : null;
    entries = next;
    dropped = cut;
    filled = true;
    if (pane === null) return;
    if (!extend) { drawAll(); return; }
    var follow = atTail();
    added.forEach(draw);
    if (follow) pane.scrollTop = pane.scrollHeight;
  }

  return {
    // Draws the held lines into a pane (null detaches). The lines survive a rebuilt pane, so a page that
    // re-renders its DOM keeps the output of the run it is streaming.
    setTarget: function(el) {
      // The pane it already draws into keeps its rows, open folds and scroll position.
      if (el && el === pane) return;
      pane = el || null;
      if (pane !== null && filled) drawAll();
    },
    append: function(text, time) {
      var entry = toEntry(text, time);
      entries.push(entry);
      filled = true;
      if (entries.length > _OUTPUT_MAX_ENTRIES + _OUTPUT_TRIM_SLACK) {
        var over = entries.length - _OUTPUT_MAX_ENTRIES;
        entries.splice(0, over);
        dropped += over;
        if (pane !== null) drawAll();
        return;
      }
      if (pane === null) return;
      var follow = atTail();
      draw(entry);
      if (follow) pane.scrollTop = pane.scrollHeight;
    },
    replace: replace,
    clear: function() { dropped = 0; replace([], null); filled = false; },
    // Lines held, and lines the run has produced as far as this renderer was told (held plus trimmed).
    count: function() { return entries.length; },
    total: function() { return dropped + entries.length; }
  };
}

// How many leading held lines the backfill already contains: the lines written after the subscription but
// before the snapshot was read. The stream sent every line from connectedSeq on and the snapshot holds every
// line before snapshotSeq, so when both are known the answer is exact, repeated lines included, as long as the
// stream dropped nothing: the server reports a dropped line as a "gap" event, which abandons the stream for a
// full re-read before this arithmetic is trusted. Without them (an agent no longer in memory, or a server that
// sends no seq) it falls back to matching text, which cannot tell an identical line the agent wrote again from
// one it has already seen, so it may drop genuinely new repeated lines. held entries are {text, time}.
function _outputOverlap(snapshot, held, connectedSeq, snapshotSeq) {
  if (connectedSeq !== null && snapshotSeq !== null) {
    return Math.max(0, Math.min(snapshotSeq - connectedSeq, held.length));
  }
  for (var m = Math.min(snapshot.length, held.length); m > 0; m--) {
    var tail = snapshot.length - m;
    var same = true;
    for (var i = 0; i < m && same; i++) same = held[i].text === snapshot[tail + i];
    if (same) return m;
  }
  return 0;
}

// The line count a "connected" event or an output response carries, or null when it carries none
// (a server that predates it, or an agent that is no longer in memory).
function _outputParseSeq(raw) {
  try {
    var seq = JSON.parse(raw).seq;
    return Number.isInteger(seq) ? seq : null;
  } catch (e) {
    return null;
  }
}

// An "output" event is {time, text}; a server that predates the JSON payload sent the text alone.
function _outputParseEvent(raw) {
  try {
    var data = JSON.parse(raw);
    if (data !== null && typeof data === 'object' && typeof data.text === 'string') {
      return { text: data.text, time: data.time === undefined ? null : data.time };
    }
  } catch (e) { /* not JSON: the text itself */ }
  return { text: raw, time: null };
}

// Streams one run's output into a renderer: sovaOutputStream(renderer) -> { start, ensure, stop, runId }.
//  - start(runId, status): a finished run is read once by polling; any other run (paused and awaiting_approval
//    included, they can still write) opens the SSE stream first and backfills from a full read, holding the
//    lines pushed meanwhile, then drops the lines the snapshot already has (_outputOverlap).
//  - ensure(runId, status): start() unless this run is already streaming (or polling after the server ended its
//    stream), or finished and fully read, so a page that rebuilds its DOM re-attaches without reopening the stream. A polling fallback for a run that has since
//    finished ends after its next read instead of polling a run that writes nothing more.
//  - stop(): closes the EventSource, cancels the poll chain and removes the visibility listener.
// A failed stream, a "gap" event, a failed backfill or a late "connected" falls back to polling from line 0, so the
// pane never keeps a log with a silent hole. The stream closes while the tab is hidden and reconciles on return.
// The one self-rescheduling setTimeout chain is poll(): it backs off (1s up to 5s) while a run is quiet, which
// visibilityAwarePoll() (fixed interval) cannot do, so it checks document.hidden itself.
function sovaOutputStream(renderer) {
  var runId = null;
  var transport = null;   // 'sse' or 'poll' while streaming, null otherwise: the tab resumes with the same one
  var source = null;
  var cursor = 0;
  var pollTimer = null;
  var pollGen = 0;
  var backoffMs = _OUTPUT_POLL_BASE_MS;
  var readOnce = false;   // a finished run's poll ends after one successful read
  var loaded = false;     // a full read of this run has been drawn since start()
  var pageStatus = null;  // the status the page last reported for this run (start() or ensure())
  var listening = false;
  var untilGone = false;  // polling on after the server ended the stream: ends once the agent has left memory
  var lastInMemory = null; // whether the previous read of this poll chain found the agent in memory (null: none yet)
  var idleAt = null;      // the status the page reported when the untilGone chain ended: ensure() restarts on a change

  function cancelPolling() {
    pollGen++;
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
  }

  function closeSource() {
    if (source) { source.close(); source = null; }
  }

  async function poll() {
    if (runId === null) return;
    // The stream may switch runs, or the chain may be cancelled or restarted, while this fetch is in flight;
    // whichever poll owns the stream now started its own chain, so a stale response neither draws nor reschedules.
    var id = runId;
    var gen = pollGen;
    var isCurrent = function() { return id === runId && gen === pollGen && !document.hidden; };
    // Only a read that started once the run was known to be finished is the last one: a read already in flight
    // when ensure() learns the run ended may have sampled the output before its final lines were written, so it
    // keeps its cursor and the chain schedules one more read from there (retried until it succeeds).
    var finalRead = readOnce;
    var finishedRead = false;
    try {
      var data = await fetchAPI(apiUrl('/agents/' + id + '/output?since=' + cursor));
      if (!isCurrent()) return;
      var inMemory = Number.isInteger(data.seq);
      var left = false;
      if (cursor > 0 && lastInMemory !== null && inMemory !== lastInMemory) {
        // The agent left memory (or came back into it) since the last read, so `since` now names a different
        // numbering: a stored line number is not an index into the in-memory buffer, and an engine-persisted run
        // stores a different set of lines than it streamed. This answer is no continuation of what is drawn, so
        // read the whole run again; replace() then draws only what is new, or redraws.
        left = true;
        cursor = 0;
        data = await fetchAPI(apiUrl('/agents/' + id + '/output?since=0'));
        if (!isCurrent()) return;
        inMemory = Number.isInteger(data.seq);
      }
      lastInMemory = inMemory;
      var lines = data.lines || [];
      var times = Array.isArray(data.times) ? data.times : null;
      // A full read goes through replace(), which caps the lines and draws once; appending a long run line by
      // line would lay the pane out again for every line.
      if (cursor === 0) renderer.replace(lines, times);
      else lines.forEach(function(text, i) { renderer.append(text, times ? times[i] : null); });
      if (lines.length > 0 || left) {
        // In memory the cursor is the run's lifetime line count (seq): the server counts `since` the same way, so it
        // stays valid after the buffer evicts. A count of the lines drawn is not (the buffer holds only the tail).
        // Out of memory it is the stored line count the read returned.
        cursor = inMemory ? data.seq : data.total;
        backoffMs = _OUTPUT_POLL_BASE_MS;
      } else {
        backoffMs = Math.min(backoffMs * 1.5, _OUTPUT_POLL_MAX_MS);
      }
      loaded = true;
      finishedRead = finalRead;
      // After the server ended the stream of a run the page still thinks is live, a read of an agent that is no
      // longer in memory that adds nothing (idle, or the re-read after it left) means nothing more will be written:
      // stop instead of polling for good, and remember the status so ensure() does not restart a run that is still
      // paused or awaiting approval.
      if (untilGone && !inMemory && (lines.length === 0 || left)) {
        finishedRead = true;
        idleAt = pageStatus;
      }
    } catch (e) {
      if (!isCurrent()) return;
      backoffMs = Math.min(backoffMs * 1.5, _OUTPUT_POLL_MAX_MS);
    }
    if (finishedRead) { transport = null; return; }
    if (isCurrent()) pollTimer = setTimeout(poll, backoffMs);
  }

  function startPolling(once, afterServerDone) {
    cancelPolling();
    transport = 'poll';
    readOnce = once;
    untilGone = afterServerDone === true;
    lastInMemory = null;
    idleAt = null;
    backoffMs = _OUTPUT_POLL_BASE_MS;
    poll();
  }

  // Drops the stream and re-reads the run from line 0 by polling.
  function fallBackToPolling(es, id) {
    if (es === source) closeSource();
    if (runId === id) {
      cursor = 0;
      renderer.clear();
      startPolling(false);
    }
  }

  async function reconcile(id, es, resume) {
    var snapshot = null;
    var times = null;
    var snapshotSeq = null;
    var controller = new AbortController();
    var deadline = setTimeout(function() { controller.abort(); }, _OUTPUT_BACKFILL_TIMEOUT_MS);
    try {
      var data = await fetchAPI(apiUrl('/agents/' + id + '/output?since=0'), { signal: controller.signal });
      snapshot = data.lines || [];
      times = data.times;
      snapshotSeq = Number.isInteger(data.seq) ? data.seq : null;
    } catch (e) {
      console.warn('Output backfill failed', e);
    } finally {
      clearTimeout(deadline);
    }
    // Switched runs, stopped, or hid the tab again: this stream is no longer the live one.
    if (id !== runId || es !== source) return;
    if (snapshot === null) {
      // The lines written while the tab was hidden are unknown, and appending the held ones to the old content
      // would hide the gap. Re-read the whole run instead.
      fallBackToPolling(es, id);
      return;
    }
    renderer.replace(snapshot, times);
    loaded = true;
    var held = resume.held.slice(_outputOverlap(snapshot, resume.held, resume.connectedSeq, snapshotSeq));
    resume.holding = false;
    resume.held = [];
    held.forEach(function(h) { renderer.append(h.text, h.time); });
    if (resume.done) endStream();
  }

  // The server ended the stream. A run the page still considers live (a paused one, or one whose status push has not
  // landed yet) keeps being read by polling until the agent has left memory, so ensure() has no reason to restart
  // (clear and re-read) it meanwhile; when the chain ends on a status that is not finished, idleAt remembers it and
  // ensure() restarts only once the status changes. A finished run is fully read. The read starts from line 0: the
  // in-memory buffer holds only the last 5000 lines, so no count of the lines drawn is a valid `since` (poll() counts
  // it in the run's lifetime lines while the agent is in memory, and in stored lines after). replace() draws only the
  // lines the held ones do not already show.
  function endStream() {
    source = null;
    transport = null;
    if (runId !== null && !sovaOutputFinished(pageStatus)) {
      cursor = 0;
      startPolling(false, true);
    }
  }

  // resume is the state of a backfilled stream: lines pushed while the backfill is in flight are held in
  // resume.held instead of drawn (see reconcile()).
  function connect(id, resume) {
    closeSource();
    var es = new EventSource(apiUrl('/agents/' + id + '/output/stream'));
    source = es;
    transport = 'sse';

    es.addEventListener('output', function(e) {
      if (runId !== id) return;
      var line = _outputParseEvent(e.data);
      if (resume.holding) { resume.held.push(line); return; }
      renderer.append(line.text, line.time);
    });

    // The server subscribes before it sends "connected" and reports in it how many lines the run had buffered by
    // then (seq): everything written from here on is pushed to this stream, everything before it is in the backfill.
    es.addEventListener('connected', function(e) {
      // A late "connected" after the wait timer already gave the stream up has nothing left to reconcile.
      if (!resume.holding) return;
      clearTimeout(resume.connectTimer);
      resume.connectedSeq = _outputParseSeq(e.data);
      reconcile(id, es, resume);
    });

    // The server dropped a line for this subscriber (its queue was full), so the stream has a hole the reader
    // cannot locate: the sequence arithmetic would be off by the missing lines. Re-read the whole run instead.
    es.addEventListener('gap', function() {
      if (runId !== id || es !== source) return;
      fallBackToPolling(es, id);
    });

    es.addEventListener('done', function() {
      if (resume.holding) {
        // The run ended while the backfill is in flight. This stays the live stream until reconcile() has drawn
        // the backfill and the held lines, and retires it then.
        resume.done = true;
        es.close();
        return;
      }
      if (es === source) { es.close(); endStream(); }
    });

    es.onerror = function() { fallBackToPolling(es, id); };

    // Every line is held until "connected" arrives, and onerror does not fire while a socket stays open, so a
    // proxy that buffers the first event would leave the pane empty for good. Past the wait the stream is given
    // up for polling, which reads the run from line 0 and needs no subscription point to be exact.
    resume.connectTimer = setTimeout(function() {
      if (resume.holding && resume.connectedSeq === null && es === source && runId === id) {
        fallBackToPolling(es, id);
      }
    }, _OUTPUT_CONNECT_WAIT_MS);
  }

  // The SSE stream does not replay output, so the lines produced before it connected come from a full fetch. The
  // stream is opened first and holds its lines back until that fetch lands: connecting only afterwards would lose
  // whatever the agent wrote in between.
  function openStream(id) {
    backoffMs = _OUTPUT_POLL_BASE_MS;
    connect(id, { holding: true, held: [], connectedSeq: null, done: false, connectTimer: null });
  }

  function onVisibility() {
    if (runId === null) return;
    if (document.hidden) {
      closeSource();
      cancelPolling();
    } else if (transport === 'poll') {
      // The agent may have left memory while the tab was hidden, which changes what `since` means, and the chain's
      // memory of which numbering the cursor is in is reset by startPolling(). Read the whole run again: replace()
      // draws only what is new, or redraws.
      cursor = 0;
      startPolling(readOnce, untilGone);
    } else if (transport === 'sse') {
      openStream(runId);
    }
  }

  function stop() {
    runId = null;
    pageStatus = null;
    transport = null;
    idleAt = null;
    cursor = 0;
    loaded = false;
    cancelPolling();
    closeSource();
    if (listening) { document.removeEventListener('visibilitychange', onVisibility); listening = false; }
  }

  function start(id, runStatus) {
    stop();
    runId = id;
    pageStatus = runStatus;
    renderer.clear();
    document.addEventListener('visibilitychange', onVisibility);
    listening = true;
    if (sovaOutputFinished(runStatus)) startPolling(true);
    else openStream(id);
  }

  return {
    start: start,
    stop: stop,
    ensure: function(id, runStatus) {
      if (runId === id) pageStatus = runStatus;
      // A run that failed over to polling while live is now finished: its next read is the last one.
      if (runId === id && transport === 'poll' && sovaOutputFinished(runStatus)) { readOnce = true; return; }
      if (runId === id && (transport !== null || (loaded && sovaOutputFinished(runStatus)))) return;
      // The poll chain ended on an agent that has left memory while the run is paused or awaiting approval: nothing
      // more is written until its status changes, so a page re-render must not clear and re-read the pane.
      if (runId === id && loaded && idleAt !== null && idleAt === runStatus) return;
      start(id, runStatus);
    },
    runId: function() { return runId; }
  };
}
// end of the agent output helpers
