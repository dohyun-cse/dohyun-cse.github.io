// The meeting poll page (poll/). With ?id=<poll> it draws that poll from data/<poll>.json
// (there is no list of polls; without an id the page only says so): a grid to mark your availability by
// clicking and dragging, in a time zone of your choice, and (unless the poll hides answers;
// ?results=1 shows them regardless) a timetable of everyone's availability.
// Submit opens the pre-filled "Availability:" issue form (.github/ISSUE_TEMPLATE/availability.yml);
// the Meeting poll workflow (poll/scripts/polls.js) records it under the sender's GitHub login.
(function () {
  'use strict';
  var Core = window.PollCore;
  // The repository whose issue forms the buttons open. On GitHub Pages it comes from the
  // URL: a user site (owner.github.io/poll/) is the repository "owner.github.io", a project
  // site (owner.github.io/repo/poll/) is "repo". Elsewhere (local testing) it is CONFIG.
  var CONFIG = { owner: 'dohyun-cse', repo: 'dohyun-cse.github.io' };
  function repoInfo() {
    var host = location.hostname;
    if (/\.github\.io$/i.test(host)) {
      var owner = host.split('.')[0];
      var seg = location.pathname.split('/').filter(Boolean)[0];
      return { owner: owner, repo: !seg || seg === 'poll' ? host : seg };
    }
    return CONFIG;
  }
  var repo = repoInfo();
  var issuesBase = 'https://github.com/' + repo.owner + '/' + repo.repo + '/issues';
  var $ = function (id) { return document.getElementById(id); };
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function store(key, value) {
    try {
      if (value === undefined) return JSON.parse(localStorage.getItem(key));
      localStorage.setItem(key, JSON.stringify(value));
    } catch (e) { /* private browsing: nothing is remembered */ }
    return null;
  }
  function fetchJson(path) {
    return fetch(path + '?t=' + Date.now(), { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error(r.status === 404 ? 'not found' : 'HTTP ' + r.status);
      return r.json();
    });
  }
  function plural(n, one, many) { return n + ' ' + (n === 1 ? one : many); }
  function hours(slots) {
    var h = slots * Core.STEP / 60;
    return h + (h === 1 ? ' hour' : ' hours');
  }

  var params = new URLSearchParams(location.search);
  var id = (params.get('id') || '').toLowerCase();

  // There is no list of polls: a poll is reached only through the link its organizer shares.
  if (!Core.validId(id)) {
    $('notice').hidden = false;
    $('notice').textContent = id
      ? 'This link does not name a poll. Check that it was copied in full.'
      : 'To answer a poll, open the link its organizer sent you.';
    return;
  }

  // ---- One poll ----

  var KEY = 'meeting-poll:' + id;
  var saved = store(KEY) || {};
  var state = {
    poll: null,
    slots: [],
    tz: store('meeting-poll-tz') || Core.browserZone(),
    mine: {}, // slot start (ms) -> true: the times marked as available
    cant: {}, // the times marked as not available; a slot in neither is undecided
    brush: 'free', // what dragging marks: 'free' or 'cant'
    layout: null,
  };
  if (!Core.validZone(state.tz)) state.tz = Core.browserZone();
  (saved.slots || []).forEach(function (t) { state.mine[t] = true; });
  (saved.busy || []).forEach(function (t) { if (!state.mine[t]) state.cant[t] = true; });
  $('name').value = saved.name || '';
  $('note').value = saved.note || '';

  function mySlots() { return state.slots.filter(function (t) { return state.mine[t]; }); }
  function myBusy() { return state.slots.filter(function (t) { return state.cant[t] && !state.mine[t]; }); }
  function remember() {
    store(KEY, { name: $('name').value, note: $('note').value, slots: mySlots(), busy: myBusy() });
  }
  function showAll() { return state.poll.show_others !== false || params.get('results') === '1'; }

  // One column per candidate date, holding that date's window from top to bottom, so a
  // window that crosses midnight in the reader's time zone still reads as one stretch.
  // Row labels are the reader's clock times, taken from the first column.
  function layout(poll, tz) {
    var cols = poll.dates.map(function (d) {
      var slots = Core.pollSlots({ timezone: poll.timezone, window: poll.window, dates: [d] });
      var first = slots.length ? Core.local(slots[0], tz) : null;
      var last = slots.length ? Core.local(slots[slots.length - 1], tz) : null;
      return { slots: slots, first: first, last: last };
    }).filter(function (c) { return c.slots.length; });
    var rows = cols.reduce(function (n, c) { return Math.max(n, c.slots.length); }, 0);
    return { cols: cols, rows: rows };
  }
  function slotAt(lay, c, r) {
    var col = lay.cols[c];
    return col && col.slots[r] != null ? col.slots[r] : null;
  }

  // Draws the grid; cell(t, c, r) returns the element for the slot starting at t.
  function drawGrid(box, lay, cell) {
    box.textContent = '';
    box.style.gridTemplateColumns = 'auto repeat(' + lay.cols.length + ', minmax(68px, 1fr))';
    box.append(el('div'));
    lay.cols.forEach(function (col) {
      var p = Core.dateParts(col.first.date);
      var h = el('div', 'col-head', p.weekday);
      h.append(el('span', null, p.day + (col.last.date !== col.first.date ? ' into ' + Core.dateParts(col.last.date).weekday : '')));
      box.append(h);
    });
    var base = lay.cols.length ? lay.cols[0].first.minutes : 0;
    for (var r = 0; r < lay.rows; r++) {
      var m = base + r * Core.STEP;
      var hour = m % 60 === 0;
      box.append(el('div', 'row-head' + (hour ? ' hour' : ''), hour ? Core.clock(m) : ''));
      for (var c = 0; c < lay.cols.length; c++) {
        var t = slotAt(lay, c, r);
        var e = t == null ? el('div', 'gap') : cell(t, c, r);
        if (hour) e.classList.add('hour');
        if (t != null) {
          var l = Core.local(t, state.tz);
          e.setAttribute('aria-label', Core.dateLabel(l.date) + ', ' + Core.clock(l.minutes));
        }
        box.append(e);
      }
    }
  }

  function others(t, tallied) {
    return tallied.free[t] || [];
  }

  function cellState(b) {
    var t = b.dataset.t;
    var on = !!state.mine[t];
    var no = !on && !!state.cant[t];
    b.classList.toggle('on', on);
    b.classList.toggle('no', no);
    b.setAttribute('aria-label', b.dataset.when + ': ' + (on ? 'available' : no ? 'not available' : 'not marked'));
  }

  function drawEdit() {
    var tallied = showAll() ? Core.tally(state.poll, state.poll.responses) : null;
    drawGrid($('grid'), state.layout, function (t, c, r) {
      var n = tallied ? others(t, tallied).length : 0;
      var b = el('button', 'cell', n ? String(n) : '');
      b.type = 'button';
      b.dataset.t = t;
      b.dataset.c = c;
      b.dataset.r = r;
      if (n) b.title = plural(n, 'person', 'people') + ' available: ' + others(t, tallied).map(function (p) { return p.name; }).join(', ');
      return b;
    });
    Array.prototype.forEach.call($('grid').querySelectorAll('.cell'), function (b) {
      b.dataset.when = b.getAttribute('aria-label');
      cellState(b);
    });
    summarize();
  }

  function paintCells() {
    Array.prototype.forEach.call($('grid').querySelectorAll('.cell'), cellState);
    summarize();
  }

  function summarize() {
    var n = mySlots().length;
    var x = myBusy().length;
    $('summary').textContent = n || x
      ? [n ? hours(n) + ' available' : '', x ? hours(x) + ' not available' : ''].filter(Boolean).join(', ')
      : 'Nothing marked yet';
  }

  function setBrush(brush) {
    state.brush = brush;
    Array.prototype.forEach.call($('brush').children, function (b) {
      var on = b.dataset.brush === brush;
      b.setAttribute('aria-checked', on ? 'true' : 'false');
      b.tabIndex = on ? 0 : -1;
    });
    $('grid').classList.toggle('brush-cant', brush === 'cant');
  }
  $('brush').addEventListener('click', function (e) {
    var b = e.target.closest ? e.target.closest('button[data-brush]') : null;
    if (b) setBrush(b.dataset.brush);
  });
  $('brush').addEventListener('keydown', function (e) {
    if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].indexOf(e.key) === -1) return;
    e.preventDefault();
    setBrush(state.brush === 'free' ? 'cant' : 'free');
    $('brush').querySelector('[aria-checked="true"]').focus();
  });

  function drawResults() {
    var poll = state.poll;
    var people = poll.responses || [];
    var visible = showAll();
    $('results').hidden = !visible || !people.length;
    if (visible && people.length) {
      var tallied = Core.tally(poll, people);
      var total = people.length;
      // First names in the cells, with a last initial where two people share one.
      var short = {};
      var firsts = people.map(function (p) { return String(p.name).trim().split(/\s+/)[0]; });
      people.forEach(function (p, k) {
        var parts = String(p.name).trim().split(/\s+/);
        var twice = firsts.filter(function (f) { return f === firsts[k]; }).length > 1;
        short[Core.responseKey(p)] = twice && parts.length > 1 ? parts[0] + ' ' + parts[parts.length - 1].charAt(0) + '.' : parts[0];
      });
      drawGrid($('heat'), state.layout, function (t) {
        var free = others(t, tallied);
        var c = el('div', 'cell', free.map(function (p) { return short[Core.responseKey(p)]; }).join(', '));
        var share = free.length / total;
        c.style.setProperty('--share', share.toFixed(3));
        if (share > 0.55) c.classList.add('most');
        if (free.length === total && total > 1) c.classList.add('all');
        var cant = tallied.busy[t] || [];
        if (cant.length) c.classList.add('blocked');
        c.title = (free.length ? free.length + ' of ' + total + ' available: ' + free.map(function (p) { return p.name; }).join(', ') : 'Nobody is available') +
          (cant.length ? '. Not available: ' + cant.map(function (p) { return p.name; }).join(', ') : '');
        return c;
      });
      $('results-hint').textContent = 'Each half hour lists who is available and is shaded by how many of the ' + plural(total, 'person', 'people') +
        ' who answered that is' + (total > 1 ? '; a green outline means everyone' : '') + '. A red edge means someone marked that time as not available. Hover over a time to see everyone.';
    }

    $('who').hidden = !people.length;
    var ul = $('people');
    ul.textContent = '';
    people.forEach(function (p) {
      var li = el('li');
      var head = el('div', 'acts');
      head.append(el('span', 'name', p.name));
      if (p.login) head.append(el('span', 'mail', '@' + p.login));
      li.append(head);
      if (visible) {
        var n = Core.slotsIn(Core.parseIntervals(p.slots), state.slots).length;
        var x = Core.slotsIn(Core.parseIntervals(p.busy), state.slots).length;
        li.append(el('span', 'mail', (n ? hours(n) + ' available' : 'No time marked as available') + (x ? ', ' + hours(x) + ' not available' : '')));
        if (p.note) li.append(el('p', 'note', p.note));
        var acts = el('div', 'acts');
        var load = el('button', 'btn link', 'This is me: load my answer into the grid');
        load.type = 'button';
        load.addEventListener('click', function () {
          state.mine = {};
          state.cant = {};
          Core.slotsIn(Core.parseIntervals(p.slots), state.slots).forEach(function (t) { state.mine[t] = true; });
          Core.slotsIn(Core.parseIntervals(p.busy), state.slots).forEach(function (t) { if (!state.mine[t]) state.cant[t] = true; });
          $('name').value = p.name;
          $('note').value = p.note || '';
          remember();
          paintCells();
          $('mark').scrollIntoView({ block: 'start' });
        });
        acts.append(load);
        li.append(acts);
      }
      ul.append(li);
    });
    if (people.length && !visible) {
      ul.append(el('li', 'mail', 'The organizer has chosen not to show availability on this page.'));
    }
  }

  function drawHeader() {
    var poll = state.poll;
    document.title = poll.title + ' · Meeting poll';
    $('title').textContent = poll.title;
    $('topic').textContent = poll.topic || '';
    $('topic').hidden = !poll.topic;
    var facts = $('facts');
    facts.textContent = '';
    facts.hidden = false;
    function fact(dt, dd, fine, key) {
      var box = el('div', 'fact' + (key ? ' key' : ''));
      box.append(el('dt', null, dt));
      var d = el('dd', null, dd);
      if (fine) d.append(el('span', 'fine', fine));
      box.append(d);
      facts.append(box);
    }
    var d = poll.dates;
    var w = poll.window;
    fact('Length', poll.duration < 60 ? poll.duration + ' minutes' : hours(poll.duration / Core.STEP));
    fact('Dates', d.length === 1 ? Core.dateLabel(d[0]) : Core.dateParts(d[0]).day + ' to ' + Core.dateParts(d[d.length - 1]).day, plural(d.length, 'date', 'dates') + ' offered');
    fact('Each day', Core.clock(Core.parseTime(w.start)) + ' to ' + (w.end === '24:00' ? 'midnight' : Core.clock(Core.parseTime(w.end))), Core.zoneLabel(poll.timezone, state.slots[0] || Date.now()));
    if (poll.respond_by) fact('Respond by', Core.dateLabel(poll.respond_by), 'End of day, ' + poll.timezone.replace(/_/g, ' '), true);
    fact('Answers', String((poll.responses || []).length), poll.created_by ? 'Organizer: @' + poll.created_by : null);
  }

  function drawZones() {
    var sel = $('tz');
    sel.textContent = '';
    var ref = state.slots[0] || Date.now();
    Core.zones([state.tz, state.poll.timezone, Core.browserZone()]).forEach(function (z) {
      var o = el('option', null, Core.zoneLabel(z, ref));
      o.value = z;
      o.selected = z === state.tz;
      sel.append(o);
    });
    window.PollZones.enhance(sel);
  }

  function render() {
    var poll = state.poll;
    state.slots = Core.pollSlots(poll);
    state.layout = layout(poll, state.tz);
    drawHeader();
    drawZones();
    // After the "Respond by" date answers can still be sent, but they wait for the
    // organizer to accept them (poll/scripts/polls.js), and the page says so.
    var late = Core.isClosed(poll, Date.now());
    var organizer = poll.created_by ? '@' + poll.created_by : 'the organizer';
    $('mark').hidden = false;
    $('mark-hint').hidden = !late;
    $('mark-hint').textContent = late
      ? 'The deadline for this poll (' + Core.dateLabel(poll.respond_by) + ') has passed. You can still send or change an answer: it is recorded once ' + organizer + ' accepts it.'
      : '';
    $('submit').textContent = late ? 'Send a late answer' : 'Submit my availability';
    $('submit-note').textContent = late
      ? 'Your answer appears here once ' + organizer + ' accepts it on that issue; GitHub notifies them when you send it.'
      : 'Your answer appears here within about a minute, and submitting again replaces it.';
    $('submit-box').classList.toggle('closed', late);
    drawEdit();
    drawResults();
  }

  // ---- Marking: press on a cell and drag to mark or clear the rectangle in between ----

  var drag = null; // { mine, cant: the marks before the drag; brush; value; c; r }
  function cellAt(target) {
    return target && target.classList && target.classList.contains('cell') && target.dataset.t ? target : null;
  }
  function copy(map) {
    var out = {};
    Object.keys(map).forEach(function (t) { out[t] = true; });
    return out;
  }
  // Marks one slot with the brush (taking it out of the other kind), or clears the brush's mark.
  function mark(maps, brush, t, value) {
    var own = brush === 'free' ? maps.mine : maps.cant;
    var other = brush === 'free' ? maps.cant : maps.mine;
    if (value) { own[t] = true; delete other[t]; } else delete own[t];
  }
  function applyDrag(c, r) {
    var c0 = Math.min(drag.c, c), c1 = Math.max(drag.c, c);
    var r0 = Math.min(drag.r, r), r1 = Math.max(drag.r, r);
    var maps = { mine: copy(drag.mine), cant: copy(drag.cant) };
    for (var i = c0; i <= c1; i++) {
      for (var j = r0; j <= r1; j++) {
        var t = slotAt(state.layout, i, j);
        if (t != null) mark(maps, drag.brush, t, drag.value);
      }
    }
    state.mine = maps.mine;
    state.cant = maps.cant;
    paintCells();
  }
  function marked(t) { return !!(state.brush === 'free' ? state.mine[t] : state.cant[t]); }
  $('grid').addEventListener('pointerdown', function (e) {
    var b = cellAt(e.target);
    if (!b || (e.button != null && e.button > 0)) return;
    e.preventDefault();
    b.focus({ preventScroll: true });
    drag = { mine: copy(state.mine), cant: copy(state.cant), brush: state.brush, value: !marked(b.dataset.t), c: +b.dataset.c, r: +b.dataset.r };
    applyDrag(drag.c, drag.r);
  });
  window.addEventListener('pointermove', function (e) {
    if (!drag) return;
    var b = cellAt(document.elementFromPoint(e.clientX, e.clientY));
    if (b && $('grid').contains(b)) applyDrag(+b.dataset.c, +b.dataset.r);
  });
  function endDrag() {
    if (!drag) return;
    drag = null;
    remember();
  }
  window.addEventListener('pointerup', endDrag);
  window.addEventListener('pointercancel', endDrag);
  // Keyboard: Space or Enter toggles the focused cell; arrow keys move between cells.
  $('grid').addEventListener('keydown', function (e) {
    var b = cellAt(e.target);
    if (!b) return;
    if (e.key === ' ' || e.key === 'Enter') {
      e.preventDefault();
      mark(state, state.brush, b.dataset.t, !marked(b.dataset.t));
      paintCells();
      remember();
      return;
    }
    var move = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[e.key];
    if (!move) return;
    e.preventDefault();
    var next = $('grid').querySelector('.cell[data-c="' + (+b.dataset.c + move[0]) + '"][data-r="' + (+b.dataset.r + move[1]) + '"]');
    if (next) next.focus();
  });

  $('clear').addEventListener('click', function () {
    state.mine = {};
    state.cant = {};
    paintCells();
    remember();
  });
  $('tz').addEventListener('change', function () {
    state.tz = $('tz').value;
    store('meeting-poll-tz', state.tz);
    state.layout = layout(state.poll, state.tz);
    drawEdit();
    drawResults();
  });
  ['name', 'note'].forEach(function (f) { $(f).addEventListener('input', function () { fail(''); remember(); }); });

  function fail(message) {
    $('error').textContent = message;
    $('error').hidden = !message;
    return false;
  }
  function send(availability, unavailable) {
    var name = $('name').value.replace(/\s+/g, ' ').trim();
    if (!name) { $('name').focus(); return fail('Enter your name first.'); }
    fail('');
    remember();
    var q = '?template=availability.yml' +
      '&title=' + encodeURIComponent('Availability: ' + state.poll.title) +
      '&poll=' + encodeURIComponent(id) +
      '&name=' + encodeURIComponent(name) +
      '&availability=' + encodeURIComponent(availability) +
      '&unavailable=' + encodeURIComponent(unavailable || '') +
      '&note=' + encodeURIComponent($('note').value.trim());
    window.open(issuesBase + '/new' + q, '_blank', 'noopener');
  }
  $('submit').addEventListener('click', function () {
    var slots = mySlots();
    var busy = myBusy();
    if (!slots.length && !busy.length) return fail('Mark at least one time on the grid, or use "None of these times work for me" below.');
    send(slots.length ? Core.toIntervals(slots).join('\n') : 'none', Core.toIntervals(busy).join('\n'));
  });
  $('none').addEventListener('click', function () { send('none'); });

  // ---- Loading ----

  function setStatus(s, text) { $('status').dataset.state = s; $('status-text').textContent = text; }
  function load() {
    setStatus('wait', 'Refreshing…');
    return fetchJson('data/' + id + '.json').then(function (poll) {
      state.poll = poll;
      render();
      setStatus('live', 'Updated ' + new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }) + ' · refresh to see new answers');
    }).catch(function (err) {
      if (state.poll) { setStatus('off', 'Could not refresh (' + err.message + ').'); return; }
      $('notice').hidden = false;
      $('notice').textContent = err.message === 'not found'
        ? 'There is no poll at this link. A new poll takes about a minute to appear; otherwise check that the link was copied in full.'
        : 'Could not load the poll (' + err.message + '). Reload the page to try again.';
    });
  }
  $('refresh').addEventListener('click', load);

  // "Remove my answer" at the end of the page.
  var remove = el('a', null, 'Remove my answer');
  remove.href = issuesBase + '/new?template=availability.yml&title=' + encodeURIComponent('Availability: remove my answer') +
    '&poll=' + encodeURIComponent(id) + '&name=' + encodeURIComponent('-') + '&availability=remove';
  remove.target = '_blank';
  remove.rel = 'noopener';
  $('foot').append(document.createTextNode(' · '), remove);

  load();
})();
