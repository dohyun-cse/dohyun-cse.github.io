// The New poll page (poll/new.html): collects the meeting title, topic, duration, candidate
// dates, daily window, and time zone, then opens the pre-filled "Poll:" issue form
// (.github/ISSUE_TEMPLATE/poll.yml). The Meeting poll workflow (poll/scripts/polls.js) checks it,
// writes poll/data/<id>.json, and comments on the issue with the poll's link.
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
  var $ = function (id) { return document.getElementById(id); };
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function option(select, value, text, selected) {
    var o = el('option', null, text);
    o.value = value;
    o.selected = !!selected;
    select.append(o);
  }

  var dates = [];

  [30, 60, 90, 120, 150, 180].forEach(function (m) {
    option($('duration'), m, m < 60 ? m + ' minutes' : (m / 60) + (m === 60 ? ' hour' : ' hours'), m === 60);
  });
  for (var t = 0; t <= 1440; t += Core.STEP) {
    if (t < 1440) option($('from'), Core.hhmm(t), Core.clock(t), t === 540);
    if (t > 0) option($('to'), Core.hhmm(t), t === 1440 ? 'midnight' : Core.clock(t), t === 1080);
  }
  var mine = Core.browserZone();
  Core.zones([mine]).forEach(function (z) { option($('tz'), z, Core.zoneLabel(z, Date.now()), z === mine); });
  window.PollZones.enhance($('tz'));

  function shift(date, days) {
    var d = new Date(date + 'T12:00:00Z');
    d.setUTCDate(d.getUTCDate() + days);
    return d.toISOString().slice(0, 10);
  }
  var today = new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 10);
  $('respond-by').min = today;

  function fail(message) {
    $('error').textContent = message;
    $('error').hidden = !message;
    return false;
  }

  function render() {
    var list = $('dates');
    list.textContent = '';
    dates.forEach(function (d) {
      var li = el('li', null, Core.dateLabel(d));
      var x = el('button', null, '×');
      x.type = 'button';
      x.setAttribute('aria-label', 'Remove ' + Core.dateLabel(d));
      x.addEventListener('click', function () {
        setDate(d, false);
      });
      li.append(x);
      list.append(li);
    });
    var from = Core.parseTime($('from').value);
    var to = Core.parseTime($('to').value);
    $('summary').textContent = dates.length
      ? dates.length + (dates.length === 1 ? ' date, ' : ' dates, ') + Core.clock(from) + ' to ' + (to === 1440 ? 'midnight' : Core.clock(to)) + ' ' + $('tz').value.replace(/_/g, ' ')
      : 'No dates picked yet';
    drawCalendar();
    drawZones();
  }

  // ---- The calendar: click a day to add or remove it, or drag across several ----

  var MONTH_NAMES = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  var shown = today.slice(0, 7); // the month on screen, "YYYY-MM"
  var painting = null; // while dragging: true adds days, false removes them

  function setDate(d, on) {
    var at = dates.indexOf(d);
    if (on && at === -1) {
      if (dates.length >= Core.MAX_DATES) return fail('A poll can offer at most ' + Core.MAX_DATES + ' dates.');
      dates.push(d);
      dates.sort();
    } else if (!on && at !== -1) {
      dates.splice(at, 1);
    }
    fail('');
    render();
  }

  function drawCalendar() {
    var y = +shown.slice(0, 4), m = +shown.slice(5, 7);
    $('cal-month').textContent = MONTH_NAMES[m - 1] + ' ' + y;
    $('cal-prev').disabled = shown <= today.slice(0, 7);
    var grid = $('cal-grid');
    var focused = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.date : null;
    grid.textContent = '';
    ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'].forEach(function (w) { grid.append(el('div', 'cal-wd', w)); });
    var first = new Date(Date.UTC(y, m - 1, 1)).getUTCDay();
    var days = new Date(Date.UTC(y, m, 0)).getUTCDate();
    for (var k = 0; k < first; k++) grid.append(el('div'));
    for (var day = 1; day <= days; day++) {
      var d = shown + '-' + (day < 10 ? '0' : '') + day;
      var on = dates.indexOf(d) !== -1;
      var b = el('button', 'cal-day' + (on ? ' on' : '') + (d === today ? ' today' : ''), String(day));
      b.type = 'button';
      b.dataset.date = d;
      b.disabled = d < today;
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
      b.setAttribute('aria-label', Core.dateLabel(d) + (on ? ', selected' : ''));
      grid.append(b);
    }
    if (focused) {
      var again = grid.querySelector('[data-date="' + focused + '"]');
      if (again) again.focus({ preventScroll: true });
    }
  }
  function moveMonth(by) {
    var d = new Date(Date.UTC(+shown.slice(0, 4), +shown.slice(5, 7) - 1 + by, 1));
    shown = d.toISOString().slice(0, 7);
    drawCalendar();
  }
  $('cal-prev').addEventListener('click', function () { moveMonth(-1); });
  $('cal-next').addEventListener('click', function () { moveMonth(1); });

  function dayAt(target) {
    return target && target.dataset && target.dataset.date && !target.disabled ? target : null;
  }
  $('cal-grid').addEventListener('pointerdown', function (e) {
    var b = dayAt(e.target);
    if (!b || (e.button != null && e.button > 0)) return;
    e.preventDefault();
    b.focus({ preventScroll: true });
    painting = dates.indexOf(b.dataset.date) === -1;
    setDate(b.dataset.date, painting);
  });
  window.addEventListener('pointermove', function (e) {
    if (painting == null) return;
    var b = dayAt(document.elementFromPoint(e.clientX, e.clientY));
    if (b && $('cal-grid').contains(b) && (dates.indexOf(b.dataset.date) !== -1) !== painting) setDate(b.dataset.date, painting);
  });
  window.addEventListener('pointerup', function () { painting = null; });
  window.addEventListener('pointercancel', function () { painting = null; });
  // Keyboard: Space or Enter toggles the focused day; arrow keys move between days.
  $('cal-grid').addEventListener('keydown', function (e) {
    var b = dayAt(e.target);
    if (!b) return;
    if (e.key === ' ' || e.key === 'Enter') {
      e.preventDefault();
      setDate(b.dataset.date, dates.indexOf(b.dataset.date) === -1);
      return;
    }
    var step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7 }[e.key];
    if (!step) return;
    e.preventDefault();
    var next = shift(b.dataset.date, step);
    if (next < today) return;
    if (next.slice(0, 7) !== shown) { shown = next.slice(0, 7); drawCalendar(); }
    var target = $('cal-grid').querySelector('[data-date="' + next + '"]');
    if (target) target.focus();
  });

  ['from', 'to', 'tz'].forEach(function (id) { $(id).addEventListener('change', render); });

  // ---- Preview: what the window means in the participants' time zones ----
  // Not part of the poll; the list is kept in this browser only.

  var ZKEY = 'meeting-poll-participant-zones';
  var pzones = [];
  try { pzones = (JSON.parse(localStorage.getItem(ZKEY)) || []).filter(Core.validZone); } catch (e) { pzones = []; }
  var advice = null; // { from, to } in minutes of the poll's day

  // How kind a local time of day is: a working hour, an early or late one, or the night.
  function comfort(minutes) {
    var m = ((minutes % 1440) + 1440) % 1440;
    if (m >= 480 && m < 1080) return 'good';
    if (m >= 420 && m < 1320) return 'ok';
    return 'bad';
  }
  // The date the preview is worked out for: the first candidate date, else today.
  function refDate() {
    return dates[0] || today;
  }
  function span(a, b, baseDate) {
    var days = Math.round((Date.parse(b.date) - Date.parse(baseDate)) / 86400000);
    var before = Math.round((Date.parse(a.date) - Date.parse(baseDate)) / 86400000);
    return (before < 0 ? 'previous day, ' : before > 0 ? 'next day, ' : '') + Core.clock(a.minutes) + ' to ' + Core.clock(b.minutes) +
      (days !== before ? (days > 0 ? ', next day' : ', same day') : '');
  }

  function drawZones() {
    var list = $('ptzs');
    list.textContent = '';
    pzones.forEach(function (z) {
      var li = el('li', null, z.replace(/_/g, ' '));
      var x = el('button', null, '×');
      x.type = 'button';
      x.setAttribute('aria-label', 'Remove ' + z);
      x.addEventListener('click', function () {
        pzones = pzones.filter(function (y) { return y !== z; });
        saveZones();
        drawZones();
      });
      li.append(x);
      list.append(li);
    });

    var own = $('tz').value;
    var others = pzones.filter(function (z) { return z !== own; });
    $('zone-preview').hidden = !others.length;
    if (!others.length) return;
    var date = refDate();
    var from = Core.parseTime($('from').value);
    var to = Core.parseTime($('to').value);
    var strip = $('zstrip');
    strip.textContent = '';
    strip.style.gridTemplateColumns = 'auto 1fr';
    if (to <= from) return;
    [own].concat(others).forEach(function (z) {
      var a = Core.local(Core.wallToUtc(date, from, own), z);
      var b = Core.local(Core.wallToUtc(date, to, own), z);
      var name = el('div', 'zname', z.replace(/_/g, ' ') + (z === own ? ' (the poll)' : ''));
      name.append(el('span', null, span(a, b, date)));
      var cells = el('div', 'zcells');
      for (var m = from; m < to; m += Core.STEP) {
        var l = Core.local(Core.wallToUtc(date, m, own), z);
        var c = el('div', 'zc ' + comfort(l.minutes), l.minutes % 60 === 0 ? String((Math.floor(l.minutes / 60) + 11) % 12 + 1) + (l.minutes < 720 ? 'a' : 'p') : '');
        c.title = Core.clock(l.minutes) + ' in ' + z.replace(/_/g, ' ');
        cells.append(c);
      }
      strip.append(name, cells);
    });

    // The longest stretch of the poll's day that is 8 am to 6 pm for everyone; failing
    // that, 7 am to 10 pm for everyone.
    var all = [own].concat(others);
    function longest(levels) {
      var best = null, start = null;
      for (var m = 0; m <= 1440; m += Core.STEP) {
        var ok = m < 1440 && all.every(function (z) {
          return levels.indexOf(comfort(Core.local(Core.wallToUtc(date, m, own), z).minutes)) !== -1;
        });
        if (ok && start == null) start = m;
        if (!ok && start != null) {
          if (!best || m - start > best.to - best.from) best = { from: start, to: m };
          start = null;
        }
      }
      return best;
    }
    var duration = Number($('duration').value);
    var good = longest(['good']);
    var okay = longest(['good', 'ok']);
    var zoneName = own.replace(/_/g, ' ');
    var range = function (r) { return Core.clock(r.from) + ' to ' + (r.to === 1440 ? 'midnight' : Core.clock(r.to)) + ' ' + zoneName; };
    advice = null;
    if (good && good.to - good.from >= duration) {
      advice = good;
      $('zone-advice').textContent = 'Working hours (8 am to 6 pm) for everyone: ' + range(good) + '.';
    } else if (okay && okay.to - okay.from >= duration) {
      advice = okay;
      $('zone-advice').textContent = 'No ' + (duration < 60 ? duration + '-minute' : duration / 60 + '-hour') + ' stretch falls in working hours for everyone. Between 7 am and 10 pm for everyone: ' + range(okay) + '.';
    } else {
      $('zone-advice').textContent = 'No time of day is between 7 am and 10 pm for everyone, so someone will have to join at night.';
    }
    $('use-advice').hidden = !advice || (advice.from === from && advice.to === to);
  }
  function saveZones() {
    try { localStorage.setItem(ZKEY, JSON.stringify(pzones)); } catch (e) { /* not remembered */ }
  }
  Core.zones([mine]).forEach(function (z) { option($('ptz'), z, Core.zoneLabel(z, Date.now()), z === mine); });
  window.PollZones.enhance($('ptz'));
  $('add-ptz').addEventListener('click', function () {
    var z = $('ptz').value;
    if (pzones.indexOf(z) === -1) pzones.push(z);
    saveZones();
    drawZones();
  });
  $('use-advice').addEventListener('click', function () {
    if (!advice) return;
    $('from').value = Core.hhmm(advice.from);
    $('to').value = Core.hhmm(advice.to);
    render();
  });
  $('duration').addEventListener('change', drawZones);

  $('create').addEventListener('click', function () {
    var title = $('title').value.replace(/\s+/g, ' ').trim();
    var duration = Number($('duration').value);
    var from = Core.parseTime($('from').value);
    var to = Core.parseTime($('to').value);
    if (!title) { $('title').focus(); return fail('Give the meeting a title.'); }
    if (!dates.length) return fail('Pick at least one candidate date on the calendar.');
    if (to - from < duration) return fail('The daily window is shorter than the meeting. Widen it or shorten the meeting.');
    var by = $('respond-by').value;
    if (by && by > dates[dates.length - 1]) return fail('The "Respond by" date is after the last candidate date.');
    fail('');
    var q = '?template=poll.yml' +
      '&title=' + encodeURIComponent('Poll: ' + title) +
      '&meeting_title=' + encodeURIComponent(title) +
      '&topic=' + encodeURIComponent($('topic').value.trim()) +
      '&duration=' + encodeURIComponent(duration) +
      '&dates=' + encodeURIComponent(dates.join('\n')) +
      '&window=' + encodeURIComponent(Core.hhmm(from) + '-' + Core.hhmm(to)) +
      '&timezone=' + encodeURIComponent($('tz').value) +
      '&respond_by=' + encodeURIComponent(by) +
      '&show_others=' + ($('show-others').checked ? 'yes' : 'no');
    window.open('https://github.com/' + repo.owner + '/' + repo.repo + '/issues/new' + q, '_blank', 'noopener');
  });

  render();
})();
