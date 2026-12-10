// Shared by the meeting poll pages (poll/) and the workflow (poll/scripts/polls.js): time zones,
// the poll's 30-minute slots, the text form of an availability, and the tally.
// A poll offers `dates` (YYYY-MM-DD) between `window.start` and `window.end` (HH:MM) in its
// own `timezone`; every slot is kept as a UTC instant, so each reader can view and mark the
// grid in a time zone of their choice.
// Loaded in the browser as window.PollCore and in Node with require().
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.PollCore = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var STEP = 30; // minutes per grid cell
  var STEP_MS = STEP * 60000;
  var MAX_DATES = 21;

  var formatters = {};
  function formatter(tz) {
    if (!formatters[tz]) {
      formatters[tz] = new Intl.DateTimeFormat('en-US', {
        timeZone: tz, hourCycle: 'h23', weekday: 'short',
        year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
      });
    }
    return formatters[tz];
  }

  function validZone(tz) {
    if (typeof tz !== 'string' || !tz || tz.length > 64) return false;
    try { formatter(tz); return true; } catch (e) { return false; }
  }

  // The wall-clock reading of the instant `ms` in `tz`:
  // { date: 'YYYY-MM-DD', minutes: minutes after midnight, weekday: 'Mon' }.
  function local(ms, tz) {
    var p = {};
    formatter(tz).formatToParts(new Date(ms)).forEach(function (x) { p[x.type] = x.value; });
    return {
      date: p.year + '-' + p.month + '-' + p.day,
      minutes: (Number(p.hour) % 24) * 60 + Number(p.minute),
      weekday: p.weekday,
    };
  }

  function pad(n) { return (n < 10 ? '0' : '') + n; }
  function hhmm(minutes) { return pad(Math.floor(minutes / 60)) + ':' + pad(minutes % 60); }
  // "09:30" -> 570; null when it is not a time of day ("24:00" is allowed as an end).
  function parseTime(s) {
    var m = /^(\d{1,2}):(\d{2})$/.exec(String(s || '').trim());
    if (!m) return null;
    var v = Number(m[1]) * 60 + Number(m[2]);
    return Number(m[2]) < 60 && v <= 1440 ? v : null;
  }
  function validDate(s) {
    var m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(s || ''));
    if (!m) return false;
    var d = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3]));
    return d.getUTCFullYear() === +m[1] && d.getUTCMonth() === +m[2] - 1 && d.getUTCDate() === +m[3];
  }

  // The instant at which the clock in `tz` reads `minutes` after midnight on `date`.
  // Around a daylight-saving change the reading may not exist or may occur twice; the
  // result is then the nearest instant the two-pass correction settles on.
  function wallToUtc(date, minutes, tz) {
    var m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(date);
    var target = Date.UTC(+m[1], +m[2] - 1, +m[3]) + minutes * 60000;
    var guess = target;
    for (var i = 0; i < 3; i++) {
      var l = local(guess, tz);
      var lm = /^(\d{4})-(\d{2})-(\d{2})$/.exec(l.date);
      var shown = Date.UTC(+lm[1], +lm[2] - 1, +lm[3]) + l.minutes * 60000;
      if (shown === target) break;
      guess += target - shown;
    }
    return guess;
  }

  // The start instants (ms) of every 30-minute slot the poll offers, in order.
  function pollSlots(poll) {
    var start = parseTime(poll.window && poll.window.start);
    var end = parseTime(poll.window && poll.window.end);
    var out = [];
    if (start == null || end == null) return out;
    (poll.dates || []).forEach(function (date) {
      if (!validDate(date)) return;
      var a = wallToUtc(date, start, poll.timezone);
      var b = wallToUtc(date, end, poll.timezone);
      for (var t = a; t + STEP_MS <= b; t += STEP_MS) out.push(t);
    });
    out.sort(function (x, y) { return x - y; });
    return out.filter(function (t, i) { return i === 0 || t !== out[i - 1]; });
  }

  function iso(ms) { return new Date(ms).toISOString().slice(0, 16) + 'Z'; }

  // Sorted slot starts -> ["2027-01-11T14:00Z/2027-01-11T16:30Z", ...], merging slots that touch.
  function toIntervals(slots) {
    var s = slots.slice().sort(function (x, y) { return x - y; });
    var out = [];
    for (var i = 0; i < s.length; i++) {
      var a = s[i];
      var b = a + STEP_MS;
      while (i + 1 < s.length && s[i + 1] <= b) { i++; b = Math.max(b, s[i] + STEP_MS); }
      out.push(iso(a) + '/' + iso(b));
    }
    return out;
  }

  // The intervals in a text (the Availability field, or a stored list joined by spaces),
  // as [startMs, endMs] pairs; anything that is not an interval is ignored.
  function parseIntervals(text) {
    var out = [];
    var re = /(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})(?::\d{2})?Z\s*\/\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})(?::\d{2})?Z/g;
    var src = Array.isArray(text) ? text.join(' ') : String(text || '');
    var m;
    while ((m = re.exec(src))) {
      var a = Date.parse(m[1] + ':00Z');
      var b = Date.parse(m[2] + ':00Z');
      if (!isNaN(a) && !isNaN(b) && b > a) out.push([a, b]);
    }
    return out;
  }

  // The poll slots that lie wholly inside the intervals.
  function slotsIn(intervals, slots) {
    return slots.filter(function (t) {
      return intervals.some(function (iv) { return iv[0] <= t && t + STEP_MS <= iv[1]; });
    });
  }

  function responseKey(r) {
    return r.login ? 'gh:' + String(r.login).toLowerCase() : 'name:' + String(r.name || '').trim().toLowerCase();
  }

  // For each poll slot, the responses that are free then and those that marked it as
  // impossible: { slots, free: { ms: [response] }, busy: { ms: [response] } }.
  // A response that marked neither is simply undecided about that slot.
  function tally(poll, responses) {
    var slots = pollSlots(poll);
    var free = {}, busy = {};
    slots.forEach(function (t) { free[t] = []; busy[t] = []; });
    (responses || []).forEach(function (r) {
      var mine = slotsIn(parseIntervals(r.slots), slots);
      mine.forEach(function (t) { free[t].push(r); });
      slotsIn(parseIntervals(r.busy), slots).forEach(function (t) { if (mine.indexOf(t) === -1) busy[t].push(r); });
    });
    return { slots: slots, free: free, busy: busy };
  }

  // Possible start times for a meeting of the poll's duration, best first: those that the
  // most people can attend from start to end, then those that the fewest people ruled out,
  // then the earliest. Each is { start, end, people, blocked, missing }: who is free
  // throughout, who marked part of it as impossible, and everyone else who is not free
  // (blocked included). Times nobody can make are left out.
  function bestStarts(poll, responses) {
    var t = tally(poll, responses);
    var need = Math.max(1, Math.ceil((poll.duration || STEP) / STEP));
    var out = [];
    t.slots.forEach(function (start) {
      var people = null;
      var blocked = [];
      for (var k = 0; k < need; k++) {
        var here = t.free[start + k * STEP_MS];
        if (!here) return; // runs past the window, or across a gap between days
        people = people == null ? here.slice() : people.filter(function (r) { return here.indexOf(r) !== -1; });
        t.busy[start + k * STEP_MS].forEach(function (r) { if (blocked.indexOf(r) === -1) blocked.push(r); });
      }
      if (!people.length) return;
      out.push({
        start: start,
        end: start + need * STEP_MS,
        people: people,
        blocked: blocked,
        missing: (responses || []).filter(function (r) { return people.indexOf(r) === -1; }),
      });
    });
    out.sort(function (a, b) {
      return (b.people.length - a.people.length) || (a.blocked.length - b.blocked.length) || (a.start - b.start);
    });
    return out;
  }

  // "Remap paper sync!" -> "remap-paper-sync"
  function slugify(title) {
    var s = String(title || '').normalize('NFKD').replace(/[̀-ͯ]/g, '').toLowerCase()
      .replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 48).replace(/-+$/g, '');
    return s || 'poll';
  }
  function validId(id) { return typeof id === 'string' && /^[a-z0-9][a-z0-9-]{0,63}$/.test(id); }

  function isClosed(poll, now) {
    var t = Date.parse(poll.closes_at || '');
    return !isNaN(t) && now >= t;
  }

  // Display helpers shared by the two pages.
  // 570 -> "9:30 am"; 0 and 1440 -> "12:00 am".
  function clock(minutes) {
    var m = ((minutes % 1440) + 1440) % 1440;
    var h = Math.floor(m / 60);
    return ((h + 11) % 12 + 1) + ':' + pad(m % 60) + (h < 12 ? ' am' : ' pm');
  }
  var DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
  var MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  // "2027-01-11" -> { weekday: "Mon", day: "Jan 11" }
  function dateParts(date) {
    var m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(date);
    var d = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3]));
    return { weekday: DAYS[d.getUTCDay()], day: MONTHS[d.getUTCMonth()] + ' ' + d.getUTCDate() };
  }
  function dateLabel(date) { var p = dateParts(date); return p.weekday + ', ' + p.day; }
  // "America/New_York" -> "America/New York (UTC-05:00)" at the instant `ms`.
  function zoneLabel(tz, ms) {
    var l = local(ms, tz);
    var m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(l.date);
    var off = Math.round((Date.UTC(+m[1], +m[2] - 1, +m[3]) + l.minutes * 60000 - Math.floor(ms / 60000) * 60000) / 60000);
    var abs = Math.abs(off);
    return tz.replace(/_/g, ' ') + ' (UTC' + (off < 0 ? '-' : '+') + pad(Math.floor(abs / 60)) + ':' + pad(abs % 60) + ')';
  }
  // The reader's own time zone, and the list to choose from (with `extra` zones included).
  function browserZone() {
    try { return Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'; } catch (e) { return 'UTC'; }
  }
  function zones(extra) {
    var list = [];
    try { list = Intl.supportedValuesOf('timeZone').slice(); } catch (e) {
      list = ['America/Los_Angeles', 'America/Denver', 'America/Chicago', 'America/New_York', 'America/Sao_Paulo',
        'Europe/London', 'Europe/Paris', 'Europe/Berlin', 'Europe/Athens', 'Asia/Dubai', 'Asia/Kolkata',
        'Asia/Shanghai', 'Asia/Seoul', 'Asia/Tokyo', 'Australia/Sydney', 'Pacific/Auckland'];
    }
    (extra || []).concat(['UTC']).forEach(function (z) { if (validZone(z) && list.indexOf(z) === -1) list.push(z); });
    return list.sort();
  }

  return {
    clock: clock, dateParts: dateParts, dateLabel: dateLabel, zoneLabel: zoneLabel, browserZone: browserZone, zones: zones,
    STEP: STEP, STEP_MS: STEP_MS, MAX_DATES: MAX_DATES,
    validZone: validZone, validDate: validDate, validId: validId, parseTime: parseTime, hhmm: hhmm,
    local: local, wallToUtc: wallToUtc, pollSlots: pollSlots, iso: iso,
    toIntervals: toIntervals, parseIntervals: parseIntervals, slotsIn: slotsIn,
    responseKey: responseKey, tally: tally, bestStarts: bestStarts, slugify: slugify, isClosed: isClosed,
  };
});
