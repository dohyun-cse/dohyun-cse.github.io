// A searchable time-zone picker for the meeting poll pages (poll/). enhance(select) hides a
// <select> of time zones and puts a text box with a filtered list in its place. The select
// stays the source of truth: picking a zone sets its value and fires its "change" event, so
// the page scripts keep reading the select. Typing matches the zone's name ("seoul"), its
// offset ("utc+9", "+09:00"), and its English names ("eastern", "EST", "korean").
(function () {
  'use strict';
  var MAX = 60; // rows drawn at once; typing narrows the list
  var count = 0;
  var names = {}; // zone -> its long and short names, lower case

  function norm(s) { return String(s || '').toLowerCase().replace(/[_/]+/g, ' ').replace(/\s+/g, ' ').trim(); }
  function zoneNames(tz) {
    if (names[tz] != null) return names[tz];
    var out = [];
    var now = new Date();
    // Both halves of the year, so "EDT" and "EST" each find New York.
    [now, new Date(now.getTime() + 182 * 86400000)].forEach(function (d) {
      ['long', 'short', 'longGeneric'].forEach(function (style) {
        try {
          var part = new Intl.DateTimeFormat('en-US', { timeZone: tz, timeZoneName: style }).formatToParts(d)
            .filter(function (p) { return p.type === 'timeZoneName'; })[0];
          if (part) out.push(part.value);
        } catch (e) { /* an older browser without this style */ }
      });
    });
    names[tz] = norm(out.join(' '));
    return names[tz];
  }

  function enhance(select) {
    if (!select || select.dataset.zonePicker) return;
    select.dataset.zonePicker = '1';
    var n = ++count;
    var wrap = document.createElement('div');
    wrap.className = 'zpick';
    var input = document.createElement('input');
    input.type = 'text';
    input.id = select.id + '-search';
    input.autocomplete = 'off';
    input.spellcheck = false;
    input.setAttribute('role', 'combobox');
    input.setAttribute('aria-autocomplete', 'list');
    input.setAttribute('aria-expanded', 'false');
    input.setAttribute('aria-controls', 'zpick-list-' + n);
    input.placeholder = 'Search a city, region, or UTC offset';
    var list = document.createElement('ul');
    list.id = 'zpick-list-' + n;
    list.className = 'zpick-list';
    list.setAttribute('role', 'listbox');
    list.hidden = true;
    select.parentNode.insertBefore(wrap, select);
    wrap.append(input, list, select);
    select.hidden = true;
    var label = select.id && document.querySelector('label[for="' + select.id + '"]');
    if (label) label.htmlFor = input.id;

    var shown = []; // the options in the list
    var active = -1;

    function current() { return select.options[select.selectedIndex] || null; }
    function showValue() {
      var o = current();
      input.value = o ? o.textContent : '';
    }
    // A query word matches a text when some word of the text starts with it, so "est"
    // finds EST but not "West". Zones whose own name or offset matches come first, then
    // those whose English names contain the query as a phrase, then the rest.
    function offsets(label) {
      var m = /UTC([+-])(\d{2}):(\d{2})/.exec(label);
      if (!m) return '';
      var h = String(Number(m[2]));
      var forms = [m[1] + m[2] + ':' + m[3], m[1] + h + ':' + m[3]];
      if (m[3] === '00') forms.push(m[1] + m[2], m[1] + h);
      return forms.map(function (f) { return f + ' utc' + f + ' gmt' + f; }).join(' ') + ' utc gmt';
    }
    function starts(text, words) {
      var parts = text.split(' ');
      return words.every(function (w) { return parts.some(function (x) { return x.indexOf(w) === 0; }); });
    }
    function matches(query) {
      var words = norm(query).split(' ').filter(Boolean);
      var all = Array.prototype.slice.call(select.options);
      if (!words.length) return all;
      var phrase = ' ' + words.join(' ');
      var tiers = [[], [], []];
      all.forEach(function (o) {
        var own = norm(o.value) + ' ' + offsets(o.textContent);
        if (starts(own, words)) { tiers[0].push(o); return; }
        var alias = zoneNames(o.value);
        if ((' ' + alias).indexOf(phrase) !== -1) tiers[1].push(o);
        else if (starts(own + ' ' + alias, words)) tiers[2].push(o);
      });
      return tiers[0].concat(tiers[1], tiers[2]);
    }
    function setActive(i) {
      active = i;
      Array.prototype.forEach.call(list.children, function (li, k) {
        var on = k === i && li.getAttribute('role') === 'option';
        li.classList.toggle('active', on);
        li.setAttribute('aria-selected', on ? 'true' : 'false');
        if (on) {
          input.setAttribute('aria-activedescendant', li.id);
          li.scrollIntoView({ block: 'nearest' });
        }
      });
      if (i < 0) input.removeAttribute('aria-activedescendant');
    }
    function draw(query) {
      var found = matches(query);
      shown = found.slice(0, MAX);
      list.textContent = '';
      shown.forEach(function (o, k) {
        var li = document.createElement('li');
        li.id = 'zpick-' + n + '-' + k;
        li.setAttribute('role', 'option');
        li.textContent = o.textContent;
        if (o.value === select.value) li.classList.add('chosen');
        list.append(li);
      });
      if (!found.length || found.length > MAX) {
        var note = document.createElement('li');
        note.className = 'zpick-note';
        note.textContent = found.length ? (found.length - MAX) + ' more: type to narrow the list' : 'No time zone matches. Try a large city nearby, or an offset such as UTC+9.';
        list.append(note);
      }
      var at = query ? 0 : shown.map(function (o) { return o.value; }).indexOf(select.value);
      setActive(shown.length ? Math.max(at, 0) : -1);
    }
    function open(query) {
      list.hidden = false;
      input.setAttribute('aria-expanded', 'true');
      draw(query);
    }
    function close() {
      list.hidden = true;
      input.setAttribute('aria-expanded', 'false');
      input.removeAttribute('aria-activedescendant');
      showValue();
    }
    function pick(o) {
      if (!o) return;
      var changed = select.value !== o.value;
      select.value = o.value;
      close();
      if (changed) select.dispatchEvent(new Event('change', { bubbles: true }));
    }

    input.addEventListener('focus', function () { input.select(); open(''); });
    input.addEventListener('click', function () { if (list.hidden) open(''); });
    input.addEventListener('input', function () { open(input.value); });
    input.addEventListener('blur', close);
    // Also close on a press anywhere else, in case the text box never reports losing focus.
    document.addEventListener('pointerdown', function (e) { if (!list.hidden && !wrap.contains(e.target)) close(); });
    input.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        if (list.hidden) { open(''); return; }
        if (shown.length) setActive((active + (e.key === 'ArrowDown' ? 1 : -1) + shown.length) % shown.length);
      } else if (e.key === 'Enter') {
        if (list.hidden) return;
        e.preventDefault();
        pick(shown[active]);
      } else if (e.key === 'Escape') {
        if (!list.hidden) { e.preventDefault(); close(); }
      }
    });
    // mousedown, not click: the text box must not lose focus (and close the list) first.
    list.addEventListener('mousedown', function (e) {
      e.preventDefault();
      var li = e.target.closest ? e.target.closest('li[role="option"]') : null;
      if (li) pick(shown[Array.prototype.indexOf.call(list.children, li)]);
    });
    // The page may rebuild the options or set the value; keep the text box in step.
    new MutationObserver(function () { if (list.hidden) showValue(); }).observe(select, { childList: true });
    select.addEventListener('change', function () { if (list.hidden) showValue(); });
    showValue();
  }

  window.PollZones = { enhance: enhance };
})();
