// Meeting polls (poll/): the logic behind the "Poll:" and "Availability:" issue forms.
// A poll is one file, poll/data/<id>.json, holding its definition and everyone's answer;
// poll/data/config.json says who may create one. There is no list of polls: a poll is
// reached only through its link, whose id ends in random characters. applyPoll() is pure; loadStore() and saveStore() do the file I/O.
'use strict';

const fs = require('fs');
const crypto = require('crypto');
const path = require('path');
const Core = require('../assets/poll-core.js');

const POLL_TEMPLATES = ['poll', 'availability'];
const DIR = path.join('poll', 'data');
// GitHub's author_association values that count as belonging to the repository.
const MEMBERS = ['OWNER', 'MEMBER', 'COLLABORATOR'];
const MAX_POLLS = 200;

function line(value, max) {
  const v = String(value == null ? '' : value).replace(/\s+/g, ' ').trim();
  return v ? v.slice(0, max) : null;
}
function yes(value, fallback) {
  const v = String(value == null ? '' : value).trim().toLowerCase();
  if (/^(yes|y|true|on|1)$/.test(v)) return true;
  if (/^(no|n|false|off|0)$/.test(v)) return false;
  return fallback;
}

// The definition of a new poll from the fields of the "Poll:" form, or { error }.
function readPoll(fields) {
  const title = line(fields.meeting_title, 120);
  if (!title) return { error: 'Please give the meeting a title.' };

  const duration = Number(String(fields.duration || '').replace(/[^0-9.]/g, ''));
  if (!Number.isInteger(duration) || duration < Core.STEP || duration > 480 || duration % Core.STEP) {
    return { error: `The duration must be a multiple of ${Core.STEP} minutes, up to 8 hours (for example 60).` };
  }

  const timezone = line(fields.timezone, 64) || 'America/New_York';
  if (!Core.validZone(timezone)) {
    return { error: `"${timezone}" is not a time zone I know. Use an IANA name such as America/New_York or Europe/Berlin.` };
  }

  const w = /^\s*(\d{1,2}:\d{2})\s*(?:-|–|to)\s*(\d{1,2}:\d{2})\s*$/.exec(fields.window || '09:00-18:00');
  const start = w && Core.parseTime(w[1]);
  const end = w && Core.parseTime(w[2]);
  if (start == null || end == null || start % Core.STEP || end % Core.STEP || end - start < duration) {
    return { error: 'The time window must look like 09:00-18:00, on the hour or half hour, and be at least as long as the meeting.' };
  }

  const dates = [...new Set(String(fields.dates || '').split(/[\s,;]+/).filter(Boolean))].sort();
  if (!dates.length) return { error: 'Please add at least one candidate date.' };
  const bad = dates.find((d) => !Core.validDate(d));
  if (bad) return { error: `"${bad}" is not a date. Write each candidate date as YYYY-MM-DD.` };
  if (dates.length > Core.MAX_DATES) return { error: `A poll can offer at most ${Core.MAX_DATES} dates.` };

  let closes_at = null;
  let respond_by = null;
  if (line(fields.respond_by, 40)) {
    respond_by = line(fields.respond_by, 40);
    if (!Core.validDate(respond_by)) return { error: 'Write the "Respond by" date as YYYY-MM-DD, or leave it empty.' };
    // Answers are taken until the end of that day in the poll's time zone.
    closes_at = new Date(Core.wallToUtc(respond_by, 1440, timezone)).toISOString();
  }

  return {
    poll: {
      title,
      topic: line(fields.topic, 600),
      duration,
      timezone,
      window: { start: Core.hhmm(start), end: Core.hhmm(end) },
      dates,
      respond_by,
      closes_at,
      show_others: yes(fields.show_others, true),
    },
  };
}

function pollUrl(page, id) { return `${page}?id=${id}`; }

// Hidden in the comment that asks the organizer about a late answer, so it is asked once.
const PENDING_MARK = '<!-- poll: late answer awaiting the organizer -->';

// What has been decided about an answer sent after the poll closed, from the comments on
// its issue ({ login, association, body, bot }, oldest first). The organizer and members
// of the repository decide, with `/accept` or `/decline` at the start of a comment; the
// latest such comment counts. The organizer's own late answer needs no approval.
// Returns { accept, decline, by, notified }.
function lateDecision(poll, login, comments) {
  const organizer = String(poll.created_by || '').toLowerCase();
  if (organizer && String(login).toLowerCase() === organizer) return { accept: true, by: login };
  const out = { accept: false, decline: false, by: null, notified: false };
  for (const c of comments || []) {
    const body = String(c.body || '');
    if (c.bot) {
      if (body.includes(PENDING_MARK)) out.notified = true;
      continue;
    }
    const who = String(c.login || '').toLowerCase();
    if (!who || !((organizer && who === organizer) || MEMBERS.includes(c.association))) continue;
    const m = /^\s*\/?(accept|approve|decline|reject)\b/i.exec(body);
    if (!m) continue;
    const yes = /^(accept|approve)$/i.test(m[1]);
    out.accept = yes;
    out.decline = !yes;
    out.by = c.login;
  }
  return out;
}

// Applies one issue to the store { config, polls: { id: poll } } without mutating it.
// Returns { ok, message, store, changed: id | null }.
function applyPoll(store, req) {
  const { template, fields = {}, login, number, created_at, association } = req;
  const now = req.now == null ? Date.now() : typeof req.now === 'string' ? Date.parse(req.now) : +req.now;
  const page = req.pageUrl || 'https://dohyun-cse.github.io/poll/';
  const stamp = created_at || new Date(now).toISOString();
  const fail = (message) => ({ ok: false, message, store, changed: null });
  if (!login) return fail('Could not determine your GitHub login.');

  if (template === 'poll') {
    const who = (store.config && store.config.creators) || 'anyone';
    if (who === 'members' && !MEMBERS.includes(association)) {
      return fail('Only members of this repository can create a poll.');
    }
    if (Object.keys(store.polls).length >= MAX_POLLS) return fail('There are too many polls; some need to be archived first.');
    const read = readPoll(fields);
    if (read.error) return fail(`${read.error} Start again from the form: ${page}new.html`);
    if (read.poll.closes_at && Date.parse(read.poll.closes_at) <= now) return fail('The "Respond by" date has already passed.');

    // The id is the poll's address. The random ending keeps it from being guessed from
    // the title; req.suffix (for tests) replaces it.
    const suffix = req.suffix != null ? req.suffix : crypto.randomBytes(4).toString('hex');
    const base = Core.slugify(read.poll.title).slice(0, 40).replace(/-+$/, '') + (suffix ? `-${suffix}` : '');
    let id = base;
    for (let i = 2; store.polls[id]; i += 1) id = `${base}-${i}`;
    const poll = { id, ...read.poll, created_by: login, issue: number, created_at: stamp, responses: [] };
    return {
      ok: true,
      message: `📅 Your poll is ready. Share this link and mark your own availability there: ${pollUrl(page, id)}`,
      store: { ...store, polls: { ...store.polls, [id]: poll } },
      changed: id,
    };
  }

  if (template !== 'availability') return fail('This issue is not from one of the poll forms, so nothing was recorded.');

  const id = String(fields.poll || '').trim().toLowerCase();
  const current = Core.validId(id) ? store.polls[id] : null;
  if (!current) return fail(`Could not find that poll. Start from the poll's page so the form is filled in for you: ${page}`);
  const url = pollUrl(page, id);
  // After the "Respond by" date an answer is no longer recorded by itself: it waits, with
  // its issue left open, until the organizer accepts or declines it in a comment.
  const late = Core.isClosed(current, now) ? lateDecision(current, login, req.comments) : { accept: true };
  if (late.decline) {
    return fail(`@${late.by} declined this late answer for "${current.title}", so nothing was recorded.`);
  }
  const hold = (what) => ({
    ok: false,
    pending: true,
    // Said once: later runs find the marker in the comments and stay quiet.
    message: late.notified ? null : `${PENDING_MARK}\n⏳ "${current.title}" stopped taking answers on ${current.respond_by}, so this ${what} is waiting for the organizer.\n\n` +
      `${current.created_by ? '@' + current.created_by : 'Organizer'}: @${login} sent a late ${what} for your poll (${url}). ` +
      'Reply to this issue with `/accept` to record it or `/decline` to turn it down.',
    store,
    changed: null,
  });
  const by = late.by ? ` (late; accepted by @${late.by})` : '';

  const poll = { ...current, responses: current.responses.map((r) => ({ ...r })) };
  const i = poll.responses.findIndex((r) => r.login && r.login.toLowerCase() === login.toLowerCase());
  const text = String(fields.availability || '').trim();

  if (/^remove$/i.test(text)) {
    if (i === -1) return fail(`No answer by @${login} was found for "${poll.title}".`);
    if (!late.accept) return hold('removal');
    poll.responses.splice(i, 1);
    return { ok: true, message: `🗑️ Removed your answer for "${poll.title}"${by}: ${url}`, store: { ...store, polls: { ...store.polls, [id]: poll } }, changed: id };
  }

  const name = line(fields.name, 80);
  if (!name) return fail('Please fill in your name.');
  const offered = Core.pollSlots(poll);
  const slots = Core.slotsIn(Core.parseIntervals(text), offered);
  // Times marked as impossible, as opposed to merely not marked; a time marked both ways counts as free.
  const busy = Core.slotsIn(Core.parseIntervals(fields.unavailable), offered).filter((t) => !slots.includes(t));
  // "none" records that no offered time works, which the organizer needs to know too.
  if (!slots.length && !busy.length && !/^none$/i.test(text)) {
    return fail(`No times were marked. Mark when you are available on the grid, then press Submit: ${url}`);
  }
  if (!late.accept) return hold('answer');
  const entry = {
    login,
    name,
    slots: Core.toIntervals(slots),
    busy: Core.toIntervals(busy),
    note: line(fields.note, 300),
    issue: number,
    ...(i === -1 ? { created_at: stamp } : { created_at: poll.responses[i].created_at, updated_at: stamp }),
  };
  if (i === -1) poll.responses.push(entry); else poll.responses[i] = entry;
  const hours = slots.length * Core.STEP / 60;
  return {
    ok: true,
    message: `✅ ${i === -1 ? 'Recorded' : 'Updated'} your availability for "${poll.title}" (${slots.length ? `${hours} ${hours === 1 ? 'hour' : 'hours'} available` : 'no time marked as available'}${busy.length ? `, ${busy.length * Core.STEP / 60} unavailable` : ''})${by}. The page will update shortly: ${url}`,
    store: { ...store, polls: { ...store.polls, [id]: poll } },
    changed: id,
  };
}

function loadStore(root) {
  const dir = path.join(root, DIR);
  const store = { config: { creators: 'anyone' }, polls: {} };
  if (!fs.existsSync(dir)) return store;
  for (const f of fs.readdirSync(dir)) {
    if (!f.endsWith('.json')) continue;
    const data = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
    if (f === 'config.json') store.config = data;
    else if (Core.validId(data.id) && f === `${data.id}.json`) store.polls[data.id] = data;
  }
  return store;
}

function saveStore(root, store, ids) {
  const dir = path.join(root, DIR);
  fs.mkdirSync(dir, { recursive: true });
  for (const id of ids) {
    if (!Core.validId(id)) continue;
    fs.writeFileSync(path.join(dir, `${id}.json`), JSON.stringify(store.polls[id], null, 2) + '\n');
  }
}

module.exports = { POLL_TEMPLATES, PENDING_MARK, lateDecision, applyPoll, readPoll, loadStore, saveStore, DIR };
