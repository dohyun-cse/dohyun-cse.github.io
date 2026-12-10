// Tests for the meeting polls: node poll/scripts/test.js
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const { parseBody, templateFor, processIssues, siteUrl } = require('./process.js');

const PollCore = require('../assets/poll-core.js');
const Polls = require('./polls.js');

function pollBody(o) {
  const f = { title: 'Remap paper sync', topic: 'Section 5', duration: '60', dates: '2027-01-12\n2027-01-11', window: '09:00-18:00', timezone: 'America/New_York', respond_by: '', show_others: 'yes', ...o };
  const v = (x) => (x === '' || x == null ? '_No response_' : x);
  return [
    `### Meeting title\n\n${v(f.title)}`, `### Topic\n\n${v(f.topic)}`, `### Duration (minutes)\n\n${v(f.duration)}`,
    `### Candidate dates\n\n${v(f.dates)}`, `### Time window\n\n${v(f.window)}`, `### Time zone\n\n${v(f.timezone)}`,
    `### Respond by\n\n${v(f.respond_by)}`, `### Show everyone's availability\n\n${v(f.show_others)}`,
  ].join('\n\n');
}
function availBody(poll, name, availability, note, unavailable) {
  return `### Poll\n\n${poll}\n\n### Your name\n\n${name}\n\n### Availability\n\n${availability}\n\n### Not available\n\n${unavailable || '_No response_'}\n\n### Note\n\n${note || '_No response_'}`;
}
let pollN = 900;
function pollReq(template, body, login, extra) {
  return { template, fields: parseBody(body), login, number: pollN++, created_at: '2027-01-04T15:00:00Z', now: '2027-01-04T15:00:00Z', pageUrl: 'https://x.test/poll/', suffix: '', ...extra };
}
const emptyStore = () => ({ config: { creators: 'anyone' }, polls: {} });
function newPoll(o, extra) {
  const r = Polls.applyPoll(emptyStore(), pollReq('poll', pollBody(o), 'org', extra));
  assert.ok(r.ok, r.message);
  return r.store;
}

test('poll core: wall time to UTC follows the zone, also across daylight saving', () => {
  const at = (d, m, tz) => new Date(PollCore.wallToUtc(d, m, tz)).toISOString();
  assert.equal(at('2027-01-11', 540, 'America/New_York'), '2027-01-11T14:00:00.000Z');
  assert.equal(at('2027-07-12', 540, 'America/New_York'), '2027-07-12T13:00:00.000Z');
  assert.equal(at('2027-01-11', 540, 'Asia/Seoul'), '2027-01-11T00:00:00.000Z');
  assert.equal(at('2027-01-11', 1440, 'Europe/Berlin'), '2027-01-11T23:00:00.000Z');
  assert.equal(at('2027-01-11', 615, 'Asia/Kathmandu'), '2027-01-11T04:30:00.000Z');
  assert.deepEqual(PollCore.local(Date.parse('2027-01-11T14:00:00Z'), 'Asia/Seoul'), { date: '2027-01-11', minutes: 1380, weekday: 'Mon' });
  assert.deepEqual(PollCore.local(Date.parse('2027-01-11T05:00:00Z'), 'America/New_York'), { date: '2027-01-11', minutes: 0, weekday: 'Mon' });
  assert.equal(PollCore.validZone('Mars/Olympus'), false);
  assert.equal(PollCore.zoneLabel('Asia/Kolkata', Date.parse('2027-01-11T00:00:00Z')), 'Asia/Kolkata (UTC+05:30)');
  assert.equal(PollCore.zoneLabel('America/New_York', Date.parse('2027-01-11T00:00:00Z')), 'America/New York (UTC-05:00)');
  assert.deepEqual([PollCore.clock(0), PollCore.clock(570), PollCore.clock(720), PollCore.clock(1050)], ['12:00 am', '9:30 am', '12:00 pm', '5:30 pm']);
});

test('poll core: slots, intervals with gaps, and the best meeting times', () => {
  const poll = { timezone: 'America/New_York', window: { start: '09:00', end: '12:00' }, dates: ['2027-01-11', '2027-01-12'], duration: 60 };
  const slots = PollCore.pollSlots(poll);
  assert.equal(slots.length, 12);
  assert.equal(PollCore.iso(slots[0]), '2027-01-11T14:00Z');
  assert.equal(PollCore.iso(slots[11]), '2027-01-12T16:30Z');
  // Two separate stretches on one day stay two intervals, and round-trip.
  const marked = [slots[0], slots[1], slots[4], slots[5], slots[6]];
  const text = PollCore.toIntervals(marked);
  assert.deepEqual(text, ['2027-01-11T14:00Z/2027-01-11T15:00Z', '2027-01-11T16:00Z/2027-01-11T17:00Z', '2027-01-12T14:00Z/2027-01-12T14:30Z']);
  assert.deepEqual(PollCore.slotsIn(PollCore.parseIntervals(text.join('\n')), slots), marked);
  // An interval reaching past the window only counts the poll's own slots.
  assert.equal(PollCore.slotsIn(PollCore.parseIntervals('2027-01-11T00:00Z/2027-01-12T00:00Z'), slots).length, 6);
  assert.deepEqual(PollCore.parseIntervals('nonsense 2027-01-11T15:00Z/2027-01-11T14:00Z'), []);

  const a = { name: 'A', login: 'a', slots: ['2027-01-11T14:00Z/2027-01-11T16:00Z'] };
  const b = { name: 'B', login: 'b', slots: ['2027-01-11T15:00Z/2027-01-11T17:00Z', '2027-01-12T14:00Z/2027-01-12T15:00Z'] };
  const best = PollCore.bestStarts(poll, [a, b]);
  assert.equal(PollCore.iso(best[0].start), '2027-01-11T15:00Z');
  assert.deepEqual(best[0].people, [a, b]);
  assert.deepEqual(best[0].missing, []);
  assert.equal(best[1].people.length, 1);
  // A meeting never runs from the end of one day into the start of the next.
  assert.ok(best.every((x) => PollCore.iso(x.start) !== '2027-01-11T16:30Z'));
  assert.deepEqual([PollCore.slugify('Remap paper: sync!'), PollCore.slugify('Été à 北京'), PollCore.slugify('!!')], ['remap-paper-sync', 'ete-a', 'poll']);
});

test('poll: creating one validates the form, sorts the dates, and gives the link', () => {
  let r = Polls.applyPoll(emptyStore(), pollReq('poll', pollBody({ respond_by: '2027-01-08' }), 'org'));
  assert.ok(r.ok, r.message);
  assert.match(r.message, /https:\/\/x\.test\/poll\/\?id=remap-paper-sync/);
  assert.equal(r.changed, 'remap-paper-sync');
  const p = r.store.polls['remap-paper-sync'];
  assert.deepEqual([p.title, p.topic, p.duration, p.timezone, p.show_others, p.created_by], ['Remap paper sync', 'Section 5', 60, 'America/New_York', true, 'org']);
  assert.deepEqual(p.dates, ['2027-01-11', '2027-01-12']);
  assert.deepEqual(p.window, { start: '09:00', end: '18:00' });
  assert.equal(p.closes_at, '2027-01-09T05:00:00.000Z', 'answers until the end of the day in the poll zone');
  assert.deepEqual(p.responses, []);
  // By default the id ends in random characters, so the link cannot be guessed from the title.
  const a = Polls.applyPoll(emptyStore(), { ...pollReq('poll', pollBody(), 'org'), suffix: undefined });
  const b = Polls.applyPoll(emptyStore(), { ...pollReq('poll', pollBody(), 'org'), suffix: undefined });
  assert.match(a.changed, /^remap-paper-sync-[0-9a-f]{8}$/);
  assert.notEqual(a.changed, b.changed);
  // A second poll with the same title gets its own id.
  r = Polls.applyPoll(r.store, pollReq('poll', pollBody({ show_others: 'no' }), 'org'));
  assert.equal(r.changed, 'remap-paper-sync-2');
  assert.equal(r.store.polls['remap-paper-sync-2'].show_others, false);

  for (const [o, re] of [
    [{ title: '  ' }, /title/], [{ duration: '45' }, /multiple of 30/], [{ duration: 'abc' }, /multiple of 30/],
    [{ dates: '' }, /at least one/], [{ dates: '2027-02-30' }, /not a date/], [{ dates: '../../x' }, /not a date/],
    [{ window: '9-6' }, /time window/], [{ window: '09:15-18:00' }, /time window/], [{ window: '17:30-18:00' }, /time window/],
    [{ timezone: 'EST5' }, /not a time zone/], [{ respond_by: 'soon' }, /YYYY-MM-DD/], [{ respond_by: '2027-01-01' }, /already passed/],
  ]) {
    r = Polls.applyPoll(emptyStore(), pollReq('poll', pollBody(o), 'org'));
    assert.equal(r.ok, false, JSON.stringify(o));
    assert.match(r.message, re);
  }
});

test('poll: creation can be limited to members of the repository', () => {
  const store = { config: { creators: 'members' }, polls: {} };
  let r = Polls.applyPoll(store, pollReq('poll', pollBody(), 'guest', { association: 'NONE' }));
  assert.equal(r.ok, false);
  assert.match(r.message, /Only members/);
  r = Polls.applyPoll(store, pollReq('poll', pollBody(), 'org', { association: 'MEMBER' }));
  assert.ok(r.ok, r.message);
  // Anyone can still answer.
  r = Polls.applyPoll(r.store, pollReq('availability', availBody('remap-paper-sync', 'Guest', '2027-01-11T14:00Z/2027-01-11T15:00Z'), 'guest', { association: 'NONE' }));
  assert.ok(r.ok, r.message);
});

test('availability: one answer per login, replaced on resubmit; none, remove, and the deadline', () => {
  let store = newPoll({ respond_by: '2027-01-08' });
  let r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', ' Ada  Lovelace ', '2027-01-11T14:00Z/2027-01-11T16:00Z\n2027-01-11T19:00Z/2027-01-11T20:30Z', 'Late on Monday'), 'ada'));
  assert.ok(r.ok, r.message);
  assert.match(r.message, /Recorded.*3\.5 hours available\)/);
  store = r.store;
  let a = store.polls['remap-paper-sync'].responses[0];
  assert.deepEqual([a.login, a.name, a.note, a.busy], ['ada', 'Ada Lovelace', 'Late on Monday', []]);
  assert.deepEqual(a.slots, ['2027-01-11T14:00Z/2027-01-11T16:00Z', '2027-01-11T19:00Z/2027-01-11T20:30Z']);

  r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', 'Ada', '2027-01-12T14:00Z/2027-01-12T15:00Z'), 'Ada', { created_at: '2027-01-05T10:00:00Z' }));
  assert.ok(r.ok, r.message);
  assert.match(r.message, /Updated/);
  store = r.store;
  assert.equal(store.polls['remap-paper-sync'].responses.length, 1);
  a = store.polls['remap-paper-sync'].responses[0];
  assert.deepEqual([a.slots, a.note, a.created_at, a.updated_at], [['2027-01-12T14:00Z/2027-01-12T15:00Z'], null, '2027-01-04T15:00:00Z', '2027-01-05T10:00:00Z']);

  // Times outside the poll are dropped; an answer with nothing left is refused unless it says "none".
  r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', 'Emmy', '2027-03-01T14:00Z/2027-03-01T15:00Z'), 'emmy'));
  assert.equal(r.ok, false);
  assert.match(r.message, /No times were marked/);
  r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', 'Emmy', 'none'), 'emmy'));
  assert.ok(r.ok, r.message);
  assert.match(r.message, /no time marked as available/);
  store = r.store;
  assert.deepEqual(store.polls['remap-paper-sync'].responses[1].slots, []);

  r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', '-', 'remove'), 'carl'));
  assert.equal(r.ok, false);
  r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', '-', 'remove'), 'emmy'));
  assert.ok(r.ok, r.message);
  assert.deepEqual(r.store.polls['remap-paper-sync'].responses.map((x) => x.login), ['Ada']);

  r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', ' ', 'none'), 'carl'));
  assert.match(r.message, /your name/);
  r = Polls.applyPoll(store, pollReq('availability', availBody('../config', 'Carl', 'none'), 'carl'));
  assert.match(r.message, /Could not find that poll/);
});

test('availability after the deadline waits for the organizer to accept or decline it', () => {
  let store = newPoll({ respond_by: '2027-01-08' });
  const LATE = '2027-01-09T05:00:00Z';
  const send = (login, comments, availability) => Polls.applyPoll(store, pollReq('availability',
    availBody('remap-paper-sync', 'Carl', availability || '2027-01-11T14:00Z/2027-01-11T15:00Z'), login, { now: LATE, comments }));
  const bot = { login: 'github-actions[bot]', association: 'NONE', bot: true, body: `${Polls.PENDING_MARK}\n⏳ waiting` };

  // First run: nothing is recorded, and the organizer is asked once, by name.
  let r = send('carl', []);
  assert.deepEqual([r.ok, r.pending, r.changed], [false, true, null]);
  assert.match(r.message, /stopped taking answers on 2027-01-08/);
  assert.match(r.message, /@org: @carl sent a late answer/);
  assert.match(r.message, /`\/accept`.*`\/decline`/);
  assert.equal(r.store, store);
  // Later runs stay quiet while it waits; chatter and other people's verdicts change nothing.
  r = send('carl', [bot]);
  assert.deepEqual([r.pending, r.message], [true, null]);
  r = send('carl', [bot, { login: 'carl', association: 'NONE', body: '/accept' }, { login: 'org', association: 'NONE', body: 'I will look at this, then accept or not' }]);
  assert.deepEqual([r.pending, r.message], [true, null]);

  // The organizer accepts: recorded, and the message says who let it in.
  r = send('carl', [bot, { login: 'Org', association: 'NONE', body: ' /accept thanks' }]);
  assert.ok(r.ok, r.message);
  assert.match(r.message, /Recorded.*\(late; accepted by @Org\)/);
  assert.equal(r.store.polls['remap-paper-sync'].responses[0].login, 'carl');
  // A member of the repository can decide too; the latest verdict counts.
  r = send('carl', [bot, { login: 'org', association: 'NONE', body: '/decline' }, { login: 'brendan', association: 'OWNER', body: 'approve' }]);
  assert.ok(r.ok, r.message);
  r = send('carl', [bot, { login: 'brendan', association: 'OWNER', body: '/accept' }, { login: 'org', association: 'NONE', body: '/decline' }]);
  assert.deepEqual([r.ok, !!r.pending], [false, false]);
  assert.match(r.message, /@org declined this late answer/);

  // An answer that would be refused anyway is refused at once, not put to the organizer.
  r = send('carl', [], '2027-03-01T14:00Z/2027-03-01T15:00Z');
  assert.deepEqual([r.ok, !!r.pending], [false, false]);
  assert.match(r.message, /No times were marked/);
  // The organizer's own late answer needs no approval; a late removal does.
  r = send('org', []);
  assert.ok(r.ok, r.message);
  store = r.store;
  r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', '-', 'remove'), 'emmy', { now: LATE }));
  assert.deepEqual([r.ok, !!r.pending], [false, false], 'nothing to remove');
  store = Polls.applyPoll(newPoll({ respond_by: '2027-01-08' }), pollReq('availability', availBody('remap-paper-sync', 'Emmy', 'none'), 'emmy')).store;
  r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', '-', 'remove'), 'emmy', { now: LATE }));
  assert.deepEqual([r.ok, r.pending], [false, true]);
  assert.match(r.message, /late removal/);

  // processIssues passes the comments through and reports the answer as waiting.
  const issue = { number: 7, created_at: '2027-01-09T06:00:00Z', title: 'Availability: Remap paper sync', user: { login: 'carl' }, labels: [], state: 'open',
    body: availBody('remap-paper-sync', 'Carl', '2027-01-11T14:00Z/2027-01-11T15:00Z') };
  const polls = { store: newPoll({ respond_by: '2027-01-08' }), changed: new Set() };
  let res = processIssues([issue], polls, 'https://x.test/', LATE);
  assert.deepEqual([res[0].ok, res[0].pending, polls.changed.size], [false, true, 0]);
  res = processIssues([{ ...issue, poll_comments: [bot, { login: 'org', association: 'NONE', body: '/accept' }] }], polls, 'https://x.test/', LATE);
  assert.deepEqual([res[0].ok, res[0].pending, [...polls.changed]], [true, false, ['remap-paper-sync']]);
});

test('availability: times marked as not available are kept apart from unmarked ones', () => {
  let store = newPoll();
  // Free 9-11 ET Monday; cannot do 10:30-13:00 ET Monday (the overlap counts as free) or anything in March.
  let r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', 'Ada', '2027-01-11T14:00Z/2027-01-11T16:00Z', null,
    '2027-01-11T15:30Z/2027-01-11T18:00Z\n2027-03-01T14:00Z/2027-03-01T15:00Z'), 'ada'));
  assert.ok(r.ok, r.message);
  assert.match(r.message, /2 hours available, 2 unavailable/);
  store = r.store;
  const a = store.polls['remap-paper-sync'].responses[0];
  assert.deepEqual([a.slots, a.busy], [['2027-01-11T14:00Z/2027-01-11T16:00Z'], ['2027-01-11T16:00Z/2027-01-11T18:00Z']]);
  // Only impossible times is a valid answer: everything else stays undecided.
  r = Polls.applyPoll(store, pollReq('availability', availBody('remap-paper-sync', 'Emmy', 'none', null, '2027-01-11T14:00Z/2027-01-11T15:00Z'), 'emmy'));
  assert.ok(r.ok, r.message);
  store = r.store;
  const e = store.polls['remap-paper-sync'].responses[1];
  assert.deepEqual([e.slots, e.busy], [[], ['2027-01-11T14:00Z/2027-01-11T15:00Z']]);

  const poll = store.polls['remap-paper-sync'];
  const t = PollCore.tally(poll, poll.responses);
  const at = (iso) => Date.parse(iso);
  assert.deepEqual([t.free[at('2027-01-11T14:00Z')], t.busy[at('2027-01-11T14:00Z')]], [[a], [e]]);
  assert.deepEqual([t.free[at('2027-01-11T16:00Z')], t.busy[at('2027-01-11T16:00Z')]], [[], [a]]);
  assert.deepEqual([t.free[at('2027-01-12T14:00Z')], t.busy[at('2027-01-12T14:00Z')]], [[], []]);
  // With equal numbers free, a start nobody ruled out beats one somebody did.
  const best = PollCore.bestStarts(poll, poll.responses);
  assert.deepEqual(best.map((b) => [PollCore.iso(b.start), b.people.length, b.blocked.length]),
    [['2027-01-11T15:00Z', 1, 0], ['2027-01-11T14:00Z', 1, 1], ['2027-01-11T14:30Z', 1, 1]]);
  assert.deepEqual(best[1].blocked, [e]);
});

test('poll forms: recognized by label or title; files round-trip', () => {
  assert.equal(templateFor({ title: 'Poll: Remap paper sync', labels: [] }), 'poll');
  assert.equal(templateFor({ title: 'Availability: Remap paper sync', labels: [] }), 'availability');
  assert.equal(templateFor({ title: 'x', labels: [{ name: 'availability' }] }), 'availability');
  const issue = (number, title, body, login) => ({ number, created_at: `2027-01-04T15:00:0${number}Z`, title, body, user: { login }, author_association: 'NONE', labels: [], state: 'open' });
  const polls = { store: emptyStore(), changed: new Set() };
  const results = processIssues([
    issue(2, 'Availability: Remap paper sync', availBody('remap-paper-sync', 'Ada', '2027-01-11T14:00Z/2027-01-11T15:00Z'), 'ada'),
    issue(1, 'Poll: Remap paper sync', pollBody(), 'org'),
  ], polls, 'https://x.test/', '2027-01-04T15:00:00Z', '');
  assert.deepEqual(results.map((r) => [r.issue.number, r.ok]), [[1, true], [2, true]]);
  assert.match(results[0].message, /https:\/\/x\.test\/poll\/\?id=remap-paper-sync/);
  assert.deepEqual([...polls.changed], ['remap-paper-sync']);

  const os = require('os');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'polls-'));
  Polls.saveStore(dir, polls.store, polls.changed);
  assert.deepEqual(fs.readdirSync(path.join(dir, 'poll', 'data')).sort(), ['remap-paper-sync.json']);
  const back = Polls.loadStore(dir);
  assert.deepEqual(back.polls, polls.store.polls);
  fs.rmSync(dir, { recursive: true });
  // The checked-in store loads: the config, and no stray files counted as polls.
  assert.equal(Polls.loadStore(path.join(__dirname, '..', '..')).config.creators, 'anyone');
  assert.equal(templateFor({ title: 'Pollen count', labels: [] }), null);
  assert.equal(siteUrl('dohyun-cse/dohyun-cse.github.io'), 'https://dohyun-cse.github.io/');
  assert.equal(siteUrl('Some-Org/public'), 'https://some-org.github.io/public/');
});
