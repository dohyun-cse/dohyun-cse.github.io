// Records meeting polls and answers from GitHub issues opened through the two issue forms
// (.github/ISSUE_TEMPLATE/poll.yml and availability.yml). Run by the Meeting poll workflow
// (.github/workflows/poll.yml). The rules are in polls.js; this file reads the issues,
// writes poll/data/, and comments on and closes each issue.
'use strict';

const fs = require('fs');
const path = require('path');
const Polls = require('./polls.js');

const ROOT = path.join(__dirname, '..', '..');

// Issue-form field labels mapped to field ids.
const FIELD_IDS = {
  'Meeting title': 'meeting_title',
  'Topic': 'topic',
  'Duration (minutes)': 'duration',
  'Candidate dates': 'dates',
  'Time window': 'window',
  'Time zone': 'timezone',
  'Respond by': 'respond_by',
  "Show everyone's availability": 'show_others',
  'Poll': 'poll',
  'Your name': 'name',
  'Availability': 'availability',
  'Not available': 'unavailable',
  'Note': 'note',
};
const TITLE_PREFIX = /^(poll|availability):/i;

// GitHub renders an issue form as "### <label>\n\n<value>" sections.
function parseBody(body) {
  const fields = {};
  const sections = String(body || '').replace(/\r\n?/g, '\n').split(/^### /m).slice(1);
  for (const section of sections) {
    const nl = section.indexOf('\n');
    const label = (nl === -1 ? section : section.slice(0, nl)).trim();
    let value = (nl === -1 ? '' : section.slice(nl + 1)).trim();
    if (value === '_No response_' || value === '') value = null;
    const id = FIELD_IDS[label] || label.toLowerCase().replace(/[^a-z0-9]+/g, '_');
    fields[id] = value;
  }
  return fields;
}

// Which form an issue came from: by label, or by the form's title prefix ("Poll: ...")
// when the label was not applied (GitHub drops a form's label if the repository lacks it).
function templateFor(issue) {
  const labels = (issue.labels || []).map((l) => (typeof l === 'string' ? l : l.name));
  const byLabel = Polls.POLL_TEMPLATES.find((t) => labels.includes(t));
  if (byLabel) return byLabel;
  const m = TITLE_PREFIX.exec(String(issue.title || '').trim());
  return m ? m[1].toLowerCase() : null;
}

// The site's address: "owner.github.io" for a user site, "owner.github.io/repo" otherwise.
function siteUrl(repository) {
  const [owner, repo] = String(repository || 'dohyun-cse/dohyun-cse.github.io').split('/');
  return /\.github\.io$/i.test(repo) ? `https://${repo.toLowerCase()}/` : `https://${owner.toLowerCase()}.github.io/${repo}/`;
}

// Applies open poll issues in the order they were opened, oldest first, to `polls`,
// { store, changed: Set of poll ids }, updating it in place. `site` is the site's address
// and `now` and `suffix` (for tests) the clock and the ending of new poll ids. Returns one { issue, ok, pending, message } per poll
// issue; other issues are skipped.
function processIssues(issues, polls, site, now, suffix) {
  const ordered = [...issues].sort((a, b) =>
    (Date.parse(a.created_at) - Date.parse(b.created_at)) || (a.number - b.number));
  const results = [];
  for (const issue of ordered) {
    if (issue.pull_request || (issue.state && issue.state !== 'open')) continue;
    const template = templateFor(issue);
    if (!template) continue;
    const result = Polls.applyPoll(polls.store, {
      template,
      fields: parseBody(issue.body),
      login: issue.user && issue.user.login,
      association: issue.author_association,
      comments: issue.poll_comments,
      number: issue.number,
      created_at: issue.created_at,
      now,
      suffix,
      pageUrl: site + 'poll/',
    });
    if (result.ok) {
      polls.store = result.store;
      polls.changed.add(result.changed);
    }
    results.push({ issue, ok: result.ok, pending: !!result.pending, message: result.message });
  }
  return results;
}

async function github(method, url, token, body) {
  const res = await fetch(url, {
    method,
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: 'application/vnd.github+json',
      'Content-Type': 'application/json',
      'User-Agent': 'meeting-poll',
    },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) throw new Error(`${method} ${url} failed: ${res.status} ${await res.text()}`);
  return res.json();
}

// All open issues in the repository, oldest first (pull requests excluded).
async function openIssues(repo, token) {
  const all = [];
  for (let page = 1; page <= 10; page += 1) {
    const batch = await github('GET',
      `https://api.github.com/repos/${repo}/issues?state=open&sort=created&direction=asc&per_page=100&page=${page}`, token);
    all.push(...batch.filter((i) => !i.pull_request));
    if (batch.length < 100) break;
  }
  return all;
}

// Every run handles all open poll issues, not just the one that triggered it: GitHub keeps
// at most one pending run per concurrency group, so a burst of answers could otherwise
// leave one unprocessed. The next run picks up whatever an earlier one missed.
async function main(eventPath) {
  const event = eventPath ? JSON.parse(fs.readFileSync(eventPath, 'utf8')) : {};
  const token = process.env.GITHUB_TOKEN || process.env.GH_TOKEN;
  const repo = process.env.GITHUB_REPOSITORY || (event.repository && event.repository.full_name);

  let issues = [];
  if (token && repo) {
    issues = await openIssues(repo, token);
  } else {
    console.log('No GITHUB_TOKEN/GH_TOKEN or repository set; processing only the event\'s issue, without comments.');
  }
  // The issue list can lag a moment behind the event, so include the event's issue.
  if (event.issue && event.issue.state === 'open' && !issues.some((i) => i.number === event.issue.number)) {
    issues.push(event.issue);
  }
  // An answer to a closed poll waits for the organizer's `/accept` or `/decline`, which is
  // a comment on its issue (polls.js), so those issues need their comments.
  if (token && repo) {
    for (const issue of issues) {
      if (templateFor(issue) !== 'availability' || !issue.comments) continue;
      const list = await github('GET', `https://api.github.com/repos/${repo}/issues/${issue.number}/comments?per_page=100`, token);
      issue.poll_comments = list.map((c) => ({
        login: c.user && c.user.login,
        association: c.author_association,
        body: c.body,
        bot: !!(c.user && c.user.type === 'Bot'),
      }));
    }
  }

  const polls = { store: Polls.loadStore(ROOT), changed: new Set() };
  const results = processIssues(issues, polls, siteUrl(repo));
  if (polls.changed.size) Polls.saveStore(ROOT, polls.store, polls.changed);
  for (const r of results) {
    console.log(`#${r.issue.number}`, r.ok ? 'OK' : r.pending ? 'WAITING' : 'REJECTED', r.message || '(already asked)');
    if (!token || !repo) continue;
    const base = `https://api.github.com/repos/${repo}/issues/${r.issue.number}`;
    // A late answer stays open until the organizer decides; they are asked once, and the
    // @mention in that comment is what makes GitHub notify them.
    if (r.pending) {
      if (r.message) await github('POST', `${base}/comments`, token, { body: r.message });
      continue;
    }
    await github('POST', `${base}/comments`, token, { body: r.message });
    await github('PATCH', base, token, { state: 'closed', state_reason: r.ok ? 'completed' : 'not_planned' });
  }
  if (!results.length) console.log('No open poll issues to process.');
}

module.exports = { parseBody, templateFor, processIssues, siteUrl, FIELD_IDS };

if (require.main === module) {
  // With no event file (a manual run), the sweep alone does the work.
  const eventPath = process.argv[2] || process.env.GITHUB_EVENT_PATH;
  if (!eventPath && !(process.env.GITHUB_TOKEN || process.env.GH_TOKEN)) {
    console.error('Usage: node poll/scripts/process.js <event.json>  (or set GITHUB_TOKEN and GITHUB_REPOSITORY to sweep open issues)');
    process.exit(2);
  }
  main(eventPath).catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
