# Meeting poll

Finds a time for a meeting. The organizer offers some dates and a daily time window; everyone marks when they are available on a grid, in their own time zone; the poll's page shows who can make each half hour. There is no server: answers travel as GitHub issues, and a workflow records them in this repository.

The pages are unlisted. Nothing on the site links to them, they ask search engines not to index them, there is no list of polls, and each poll's link ends in random characters. They are not private: this repository is public, so the files in `poll/data/` (names, GitHub logins, availability) can be read by anyone who looks there.

## Using it

**Create a poll** at https://dohyun-cse.github.io/poll/new.html: meeting title, topic, duration, candidate dates, the daily window and its time zone, an optional *Respond by* date, and whether the page shows everyone's availability. Adding the participants' time zones previews what the window means for them; that preview is not saved. *Create poll* opens a pre-filled GitHub issue; submit it, and within about a minute a comment on the issue gives the link to share, `https://dohyun-cse.github.io/poll/?id=<id>`.

**Answer** on the poll's page: choose *Available* or *Not available*, then click and drag over the grid. Dragging from a time already marked that way clears it. A blank time means "not sure". The time-zone box switches the grid to any zone. *Submit my availability* opens a pre-filled issue; submitting it records the answer, and submitting again replaces it. Everyone who answers needs a GitHub account.

**After the *Respond by* date** the page still takes answers, but they are not recorded by themselves. The issue stays open and the workflow comments once, mentioning the organizer, so GitHub notifies them (by email if their notification settings say so). The organizer, or an owner or collaborator of this repository, replies on the issue with `/accept` or `/decline`.

**Results** are the *Group availability* timetable on the poll's page. A poll created with *Show everyone's availability* off shows only who has answered; add `&results=1` to the link to see the timetable anyway.

## Files

- `index.html`, `new.html`, `assets/`: the two pages. `assets/poll-core.js` holds the time-zone and tally logic shared with the workflow.
- `data/<id>.json`: one file per poll, with its definition and every answer. To change or close a poll, edit its file (`dates`, `window`, `closes_at`, `show_others`); to delete it, delete the file.
- `data/config.json`: `"creators": "anyone"` lets anyone with a GitHub account create a poll; `"members"` limits it to owners and collaborators of this repository.
- `scripts/polls.js`, `scripts/process.js`: what the workflow runs. `node poll/scripts/test.js` runs the tests.
- `.github/ISSUE_TEMPLATE/poll.yml`, `availability.yml`: the two issue forms.
- `.github/workflows/poll.yml`: runs on new issues with those forms, and on `/accept` or `/decline` comments.

## Repository settings it needs

- Issues enabled.
- Settings → Actions → General → Workflow permissions: *Read and write permissions*, so the workflow can commit `poll/data/`.
