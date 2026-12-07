# Evaluate the local model on this project

You are a coding agent working in a project folder on a machine that runs the GPU broker (`gpu status` answers). Your job: find out which work of this project the local model behind the broker alias `local` does well enough to hand over, and write that down as rules in the project's `AGENTS.md`, so that every agent working here later delegates the right work and writes tasks the way that succeeds.

The point is cost and speed: work done by the local model costs no cloud tokens and runs in parallel with you. Your own tokens are well spent on judgement (understanding the project, picking tasks, judging results, drawing rules), not on reading every file: look things up with search and read files in chunks.

The aim has two sides that pull against each other: hand the local model as much of the project's work as possible, and avoid rework, where a local result has to be fixed or redone and costs more than doing it yourself would have. So you are looking for this project's own boundary: what work, written how, comes back usable often enough that handing it over pays off, counting the rework. There is no fixed scale of difficulty. Describe the boundary in this project's terms: its areas, kinds of work, what makes a task hard here (touching shared state, timing, numeric tuning, wide refactors, unclear goals, missing checks), and what the task text must contain.

The rules you write must hold for the project's future work, not only for the tasks you measure. So the tasks must cover the kinds of work this project really has, and the rules must be stated in those terms, not in terms of the measured tasks.

Everything you produce lives in `.gpu-eval/` in the project folder; add `/<path to it from the repository root>/` to the repository's `.git/info/exclude` so it never gets committed. Every `gpu eval` subcommand below has `--help`; all take `--repo <project folder>` (default: the current directory) and run check commands from the project folder. Outcomes in `results.jsonl`: `pass`, `pass-flagged` (changed checks or constants, touched other files, or read the git history), `fail`, `agent-failed`, `unscored` (no `score`; you judge by reading).

## 0. Check the ground

- `gpu status`: the model is loaded or can load, and no other agents are running. The measurement runs one local agent at a time; if other agents are busy, tell the user and stop.
- `gpu eval`: shows what is already measured here and with which model. If the `AGENTS.md` section is current for this model and the user did not ask to measure again, show it and stop. If it is stale (another model now) and tasks exist in `.gpu-eval/tasks/`, reuse them: go to step 3. If the project changed a lot since the tasks were picked, start from step 1.
- Budget: at most 12 local runs and about 3 hours in all, retries included. Tell the user this up front and that the work can be interrupted and resumed. When the budget is spent, stop and go to step 5 with what you have; never extend it on your own.

## 1. Understand the project

Read `AGENTS.md` or `CLAUDE.md`, `README`, build and test files, the folder layout, plans or TODO files, and the history (`git log --oneline -300`, `git log --stat` over a sample). Then write `.gpu-eval/profile.md`, at most a page:

- what the project is, languages, frameworks;
- the command that runs its fast automated checks, run from the project folder; run it once now and note that it passes and how long it takes;
- a regular expression for the paths of files that hold checks;
- the main areas of the code;
- the kinds of work of the last months with rough shares (fixes, features, refactors, tuning, content, tests, docs) and their usual size in lines and files;
- what the project's own rules ask of agents (style, forbidden things, how to test).

## 2. Pick the tasks

Pick about 6 tasks to start that together look like the project's real work: its areas and kinds in about the shares you found, at their usual size. After the first results, add tasks where they tell you most (at most 4 more): where something passed, try a harder or looser variant of that kind of work; where something failed, try a smaller or more fully specified one. If everything passes, one or two of the largest, loosest tasks the project really has are enough; then the boundary is simply beyond what you measured, and the rules say so. Leave out kinds of work you cannot score or judge.

Before the run, ask how you would accept this task in normal project work. Use an existing check, a concrete example or diff review when that settles it. Keep the original goal even if only part of it is easy to test.

Prefer replaying past changes when their checks exercise the requested behavior:

1. `gpu eval candidates --tests '<regex>'` lists past commits that changed code together with check files, with size, kind and area.
2. For a commit you want, `gpu eval validate <sha> --test '<command>' --tests '<regex>'` confirms its checks fail on the parent and pass on the commit, twice. Use only commits that pass this.

Where the history has no usable commit for a kind of work that matters, write a task yourself against the current `HEAD`: a real, small improvement the project could use, with hidden checks you write (they must fail on `HEAD`; make sure they can pass) or, when no automated check fits, no score at all; you will then judge it by reading the result.

For each task create `.gpu-eval/tasks/<id>/` with:

- `task.md`: the text the local agent receives. Write it the way a good agent of this project would hand work over: the goal as the user or caller sees it, the files to change, the public names the checks call, concrete acceptance cases with numbers, the test command. Do not include solution code or describe the implementation. End with: "Do not read the git history (git log, git show, other branches or commits). Do not change or delete existing checks; if a check looks wrong, answer blocked. Commit when the test passes. Answer in at most 10 lines: done, partial or blocked, and what you did not do."
- To learn what task wording works, write two or three tasks in a looser form (goal and acceptance only, no files) and mark them in `task.json`.
- `task.json`:

```json
{
  "title": "short title",
  "source": "history or authored",
  "commit": "sha of the replayed commit, for history tasks",
  "base": "sha the agent starts from: the parent for history tasks, the current HEAD sha for authored ones",
  "kind": "fix | feature | refactor | tuning | test | other",
  "area": "area of the code",
  "size": 1,
  "lines": 40,
  "spec": "full or loose",
  "files": ["paths the agent may change, from the repository root"],
  "test_command": "visible check the agent runs, from the repository root, e.g. cd app && pytest -q",
  "hidden": [{"source": "hidden/<path>", "target": "<path from the repository root>"}],
  "score": "hidden check command from the repository root; exit code 0 = pass; omit to judge by reading",
  "timeout": 5400
}
```

`size`: your own rough order of difficulty for this project, 1 the easiest; it only orders the tasks in reports. Hidden files go to `.gpu-eval/tasks/<id>/hidden/`; for history tasks take them from the commit (`git show <sha>:<path>`).

## 3. Run them on the local model

For each task, one at a time: `gpu eval task <id>`. It starts a local agent from `base`, waits for it (up to `timeout`), puts the hidden checks in place, scores, saves the patch to `.gpu-eval/runs/<agent>.patch` and appends a line to `.gpu-eval/results.jsonl` (outcome, minutes, tokens, flags, report path). It blocks for the whole run: run it in the background if your environment allows and wait for it to finish; do not poll in a tight loop.

- Judge the result before spending a retry. If the model fell short and another attempt could change the delegation decision, retry once with `--reasoning xhigh`. If the open question is whether the existing patch works, check that patch first.
- If most tasks pass on the first try, run one or two of them with `--reasoning low` to see whether the cheaper setting is enough.
- Between runs, go back to step 2 when the results show where the boundary probably is and a task there would settle it.
- `gpu eval` shows the progress at any time; after an interruption continue with the tasks that have no run yet.

## 4. Judge every run

For each line of `results.jsonl` for the current model, read the patch, the agent's last message (in the report JSON at `report`), the score output and the flags, and the task. Write `.gpu-eval/verdicts/<agent>.json`:

```json
{
  "verdict": "solved | partial | failed",
  "acceptable_as_is": true,
  "fix_minutes": 0,
  "rework": "none | small fix | large fix | redo",
  "own_minutes": 20,
  "failure": "none | misread the task | wrong place | broke other code | incomplete | gave up | timed out | tool trouble | changed the checks | read the history",
  "notes": "one or two sentences: what went right or wrong, and what in the task text helped or misled"
}
```

`fix_minutes` is how long you or a cloud agent would need to make the result acceptable; `own_minutes` how long doing the task yourself from scratch would take. Rework that costs about as much as doing it yourself means the task should not have been handed over.

Would you accept this patch in normal project work? If a material requirement is still unverified, set `acceptable_as_is` to false, note the uncertainty and leave this run out of the evidence for recommending delegation. When judging savings, include the effort of guiding and reviewing the work as well as fixing it.

Be strict: green checks with wrong or fragile logic is `partial`; a run flagged for reading the git history or changing checks is `failed`. For tasks without a score your reading is the only judgement, so read the diff carefully.

## 5. Draw the rules and write them

From the verdicts, work out for this project:

- where the boundary lies: which kinds of work, in which areas and written how, come back usable (`acceptable_as_is` or a small fix), with the first-try rate and the rate after one retry, and what the rework costs against doing the work yourself;
- roughly what share of the project's usual work falls inside the boundary, and what would move more of it inside (splitting a task, an audit first, fuller task text, a check written first);
- at which reasoning level; whether low was enough;
- how a task must be written to succeed here (compare full and loose tasks; what information the successful ones had);
- what to keep away from it, and its typical mistakes the reviewer must look for;
- typical minutes and tokens per task.

Write `.gpu-eval/report.md` for people: the table of tasks, runs and verdicts, and the reasoning behind the rules.

Write `.gpu-eval/conclusion.md`: the section for `AGENTS.md`, at most 40 lines, in the project's language for its docs, addressed to the agents who will work here. It starts with a heading such as `## Local model: what to delegate`, then one line saying when, with which model and on how many tasks it was measured, and that if `gpu status` shows another model behind `local` the rules are stale and `gpu eval` should be rerun. Then the rules: what to hand to a local agent (`gpu_agent_start` or `gpu agent start`) and with which settings, how to write the task (a short template that fits this project), the retry policy (one retry at xhigh, then a cloud subagent or yourself), what to keep, what to check when accepting (by tests and diff, never by the agent's summary). State rules in this project's terms (kinds of work, areas, what the task must contain, signs that a task is beyond the boundary and how to split it), so they apply to tasks nobody measured. Lean towards delegating: where results were mixed, say how to write or split such tasks so they succeed, rather than keeping the whole kind of work away. Split the roles plainly: the local model writes the code and checks for everything inside the boundary; the cloud agent understands the request, plans, splits work into tasks, writes them, accepts the results and decides what is unclear, and writes code itself only when describing a task would take longer than doing it or after two local failures on it. If all sampled tasks were acceptable, recommend delegation for comparable work and say where the sample ends.

Then `gpu eval write .gpu-eval/conclusion.md`: it replaces only the marked section of the project's `AGENTS.md` (or `CLAUDE.md` if only that exists) and labels it with the current model. Do not commit; tell the user what changed and show the section.
