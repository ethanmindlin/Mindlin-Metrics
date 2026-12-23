# LAMAR: college football model

Logistic And Monte-carlo Adjusted Ratings: the NFL model's method (regression for the margin, logistic regression
plus drive-by-drive Monte Carlo for the win probability) on all of Division I.

| Step | File | What it does |
|---|---|---|
| Pull | `cfb/pull.py` | SportsDataverse files, no key: schedules (2010 on), play-by-play (FBS 2014 on, FCS 2022 on), rosters, recruits, talent |
| Ratings | `cfb/features.py` | One ridge solve per week over every Division I result, toward a fitted preseason rating; the same for closing lines, passing, rushing and success rate |
| Quarterbacks | `cfb/features.py` | Prior from recruiting grade and year in college, plus his own decayed record against it |
| Margin | `cfb/models.py` | Ridge regression, FBS-FCS gap correction, conference game, Vegas gap |
| Win probability | `cfb/simulate.py`, `app/cfb_sim.py` | Drive models, simulation centered on the margin, blended with the logistic regression |
| Site | `cfb/site.py`, `app/cfb_pages.py` | `app/data/cfb/*.json`; the simulator runs live. ESPN hosts the logos (the team ids are ESPN's) |

Every season is predicted by a model fit on earlier ones. Settings were tuned on 2019-2022; 2023 on is the holdout
(`results/cfb/`).

## Playoff

`cfb/site.py` reads the field from the schedule (the committee's rankings are the seeds) and simulates every possible matchup;
`bracket_odds` in `app/cfb_sim.py` combines them exactly. It covers the 12-team bracket only: a field of another size, such as the
24 teams reported for 2027-28, shows "no bracket yet" until `FIRST_ROUND` and `BYES` are changed.

## What was tested

| Idea | Result |
|---|---|
| Mutual opponents | Helped 2019-2022 by 0.01 points of error, hurt 2023 on by about as much. Not in the prediction; shown in the simulator |
| Roster talent, returning production, new coach | Kept: together they take early-season error from 16.5 to 16.2 |
| Transfer portal gains | Dropped: roster talent already includes the transfers |
| Success rate, quarterback, rest, past closing lines, very large rating gaps | Kept |
| Separate offense and defense EPA, byes, postseason | Dropped: no gain. Offense and defense are still shown and drive the simulation |
| Capping blowouts at 24, 35 or 45 points, counting points past the cap half, or down-weighting mismatches | No gain. A hard cap of 35 raised error 15.68 -> 15.71 in 2019-2022 and 15.41 -> 15.46 since, worse in 7 of 8 seasons. Teams that beat FCS opponents by more than expected keep beating expectations against FBS ones. The existing limit stays: a result counts at most 28 points away from the preseason expectation |
| Win bonus: each win counts 1 to 14 points bigger, flat or only for unexpected wins | No gain at any size. Flat 3 points: 15.68 -> 15.69 in 2019-2022, 15.41 -> 15.42 since; 7 and up clearly worse |
| Weighting games by how lopsided they are or how weak the opponent is (updated with each week's ratings) | Worse: 15.68 -> 15.68 to 16.08 in 2019-2022, 15.41 -> 15.42 to 15.62 since. Counting FBS-FCS games half or a quarter didn't help either |
| Garbage time: other cutoffs and weights for EPA (80-100% win probability, 0 to 0.5) and discounting garbage-time points in the margin | EPA settings made no real difference. Discounting points was worse (99% cutoff, counted zero: 15.78 / 15.46) |
| A different spread of outcomes for each game (pass rate, plays, scoring, past misses, mismatch, level, time of season) | No gain: win log loss .4980 -> .4978, and none on top of the current win probability |
| FBS-FCS gap correction | Kept. Added after seeing the 2023 on misses (error against the lines in those games 16.4 -> 15.6), so that number is a little flattering; its settings are round numbers, not the best ones on the holdout |

## Limits

- FCS play-by-play before 2022 doesn't exist, and some FCS games lack a clock; drive lengths come from games that have one.
- About 44% of quarterbacks have no recruiting grade and start at the unrated average.
- No free feed of injuries or opt-outs: the simulator lets you pick the quarterback.
