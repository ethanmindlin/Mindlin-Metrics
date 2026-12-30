# Mindlin's Metrics

NBA game-margin predictor built on `nba_api` (stats.nba.com), regular seasons 2016-17 to now.

**Website:** [eem38-mindlins-metrics.share.connect.posit.cloud](https://eem38-mindlins-metrics.share.connect.posit.cloud/): tonight's games, spreads, win probabilities and power rankings, updated through the day.

## Pipeline

```powershell
.venv\Scripts\python pull_data.py        # cache raw data under data/raw (resumable; ~1.5 h first run)
.venv\Scripts\python features.py         # pre-game features -> data/processed/games.csv
.venv\Scripts\python eda.py              # exploratory checks
.venv\Scripts\python models.py           # walk-forward model comparison -> results/
```

None of this has to run on a PC: the website is updated and refitted entirely on GitHub Actions (table
below). `python sdv_pull.py` rebuilds the past seasons' raw data from public files in under a minute,
without stats.nba.com. On a PC, update the in-progress season with `python pull_data.py --seasons 2026-27 --refresh-current`.

## Live collectors (optional, for research on a PC)

The website does not need these: `site_live.py` reads lines and injury reports online, and the yearly refit
uses the closing lines in ESPN's public play-by-play (`sdv_pull.py`).

| Script | Source | Output |
|---|---|---|
| `collect_odds.py` | nba_api live `Odds` (every book's spread and moneyline) | `data/raw/odds/live/<date>.csv`; `vegas.py` turns snapshots into one line per game |
| `collect_injuries.py` | NBA official injury report PDFs (`ak-static.cms.nba.com/referee/injury/`) | `data/raw/injuries/pdf/` and one parsed CSV per report in `data/raw/injuries/parsed/` |

The league posts an injury report every 15 minutes (hourly, stamped at :30, in older seasons;
the archive goes back to at least 2019-20). Teams file by 5 p.m. local the day before a game
(1 p.m. game day for the second night of a back-to-back), so each report covers today's and
tomorrow's games. Parsed rows have the game, team, player (with `player_id`), status
(Out / Doubtful / Questionable / Probable / Available, or Not Yet Submitted for a team), reason
category, reason, and `hours_before` tip. `collect_injuries.load_reports()` stacks them.

```powershell
.venv\Scripts\python collect_injuries.py                                  # latest report
.venv\Scripts\python collect_injuries.py --backfill 2024-10-22 2025-04-13 # history, 4 reports a day
.venv\Scripts\python collect_injuries.py --reparse                        # re-parse saved PDFs
```

`--backfill` takes `--times` (ET, default `01:00PM,05:00PM,07:00PM,09:00PM`). Each PDF is
about 100 KB.

## Data sources (all nba_api)

| Data | Endpoint | Calls |
|---|---|---|
| Team box scores, margin, four-factor counts | `TeamGameLogs` (Base) | 1 per season |
| Per-game actual and estimated ratings, possessions | `TeamGameLogs` (Advanced) | 1 per season |
| Player games (availability, player value) | `PlayerGameLogs` | 1 per season |

Possessions with the ten players on the floor (the model uses 2014-15 on; they go back to 1996-97) come from
[SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data) releases
(Data: SportsDataverse, sportsdataverse.org, CC BY 4.0), cached in `data/raw/possessions/`.

## Features (every one uses only games before the game date)

- **Team ratings**: season-to-date (`_sd`) and decayed (`_dc`, 0.97/game) offensive/defensive,
  estimated, and four-factor rates, seeded with last season's ratings (regressed 40% to the mean,
  worth 10 games) so early-season values are stable.
- **adjnet_edge**: ridge-adjusted net rating (SRS-style, schedule-adjusted), re-solved each game day.
- **sos_diff**: average current net rating of opponents faced.
- **Player value**: box-score BPM approximation (BPM 2.0 core coefficients, team-adjusted so each
  team's minutes-weighted sum equals its net rating), shrunk toward last season's value.
- **Lineup adjustment (RAPM)**, `nba_rapm.py`: a ridge regression on every possession (the five on offense
  against the five on defense) moves each box-score value toward what his teams' results with him on the
  floor support. Uses this season so far plus the three before it. Site line, walk-forward: RMSE 13.447 ->
  13.409 (2019-20 on), and 13.740 -> 13.701 on 2023-24 on, which the settings never saw.
- **Player Rankings only** (not in the game model): `nba_rapm.leaders` rates offense and defense separately, for
  this season, three seasons or the model value's four, and `nba_talent.py` rates 3-point talent. Their tests are in each file's
  docstring. If the new season's `three_prior.json` is missing, the page falls back to the game model's 3P talent.
- **inactive_diff / addback_diff**: (value - replacement) x MPG/48 for rotation players who are out,
  and for returning players scaled by the share of games they missed.
- **roster_edge**: minutes-weighted value of the players who actually played (the older roster term).
- **rvor_edge**: value over replacement on a depth chart. The 240 minutes go to the players in order
  of minutes per game, each up to his own MPG; minutes nobody covers go to a replacement-level (-2)
  player. Each player adds (value + 2) x minutes / 48. Unlike the average, losing anyone better than
  the next man up always lowers the rating. Out-of-sample RMSE 13.46 vs 13.51 for roster_edge,
  better in 8 of 9 test seasons.
- **momentum_diff**: last-10 net rating minus season net rating.
- Clutch +/- and hustle stats were tried and dropped: together they lowered out-of-sample RMSE by
  only 0.004, not significant.
- **b2b_diff, rest_diff, home_court, no_fans** (2019-20 bubble and 2020-21).

## Evaluation

Walk-forward: each season from 2018-19 on is predicted by models trained only on earlier seasons,
with older seasons down-weighted (0.6-1.0 per year). The headline metric is out-of-sample RMSE.

Tested and left out: a win bonus (counting each win as 1 to 15 points bigger in the team ratings). It raised error at every size
(13.395 -> 13.399 at 3 points, 13.405 at 10).
Also left out (first-stage RMSE, 2018-19 to 2021-22 / since; current 13.244 / 13.467): free-throw luck on top of 3-point luck (13.246 / 13.470);
less weight on garbage time in team ratings (13.244 to 13.251 / 13.467 to 13.484; RAPM already counts it 0.3), on lopsided or low-stakes games,
or on weak opponents (none better in both halves). Dropping the 3-point luck adjustment is worse (13.267 / 13.488), so it stays.
Volatility (used since Dec 2026 for win and cover odds, `site_model.py`): games between teams that shoot more threes than the league do miss by more (top fifth 14.1 points, bottom 13.3).

Results against similar opponents (Dec 2026, NBA and CBB; not used): each past game's miss against my line, weighted by how alike that opponent and
tonight's are (the Historical Comps distance: play style, net rating or both, 60 versions, plus versions with last season's games and with opponents
rated as of today). NBA: no version of the main 60 lowered error in both 2019-20 to 2022-23 and 2023-24 on. CBB: `cbb/MODEL_PLAN.md`. In both,
opponents matched at random did as well as similar ones.

## Website (Shiny for Python, hosted on Posit Connect Cloud)

`app/` is the site: **Game Slate** (scoreboard by date, predicted spread, win probability;
click a game to toggle players in or out and see the chance of covering every spread from
+30 to -30; past games also mark the final result), **Team Rankings** (predicted margin against
a league-average team on a neutral court with today's injuries and healthy, sortable team ratings, four factors and shot mix, and
the rotation players out with the points each adds back when he returns; past seasons and All Time from `team_history.py`), **Player Rankings** (box scores,
RAPM and each of the ten skills plus Stretch Big (`app/skill_view.py`), by season since 1996-97 and All Time, each with his two primary skills and a filter for them), **Balance Sheet** (`app/balance_view.py`: salaries by season against the cap, tax and aprons, future picks and swaps, and contract value:
Impact divided by salary, as Impact rises with veterans' pay in close to a straight line through zero; on left-out players in Dec 2026 the ratio missed by 1.36 points,
a line by 1.36, a quadratic by 1.34, a log by 1.46; rookie-scale deals are ranked but not fitted), **Comparisons** (any two teams or players
since 1996-97, raw or standardized: neutral-court win probability, players side by side, four factors on both ends and style; two teams from
this season get the game simulator instead, home, away or neutral, back-to-backs and players out, with the spread broken down by input:
`app/compare_view.py`, opponents' four factors from `history.py` in `app/data/factors.json`), **Historical Comps** (any team since 1996-97 and its nearest neighbors by play
style and success, with every stat standardized against the season before, its own and the one after, playoff runs marked and each team's roster a click away; built by `history.py`; or any player-season, matched by play style, Impact, position and primary skills; built by
`nba_player_comp.py`, compared by `app/player_comp.py`), **Award Leaders** (MVP, DPOY, ROTY,
6MOY and MIP ladders: projected ballot share and chance to win from a ballot model fit to every award vote
since 1996-97, live with the 65-game cut, and past seasons predicted out of sample with the real winner
highlighted; built by `awards.py`) and
**About** (the model in plain words, each variable's effect per standard deviation, coefficients
with standard errors, and the distribution of this season's errors). The NBA model is named **SHAQ** (Spread from Home court, Availability and Quality).
It only reads `app/data/`, so it needs nothing but `shiny` (and `numpy` for the CFB simulator).

Every spread on the site is SHAQ: 0.96 x my line - 1.21 x team bias (the Vegas gap).
The Vegas line is shown next to it but is not blended in.

| Game | Players counted as out | Vegas line shown |
|---|---|---|
| Past (final) | those who did not play | closing line, if one was collected |
| Today | Out / Doubtful on the latest official injury report, plus long absences not yet back | latest line |
| Future | Out / Doubtful on each team's most recent injury report until the game's own report is out, plus long absences | once one is posted |

**Past seasons and All Time.** `team_history.py` rates every team with one regression per season on game margins (home court and
opponents accounted for): the NBA since 1993-94, college basketball since 2001-02, the NFL since 1999 and college football since 2001. Each sport's daily update
adds finished seasons by itself; `python team_history.py nba all` rebuilds them. The page is `app/team_seasons.py`. All Time standardizes a rating
only where the spread between teams (or players) shifts over the years. NBA and college basketball team ratings are divided by the standard deviation averaged over nearby
seasons (up to three on each side), so a season with several great teams doesn't mark them all down; college RAPM by its own season's, which has thousands of players. In college
football and the NFL the spread varies no more than if teams were dealt to seasons at random, so ratings are compared in points; NBA RAPM's spread hardly changes (2.8 to 3.1), and the
NFL player score is already measured within its season.

My line is the rvor+x+s model fit on past seasons only. A long absence is a player who has not
played for his team in its last 15 games (e.g. injured since October); he stays listed, out by
default, until the report lists him Available or Probable or drops him after listing him. Team bias is the recency-weighted
average of (my line - Vegas) over the current season's finished games with a line. Win and
cover probabilities treat the final margin as normal around the spread, with the model's
out-of-sample RMSE as the average SD, wider when the two teams take and give up more threes than the league (`site_model.py`). Toggling players changes the spread by 0.96 x roster coefficient x
change in roster edge.

| Step | Script | Where it runs | Writes (tracked in git) |
|---|---|---|---|
| Each season, once all 30 teams have played: move the site to the new season, refit the game model, 3-point priors and award models, add the finished season to History and Player Rankings (`nba_player_history.py`) | `season.py`: past seasons from SportsDataverse (`sdv_pull.py`) and cdn.nba.com (`nba_threes.py`), then `features.py`, `models.py`, `site_model.py`, `nba_talent.py prior`, `awards.py` | GitHub Actions `season.yml` (checks every morning Oct 15 to Nov 15) | `config.py`, `results/`, `site_data/priors.json`, `model.json`, `three_prior.json`, `award_*`, `history_*`, `app/data/players/` |
| After the Super Bowl: rerun the NFL backtests, add the award winners and refit the award models | `nfl.models`, `nfl.simulate`, `nfl.site`, `nfl.awards fit` | GitHub Actions `nfl-season.yml` (Feb 20) | `results/nfl/`, `app/data/nfl/`, `site_data/nfl_award_*` |
| Daily: pull this season, rebuild every game's inputs | `pull_data.py --refresh-current`, `site_build.py` (home PC, `update_daily.py`); in the cloud, where stats.nba.com does not answer, `cdn_pull.py`, `site_build.py --no-stats` | GitHub Actions `daily.yml`, and the PC when it runs | `site_data/state.json`, `schedule.csv` |
| Daily: shot detail for every three (expected 3P%) | `nba_threes.py`: play-by-play from cdn.nba.com, cached in `data/raw/cdn_threes/` (from 2019-20 on) | GitHub Actions `daily.yml`, and the PC when it runs | used by `site_build.py` |
| Daily: possessions with lineups (player values) | `nba_rapm.py`: SportsDataverse release files on GitHub, cached in `data/raw/possessions/` | GitHub Actions `daily.yml`, and the PC when it runs | used by `site_build.py`, which also writes `app/data/rapm.json` (Player Rankings, RAPM) |
| Daily: 3-point talent, and box scores for offense/defense RAPM | `nba_talent.py`, `nba_rapm.py`: SportsDataverse play-by-play, cached in `data/raw/possessions/` | GitHub Actions `daily.yml`, and the PC when it runs | used by `site_build.py` for `app/data/threes.json` and `rapm.json` |
| Daily: clutch ratings (Team Rankings, Clutch) | `nba_clutch.py`: play-by-play from cdn.nba.com, cached in `data/raw/cdn_pbp/` | GitHub Actions `daily.yml`, and the PC when it runs | `app/data/clutch.json` |
| Daily: box scores for Player Rankings, and past seasons for Team Rankings | `nba_player_history.py` (from `site_build.py`), `team_history.py nba`: SportsDataverse game logs, ESPN's scores before 1996-97 | GitHub Actions `daily.yml`, and the PC when it runs | `app/data/players/`, `app/data/team_seasons.json`, `team_season.json` |
| Daily: players for Historical Comps | `nba_player_comp.py`: SportsDataverse shots and rosters, this season's box scores | GitHub Actions `daily.yml`, and the PC when it runs | `app/data/comp/` |
| Weekly: contracts for the Balance Sheet | `nba_contracts.py pull`: Basketball-Reference's team contract pages; `build` (daily, too) adds this season's Impact. The cap lines are in the script: update them each June | GitHub Actions `contracts.yml` (Mondays) | `site_data/contracts.json`, `app/data/contracts.json` |
| After trades, by hand: future picks for the Balance Sheet | edit `site_data/nba_picks.txt`, run `nba_picks.py`, then `nba_picks.py check <file>` with RealGM's detailed list pasted into the file (RealGM blocks automated access) | by hand | `app/data/picks.json` |
| Every 30 min: Vegas lines, injury report, scores, predictions | `site_live.py` | GitHub Actions `live.yml` | `site_data/lines.csv`, `site_data/injuries.csv`, `app/data/` |

To refit by hand, run "season-update" from the repo's Actions tab: `check` refits and prints the difference
from the published models without publishing, `refit` publishes. Refit from the public files, the models match
the ones fit on stats.nba.com data (Dec 2026): same games, every weight within 0.2 standard errors, and
ESPN's closing lines give the same Vegas error in every season. If basketball-reference does not answer, the
award models keep their earlier fit; last season's votes can also be added to `site_data/award_votes.csv` by hand.

`cdn_pull.py` rebuilds the season's team and player box scores from cdn.nba.com. Against
stats.nba.com it gives the same games and players; projected lines differ by at most 0.02
points (possessions are estimated, about 1.5 per game).

`nba_clutch.py` uses the NBA's clutch definition (last 5 minutes of the 4th quarter or overtime,
score within 5). Its points, FGA, FTA, turnovers and offensive rebounds match stats.nba.com's clutch
dashboard exactly (checked on Dec 10-14, 2026); clutch minutes are within about 0.1 a game.

Connect Cloud republishes the app on every push to `main`, which uses the plan's credits, so the update jobs push the data to a separate
`data` branch instead (`data_branch.py`; `manifest.json` there lists every file). The app downloads the files that changed as it starts and every
2.5 minutes while someone has it open (`app/live_data.py`), so only merges and the yearly refits republish it. `main` keeps an older copy of the
data to start from; `python data_branch.py load` puts the newest in a checkout and `reset` takes it out again. When a merge changes a data file,
main's version wins (`publish-data.yml`). To try the download on Windows, set `MM_LIVE=1` and `MM_DATA_DIR` to an empty folder.

Run the site locally:

```powershell
.venv-app\Scripts\python -m shiny run app/app.py
```

## NFL data (`nfl/`)

Data for NFL game predictions and player analysis, from [nflverse](https://github.com/nflverse)
through `nflreadpy`. Everything is cached as Parquet under `data/nfl/` (not tracked in git).

```powershell
uv pip install --python .venv\Scripts\python.exe -r nfl\requirements.txt
.venv\Scripts\python -m nfl.pull           # 2012 to now; finished seasons are pulled once
.venv\Scripts\python -m nfl.pull --list    # what each dataset holds
```

GitHub Actions (`.github/workflows/nfl.yml`) runs the update at about 7:20 a.m. and 6:20 p.m. ET, so
the PC doesn't need to be on: the pull (finished seasons come from the Actions cache), then
`nfl.features` (ratings and the injury report for upcoming games), then `nfl.site` (LAMAR's
predictions -> `app/data/nfl`), then `nfl.awards build` (this season's award ladders), `nfl.history` (Historical Comps) and `nfl.player_rankings` (Player Rankings), `team_history.py nfl` (past seasons of Team Rankings), then `data_branch.py` pushes the data to the `data` branch. Run it by hand from the repo's Actions tab ("nfl-update", Run workflow). On the PC,
`python -m nfl.daily` does the same chain.
Each run re-pulls the current season. nflverse rebuilds play-by-play and stats overnight, and the
NFL's stat corrections arrive by Thursday, so a morning run has the previous day's games. Other
options: `--first-season`, `--only <datasets>`, and `--no-refresh`, which skips the current season if it is already cached.

| Group | Datasets (`data/nfl/raw/<name>/<season>.parquet`) | From |
|---|---|---|
| Games and box scores | `schedules` (scores, spread, total, rest, roof, QBs), `team_week`, `player_week` | 1999 |
| Play-by-play | `pbp` (EPA, WPA, success, CPOE, air yards) | 1999 |
| Advanced player stats | `ngs_passing`, `ngs_receiving`, `ngs_rushing` (Next Gen Stats) | 2016 |
| | `pfr_pass`, `pfr_rush`, `pfr_rec`, `pfr_def` (pressures, broken tackles, drops, coverage) | 2018 |
| | `snap_counts` | 2013 |
| | `ftn_charting` (play action, motion, blitz, RPO; credit FTNFantasy.com) | 2022 |
| | `participation` (players on the field per play; posted only after each season) | 2016 |
| Availability and roles | `injuries`, `rosters_weekly`, `depth_charts`, `officials` | 2001-2015 |
| Reference (`all.parquet`) | `players` (ids across sources), `teams`, `draft_picks`, `combine`, `contracts`, `trades` | |

`data/nfl/processed/team_games.parquet` has one row per team-game, built from play-by-play:
offensive and defensive EPA per play, success rate, pass and rush splits, and early-down pass rate.
It counts runs and dropbacks with EPA and leaves out two-point tries.

`nfl/awards.py` is the Award Leaders page: a logistic regression per award (MVP, OPOY, DPOY, OROY, DROY)
over that season's candidates, on position dummies, EPA per play, box-score stats and team success, from
`nfl/award_data.py` (player-seasons since 1999, cached in `data/nfl/raw/award_stats/`). It is fit to the AP winners in
`site_data/nfl_award_winners.csv`; each past season is predicted by a model that never saw it. The February
refit reads the new winners and All-Pro defenders (`site_data/nfl_all_pros.csv`, an input for DPOY) from Wikipedia; if it can't, it says so and they need adding to those files by hand.

`nfl/history.py` is the NFL Historical Comps page: every team since 2006 (the first season with throw distance) by run,
short-pass and deep-pass share, fourth-down go-for-it rate, pace, blitz rate (from 2016), offense/defense lean and net EPA per
play, each standardized against the season before, its own and the one after. Finished seasons are kept in `site_data/nfl_history_seasons.csv`; when a new season
starts, the last one is added on its own. `app/history_view.py` is the page itself, shared with the NBA tab.

`nfl/player_rankings.py` is the NFL Player Rankings page: every position but the offensive line since 2018, from play-by-play,
Next Gen Stats, PFR charting and snap counts, a file per season in `app/data/nfl/players/`. Pass-rush, route and coverage snaps
aren't published in-season, so rates use a player's snaps times the game's dropback share (against 2025's participation data, the
pressure and yardage rates correlate at 0.95 or better). Each stat in the score is shrunk by its own reliability;
`python -m nfl.player_rankings reliability` measures it, and `all` rebuilds past seasons. The page is `app/nfl_players.py`.

nflverse data is licensed CC-BY 4.0.

## College basketball (`cbb/`)

The CBB tab's model is also called SHAQ (the NBA method, rebuilt on college games): a linear regression on net rating, roster strength
(multi-season RAPM with recruiting and class-year priors), home court, strength of schedule, momentum, injuries, Vegas bias and how far the team has finished over or under SHAQ's lines so far.
Pages: Game Slate, Team Rankings, Player Rankings (box scores and RAPM by season since 2010-11 and All Time, and the value SHAQ predicts with: `cbb/rapm.py`), Comparisons (with the game simulator) and Historical Comps (teams and players, with NBA comps for college players: `cbb/comp.py`, with ESPN's headshots since about 2018-19) and
About. Method, tests and limits are in `cbb/MODEL_PLAN.md`. Injury news the list misses goes in `cbb/injury_notes.csv`.

```powershell
uv pip install --python .venv\Scripts\python.exe -r cbb\requirements.txt
.venv\Scripts\python -m cbb.pull        # 400 MB the first time, cached in data/cbb
.venv\Scripts\python -m cbb.site        # backtest, ratings, injuries -> app/data/cbb
.venv\Scripts\python team_history.py cbb  # past seasons of Team Rankings
.venv\Scripts\python -m cbb.live        # only the lines, scores and injuries
```

`.github/workflows/cbb.yml` runs the first three every morning from November to April, and `cbb-live.yml` the last one every 30 minutes
on game days. Data: SportsDataverse (stats.ncaa.org, ESPN; CC BY 4.0), Wikipedia (CC BY-SA 4.0), ESPN's scoreboard and Covers' injury list.
The game simulator uses the same code as the updaters, `app/cbb_model.py`.

## College football (`cfb/`)

The CFB tab's model is also called LAMAR (the NFL method, fit to college games): every Division I team (FBS and FCS) on one scale, a margin regression and a drive-by-drive simulation.
Pages: Game Slate, Team Rankings, Game Simulator, Playoff (each team's chance of reaching each round, and a bracket to simulate) and About.
Method, tests and limits are in `cfb/MODEL_PLAN.md`. Data: SportsDataverse (CollegeFootballData, ESPN, 247Sports; CC BY 4.0), cached in `data/cfb/`.

```powershell
uv pip install --python .venv\Scripts\python.exe -r cfb\requirements.txt
.venv\Scripts\python -m cfb.pull        # about 20 seconds for every season
.venv\Scripts\python -m cfb.site        # ratings and models -> app/data/cfb
.venv\Scripts\python team_history.py cfb  # past seasons of Team Rankings
```

`.github/workflows/cfb.yml` does this every morning from August to January. `cfb-season.yml` (Feb 5) reruns the backtests
(`cfb.models`, `cfb.simulate`). The site's Game Simulator plays the picked matchup live with `app/cfb_sim.py`, which needs numpy.
