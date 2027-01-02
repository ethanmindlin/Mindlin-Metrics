# LAMAR (Logistic And Monte-carlo Adjusted Ratings): plan

Status: features, models, drive simulation and the site's NFL tab are built (steps 1-4). Training data: 2016 season onward (NGS era), regular season
and playoffs, using only information available before kickoff. Evaluation: walk-forward by season,
2019 on, each season predicted by models fit only on earlier seasons (as the NBA backtest does).

Why not one normal margin: since 2012, 14.5% of games end on exactly 3 points and 8.5% on 7
(nflverse schedules, 4,051 games). A normal curve around the spread puts a few percent on each
integer, so cover and win probabilities near 3 and 7 come out wrong. The design separates the
*center* (regression) from the *shape* (drive simulation).

```
team ratings, QB, injuries, rest, home/neutral, divisional
        |                                   |
  logistic regression                drive-level Monte Carlo
  (win probability)                  (score and margin distribution)
        |                                   |
        +---------- calibrated blend -------+
                          |
          + Vegas-bias term (SHAQ style)
                          |
   spread, win probability, margin distribution for the selected game
```

## Outputs

- Predicted margin (home minus away) and home win probability for every game.
- For the selected game: the full distribution of margins from the simulation (probabilities on
  every integer, key numbers visible).

## Variables

All are home minus away unless noted. "Pre-game" means built from games before this one only.

### 1. Offensive and defensive EPA ratings (Elo-style)

- Four ratings per team: pass offense, run offense, pass defense, run defense, in EPA/play. The
  regression uses the combined offense and defense ratings; the simulation uses the run/pass split.
- After each game, the rating moves toward the game's opponent-adjusted EPA/play:
  `new = old + K * (game_epa - (old + opp_rating_against))`, with K fitted (likely around 0.1-0.2 per
  game; pass ratings carry more signal, run ratings need a smaller K).
- Plays counted: runs and dropbacks with EPA; garbage time down-weighted (win probability
  outside 10-90%), as is standard for EPA ratings.
- Variables: `off_rating_diff`, `def_rating_diff` (or one net rating, compared out of sample).
- Week 1: last season's final rating regressed about 1/3 toward average. The offense part is
  adjusted when the starting QB changes, by the QB talent difference (section 4).

### 2. Home field

- `home`: 1 at the home team's stadium, 0 at a neutral site (international games, Super Bowl; 81
  games since 2012). Home edge has fallen to about 1.5 points recently; we'll check whether it
  needs a recent-season interaction.

### 3. Rest

- `rest_diff`: days since each team's last game (4 after a Thursday game, 7 normal, 13-14 after a
  bye), capped at 14 and differenced.
- Dummies for the cases with the clearest effects: short week (4 days), coming off a bye. Mini-bye
  after Thursday games is covered by the difference.

### 4. QB talent

- **Now (Jan 2027):** `talent = 0.6 x EPA per dropback + 0.4 x rushing EPA per snap`, each in standard deviations above an average starter,
  with past seasons and replacement level mixed in as below (`qb_rater`). Scrambles count as runs, kneel-downs don't. It is also the score of
  the site's QB rankings. Before, it was EPA per dropback with scrambles in it and no designed runs.
  RMSE 12.764 -> 12.748 (2019-22) and 12.597 -> 12.581 (2023 on), logit log loss .6220 -> .6215 and .6079 -> .6071; better in 6 of 8 seasons
  and in 92% of resamples, so likely but not proven. Winners picked fell from 67.3% to 66.9%.
  Left out: CPOE, sack, bad-throw and interception rates. The rankings' old weights (35/20/15/10/10/10) were worse (+.019), and weights fit to
  earlier seasons gave those four almost nothing, since EPA already holds them. Rushing shares of 35-50% do about as well as 40%.
  Leaving out sneaks (designed runs with 1 yard to go) or fading past seasons faster (.65) predicted equally well; kept simple.
  Simulator backtest: win log loss .6136 -> .6135, blended .6133 -> .6129.
- At first: EPA/dropback (shrunk), plus completion % above expectation (NGS).
- Under pressure: z-score of the QB's EPA on pressured dropbacks relative to the league. Per-play
  pressure comes only from the participation data, which nflverse posts **after each season ends**.
  So the in-season value uses prior seasons' pressured EPA, plus this season's pressure rate from
  PFR (`times_pressured` per dropback) as a rate input.
- **Dropped (Dec 2026):** CPOE and pressured-EPA z are still computed but no longer in the model. Walk-forward,
  dropping both left tuning RMSE even (12.912 vs 12.911) and improved tuning log loss (0.6274 vs 0.6279),
  holdout RMSE (12.631 vs 12.641) and holdout log loss (0.6121 vs 0.6127). Their negative coefficients were
  crediting QBs for poor accuracy and poor play under pressure. Experience stays: dropping it hurt both periods.
- Years of experience (YoE) from the players table, as a small term or as part of the prior.
- Prior from past seasons: the QB's earlier seasons, weighted by dropbacks and down-weighted by
  age of season (e.g. 0.6 per year back), make up his prior. This season's EPA updates it:
  `talent = (n * this_season + k * prior) / (n + k)`, k fitted. Only a QB with little or no NFL history
  (rookie, career backup) falls back to the **replacement-level prior**, weighted by however few
  dropbacks he has.
- Variable: `qb_diff` = starter talent difference, with the starter taken from the schedule's
  `home_qb_id`/`away_qb_id` for past games and from the injury report and depth chart for upcoming ones.

### 5. Injuries and add-backs (non-QB)

- Out for upcoming games: Out or Doubtful on the final weekly report, plus injured reserve
  or inactive on the weekly roster. Out for past games: took no snaps.
- **Tiered dummies by position group**, for players expected to start (snap share above a
  threshold in his recent games):
  - Skill: WR, TE, RB, each in tiers by production per snap (for example, WR top 12 / 13-36 / other, by
    EPA per target times target share, adjusted for snaps and games played).
  - Defense: EDGE/DL by pressures and sacks per game (a "10-sack DE" sits in the top tier),
    LB, CB and S by snaps and PFR coverage stats.
  - Tiers use the same past-season prior as the QB: a player's production per snap is his earlier
    seasons (weighted by snaps, older seasons down-weighted) updated by this season. An established
    WR1 hurt in Week 2 still counts as top tier; a rookie starts at replacement level.
  - Variables: starters out in each position-tier for each team, differenced. Each absence is weighted
    by w, the share of the team's current rating built from games he played (game j back weighs
    K(1-K)^(j-1), times CARRY per season crossed, over the last 17 games): about 1 for a player just
    hurt, near 0 for one out for months, whose absence the ratings already reflect.
- Returns and new starters: each starter who plays splits 1 - w into games he missed while on the
  team (`back_all_diff`) and games before his first game for the team (`new_all_diff`: rookies,
  signings, trades). Each is pooled over all positions. Per-tier return terms were noise (some large,
  wrong-signed) and soaked up the new-starter downgrade; pooled, a full return is worth -0.07 points
  and a new starter -0.27. Holdout RMSE 12.646, logit log loss 0.6119 (per-tier: 12.656, 0.6095;
  tuning RMSE 12.912 vs 12.891), within noise of each other.
- **Healthy rating and addbacks** (Team Rankings, `with_injuries` in `nfl/site.py`): a player's addback is LAMAR's prediction with him
  back minus the one without him, so his absence stops counting and the return term starts. Healthy adds them all up. A starting QB on
  the injury list (`hurt_qbs` in `nfl/features.py`) replaces the backup's numbers if his are better. Tested again in December 2026:
  giving a returning starter 25%, 50% or 100% of the value his absence had, for the games he missed, raised the error in both
  2019-22 (12.764 to 12.768, 12.777, 12.793) and 2023 on (12.615 to 12.619, 12.628, 12.649), so long absences keep small addbacks.
- These coefficients are small and noisy (few absences per tier), so they're fit with ridge
  shrinkage toward zero.

### 6. Divisional games

- `div_x_margin` = divisional dummy x the model's margin before this adjustment. A negative
  coefficient shrinks divisional spreads toward zero in proportion (e.g. 10%), whichever team is favored.

### 7. Vegas bias (SHAQ style)

- Per team, the recency-weighted average of (model margin - closing Vegas margin) over its earlier
  games this season, shrunk toward zero early in the season. `bias_diff` = home - away.
- Historical closing lines exist for every game (schedules `spread_line`), so unlike the NBA this
  can be fit and tested over the full training span.

## Model A: logistic regression (win probability)

- `P(home win) = logistic(b0*home + b1*off_rating_diff + b2*def_rating_diff + b3*qb_diff + b4*rest_diff
  + injuries... + div_x_margin + bias_diff)`. Ties (15 since 2012) count as half a win: the target is
  1 / 0.5 / 0, fit by maximum likelihood with a fractional outcome (equivalently, a tie is one row with
  y=1 and one with y=0, each weighted 0.5).
- A matching linear regression on margin gives the center of the spread.

## Model B: drive-level Monte Carlo (margin distribution)

Each game is simulated drive by drive, about 20,000 times.

- **Number of drives**: from both teams' pace (seconds per play, plays per drive), about 11 each.
- **Each drive, outside the red zone**: progress is driven by the offense's run and pass success
  rate and EPA/play against the defense's (the section 1 split ratings), at the team's
  early-down pass rate. Turnover and sack rates come from the offense's and defense's
  interception, fumble and pressure rates.
- **Red zone and 4th down: more granular stats**:
  - Red-zone TD rate (heavily shrunk toward league average; very noisy).
  - 4th-down go rate from the team's history versus the league's expected-go model (pbp has `go_boost`
    and similar fields), plus conversion rate.
  - Field goal make probability by distance, plus the kicker's history.
- **Volatility**: pass rate and pace raise the variance (more plays, more possessions,
  more explosive plays), and so does 4th-down aggressiveness. Both enter as inputs, not as fixed noise.
- **Game script**: the trailing team's pass rate rises late in the game, which widens the
  distribution's tails.
- **Weather/roof**: wind and cold lower passing success and field goal range for outdoor games.
- **Overtime, under the current rules** for predictions:
  - Regular season (from 2025): one 10-minute period; both teams get a possession even if the
    first one ends in a touchdown; after that, the next score wins; a tie if still level after 10 minutes.
  - Playoffs (from the 2022 postseason): 15-minute periods; both teams get a possession; repeated
    until someone wins, so no ties.
  - Backtest seasons are simulated under the rules in force at the time (2017-2024 regular season:
    10 minutes, a first-possession touchdown wins outright), so calibration is fair to history.
  - The coin toss winner and the receive/defer choice are simulated too; with both-possession rules
    teams increasingly defer, which matters for the tie and the 3-point margin share.
- Output: each team's score distribution, and from it the margin distribution, win probability and cover
  probabilities.
- Calibration: the simulated mean margin is tied to the regression's predicted margin (shift
  the drive inputs or recenter), so the simulation supplies only the shape.

## Blend

- Win probability = weighted average of the logistic regression's and the simulation's win
  probabilities, with weights fitted walk-forward (log loss). The margin distribution shown for a game is the simulation's,
  centered on the blended margin.

## Evaluation (walk-forward)

- Every season from 2019 on, predicted by models fit only on 2016 through the season before it.
- Reported for each season: margin RMSE and MAE (closing line for comparison, about 12.9 points), win probability log loss and
  Brier score, and the share of margins of exactly 3 and 7 in the simulation versus history.

## Build order

1. **Done.** `nfl/features.py`: EPA ratings, QB talent, rest, home/neutral, divisional, injury tiers;
   one row per game -> `data/nfl/processed/games.parquet`. Vegas bias needs model margins, so it's built in step 2.
   Upcoming games: injuries from the weekly report and roster (`injury_report.parquet`).
2. **Done.** `nfl/models.py`: ridge margin + stage 2 (divisional, Vegas gap), fractional logit; tuned on
   2019-2022. Holdout 2023+: RMSE 12.66 vs Vegas 12.56, log loss 0.612 vs 0.608.
3. **Done.** `nfl/simulate.py`: drive-level Monte Carlo (stage A/B multinomials, FG model, real-drive
   pools, season OT rules), tilted to LAMAR's margin; backtest -> `results/nfl/sim_backtest.csv`.
4. **Done.** `nfl/site.py` -> `app/data/nfl/*.json`; `app/nfl_pages.py`: Game Slate, Team Rankings,
   Game Simulator, About. Blend weight (logit vs simulation) is chosen walk-forward: each season uses the weight with the lowest log loss over all earlier backtest seasons (0.20 for 2026).
5. **Done.** Injury-report reader for upcoming games; GitHub Actions (`.github/workflows/nfl.yml`, about
   7:20 a.m. and 6:20 p.m. ET) runs pull -> features -> site and pushes `app/data/nfl` to main;
   `nfl/daily.py` does the same on the PC.

6. **Tested, not used (Dec 2026): clutch.** Clutch plays = last 6 minutes of the 4th quarter or OT,
   offense within 16 points (also tried: last 3 minutes within 8). Clutch change = EPA/play on clutch
   plays minus the rest. It doesn't repeat: odd/even-week split-half r -0.03 to +0.07, year-to-year
   r -0.01 to +0.10 (regular EPA/play: 0.29-0.40). Walk-forward, team and QB clutch ratings (raw and
   shrunk) made holdout RMSE worse (12.636-12.650 vs 12.631); in the drive models they raised
   out-of-sample log loss on clutch drives; weighting clutch dropbacks 0.5-3x in QB talent didn't help.
   A plain within-reach game-state flag lowered drive-level log loss, but in the full simulation backtest
   it changed game log loss by under 0.0005 and moved the share of 3-point margins further from actual,
   so it was left out. Clutch ratings are shown on the Clutch view of the site's Team Rankings (nfl/clutch.py).

8. **Done (Dec 2026): ridge team ratings and a steadier fitting target.**
   - Three ratings per team from earlier weeks only (`schedule_ratings`): closing spreads of games already played
     (`mkt_diff`), success rate (`succ_diff`) and special-teams EPA (`st_diff`).
   - The margin regressions are fit to 0.25 x final margin + 0.75 x closing spread of past games (`margin_w`): the
     spread is a much less noisy measure of the gap between two teams. A game's own spread is never an input.
   - RMSE 12.774 -> 12.690 (2019 on); tuning 12.912 -> 12.763, holdout 12.632 -> 12.614 (95% interval for the
     holdout change -0.09 to +0.06, so not proven there). Logit log loss on the holdout 0.6128 -> 0.6092.
   - Tried and left out: margin (SRS) ratings, EPA without turnovers, split pass/run ratings, home x divisional,
     Thursday games.

## Win bonus: tested, not used (Dec 2026)

Counting each win as 1 to 10 points bigger in the EPA ratings changed RMSE by less than 0.004 either way (12.690 overall). Adding a
separate margin-of-victory rating, with or without a bonus, or a wins-only rating was slightly worse (12.695 to 12.703).

## Game weights, garbage time, volatility: tested, not used (Dec 2026)

- Garbage time (plays outside 10-90% win probability count 0.25): other cutoffs and weights moved RMSE by at most 0.01, none reliably (best t = 1.4).
- Weighting games by spread, opponent quality, playoffs (1.5x) or the last regular-season week (0 or 0.5): no reliable gain.
- A game-by-game standard deviation from pass rate, plays, scoring, past misses and mismatch: no gain in win log loss (.6136 -> .6141).

## Tanking and the playoff race: tested, not used (Dec 2026)

The rest of each season was played out 3,000 times from every game day since Week 10 (coin-flip games, simplified tiebreakers) for each team's
playoff odds. Variables, home minus away: eliminated, tanking (eliminated, at least a 25% chance at a top-5 pick), in the race (5-95% odds,
Week 14 on), clinched, locked into its seed, and how much the game moves its odds of the playoffs, the bye and a top-5 pick. RMSE change
in 2019-22 / 2023 on: tanking +0.002 / +0.003; race -0.012 / -0.009, the only one that didn't raise an error in either period. The race gain
isn't reliable: t = -1.6 over both, best -1.9 of 24 versions, gone with a Week 15 or 16 start, and win log loss didn't move (-.00003).
Teams locked into a seed did play about 3.6 points worse, but there are too few such games to help (log loss rose in both periods).

## Open questions

- Tier cutoffs for WR/TE/RB and the defensive groups (proposed above; to check against the data).
- Should YoE be a separate term or only part of the QB prior?
- How fast should past seasons fade in the player priors? 0.6 per year is a starting guess, to be fitted.

## Decided

- Name: LAMAR.
- Ties count as half a win in training.
- The simulation uses the current overtime rules for predictions, and the rules in force at the time for the backtest.
- QB and skill-player talent use past seasons as their prior; replacement level only for players with little history.
