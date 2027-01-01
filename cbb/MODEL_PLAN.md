# SHAQ for college basketball: method, tests, limits

A linear regression of the home margin, for every game between two Division I men's teams. Seasons are named by the year they end.

## Pipeline

| File | Does |
|---|---|
| `pull.py` | Downloads possessions with lineups, box scores, rosters, schedules and closing lines; recruiting classes into `recruits.csv` |
| `prep.py` | Matches NCAA and ESPN teams and games, follows players across seasons and transfers, builds lineup stints |
| `players.py`, `chain.py` | Team ratings and player values as known before each game, 2010-11 to now |
| `models.py` | The regression, Vegas bias, volatility and walk-forward backtest (`results/cbb/backtest.csv`) |
| `rapm.py` | The Player Rankings page: box scores and RAPM for every season, one season or up to three |
| `site.py`, `live.py` | Data for the pages: daily, and every 30 minutes for lines, scores and injuries |
| `app/cbb_model.py` | The prediction itself, shared by the updaters and the Game Simulator |

## Variables (home minus away, scaled by expected pace)

- **Net rating**: margins per 100 possessions solved for every team at once (opponents and home court), pulled toward a preseason rating worth
  4 games. Half of the 3-point and free-throw luck is removed: makes above what each shooter's own career rate predicts. Garbage time counts 30%.
  A game counts 1% less for each day since it was played; the season-end rating that next year's preseason starts from counts them all alike.
- **Roster strength**: player values weighted by expected minutes. A value is a ridge RAPM centered on a prior: last season's value moved along a
  class-year curve (transfers included), or for a new player his recruiting grade (ESPN's 100-point scale, or stars) and program; then his box score.
- **Preseason rating**: last season's rating, the program's last three, and the projected roster.
- **Home court**, **strength of schedule** (average opponent rating) and **momentum** (last five games against expectations).
- **Injuries**: roster points lost to the players who are out. Teammates split the minutes by minutes x room to play more, squared, so most go to
  the bench. A regular's minutes shrink with each game he misses and return to their old level when he plays again.
- **Players in doubt** count by their chance of missing the next game. A regular who has missed 1, 2, 3 or 4 in a row plays the next one 50%, 34%, 24% or
  18% of the time (every season since 2010-11). That covers questionable players and regulars who stop playing without being listed; a questionable
  player who hasn't missed a game counts half, and a note is ignored once he has played since. `injury_notes.csv` holds news the list misses.
- A player out since before the season counts at his projected minutes when he returns.
- **Healthy** is the rating with everyone on the injury list back at his usual minutes; a player's **addback** is what the rating gains if he alone returns.
- **Vegas bias**: earlier closing lines this season minus our lines, solved by team and shrunk. The game's own line is never an input.
- **Over/under expected**: a team's average margin above or below our own (stage 1) line this season, sum / (games + 8). Its weight is negative (-.136,
  standard error .021): teams that have beaten our lines are then slightly overrated.

Volatility: log variance on expected tempo, size of the spread and games played.

## Accuracy, 2016-17 to 2025-26, each season predicted from earlier ones

| Games | SHAQ | Vegas | SHAQ winners | Vegas winners |
|---|---|---|---|---|
| All 54,343 | 11.21 | | 73.1% | |
| 37,076 with a line | 11.20 | 11.17 | 72.7% | 72.9% |

Knowing who sat out lowers these to 11.19 and 11.17.

## Tests

Error on every game from 2014-15 to 2025-26, changing one setting at a time. Final version: 11.146.

| Idea | Error |
|---|---|
| 3-point luck: none removed / 60% / all | 11.171 / 11.144 / 11.150 |
| Free-throw luck: none removed | 11.150 |
| No recruiting grades | 11.152 |
| No Vegas bias | 11.170 |
| Garbage time in full | 11.145 |
| Margins past 25 / 15 count half | 11.154 / 11.169 |
| Mismatches count less (scale 40 / 20 points) | 11.147 / 11.152 |
| Win bonus of 1 / 3 points | 11.145 / 11.145 |

3-point luck follows team quality: a team 10 points better than its opponent gains about 1.25 points a game, the home team about 0.6, in every
season. The 3P luck shown on the site leaves that out (cbb/site.py). Taking it out of the luck removed from the ratings was worse: 11.1281
against 11.1239, in all 12 seasons (quick version, rosters and preseason held fixed).

Recent games counting more in the net rating (added Dec 2026), every game from 2014-15 to 2025-26, 65,311 games:

| Weight of a game per day of age | Error | Seasons better than none (of 12) |
|---|---|---|
| 1 (none) | 11.1285 | |
| .9925 | 11.1247 | 11 |
| .99 (used) | 11.1239 | 11 |
| .985 | 11.1233 | 9 |
| .98 / .97 | 11.1239 / 11.1270 | 9 / not checked |
| .97 per game, as in the NBA | 11.1250 | 11 |
| Fading after 40 days to 60% (T-Rank's) | 11.1269 | 10 |
| .99, full pipeline | 11.1237 | 10 |
| .985, also in season-end ratings, full pipeline | 11.1417 | |

These hold rosters and preseason ratings at the undecayed run's, except the last two rows. The last one is why an
earlier test left decay out: next year's preseason is better off with the whole season.

Injured players' minutes, on 2016-17 to 2025-26 with the absences known:

| Version | Error | Seasons better than the row above (of 10) |
|---|---|---|
| Minutes rebuilt from zero after an absence; the missing ones split in proportion to teammates' own | 11.216 | |
| Old minutes back the day he returns | 11.213 | 8 |
| and the missing ones go by room to play more (used) | 11.206 | 9 |
| Extra credit for the rating built without him | no change | |

Nobody known to be out, every game from 2014-15 to 2025-26: 11.145. Expecting regulars who missed the last games to miss more: 11.137, better in all
10 seasons from 2016-17 on.

Results against similar opponents (past misses against our line, weighted by how alike that opponent and this one are in style and net rating), 2016-17 on: error
falls by up to .005, but with a negative sign, and it falls as much with opponents matched at random or with a plain average of every past game. On top of
that average, similarity is worth less than .001, no more than random matches. Not used. The plain average is (Over/under expected, above): it lowers
error by .005 in 2016-17 to 2020-21 and .004 since, better in 9 of 11 seasons.

Rest days added nothing. Teams' 3-point share doesn't predict volatility (t = 0.25), unlike in the NBA.

## Limits

- Settings were picked on the same seasons they're scored on, so the numbers are slightly flattering. The box-score weights use only 2010-11 to 2014-15.
- There are no past injury reports. The injuries coefficient comes from regulars who actually sat out, and the accuracy above only expects
  absences from games already missed.
- Covers' injury list is unofficial: colleges don't have to report for most games.
- ESPN's archive has no closing lines for 2023-24 and 2024-25. About 50 flipped favorites a season (mostly before 2020-21) are corrected.
- A new season appears on the site the morning after its first games.
