# Undervisited Radar — logistic ranker

[![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/jakadul/undervisited-radar-logit/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/jakadul/undervisited-radar-logit/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
For each snapshot `/input/<id>.in` it writes `/output/<id>.out` as `{"ranked": [...]}`: at most 10
games under 25,000 visits, the likeliest to reach 100,000 visits within 30 days first.

```
python3 main.py [input_dir] [output_dir]     # defaults: /input /output
python3 tools/fit.py <kit>/examples/reference [l2] [decay]
```

Python 3.13, standard library only; a snapshot takes well under 0.1 s.

## Method

1. **Week kind from platform drift.** For established games (older than 30 days, 25k+ visits)
   take the median ratio of the second half to the first half of their 14 daily visits
   (1.0 when fewer than 5 such games). Below 0.893 the week looks like one where nothing breaks
   out and the list is empty; below 0.985 (quiet) 3 picks; below 1.10 (normal) 4 picks; above
   that (viral, more than 10 breakouts) 10 picks.
2. **Features per eligible game.** One-day spikes are clipped to 2.5x the median of a 7-day
   window around them. From the clipped series: a level (median of the last 3 days), log-linear
   growth slopes over the last 7 and over all active days, the share of rising days among the
   last 8, the spike size (raw peak vs median) and fade (last day vs peak), the log favourites
   share, log session length, a launch flag (age 4 days or less) and its interactions, log drift
   and drift x growth, log age, a no-growth reach `log(30 * level / need)` and the main feature:
   a 30-day projection of the level growing at the clipped 7-day slope plus the drift, its growth
   rate decaying 15% a day, compared in log with the visits still needed (`100,000 - visits`).
3. **Model.** An L2-regularised logistic regression (Newton's method in plain Python) fitted in
   `tools/fit.py` on every eligible game of the 12 practice weeks, labelled by breakout. The
   fitted means, scales and weights are constants in `main.py`; games are ranked by log-odds.

`tools/fit.py` also prints each practice week's score by the rules' formula and a
leave-one-week-out evaluation, which chose l2 = 0.1 and a decay of 0.85
(leave-one-week-out mean 0.659, 10 of 12 weeks at the 0.4 bar).

## License

MIT, see [LICENSE](LICENSE).
