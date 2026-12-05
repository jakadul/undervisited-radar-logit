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
   out and the list is empty; below 0.985 (quiet, 2-4 breakouts) 2 picks; below 1.10 (normal,
   4-8) 5 picks; above that (viral, more than 10 breakouts) 10 picks.
2. **Features per eligible game.** One-day spikes are clipped to 2.5x the median of a 7-day
   window around them. From the clipped series: a level (median of the last 3 days), log-linear
   growth slopes over the last 7 and over all active days, the share of rising days among the
   last 8, the spike size (raw peak vs median) and fade (last day vs peak), the log favourites
   share, log session length, a launch flag (age 4 days or less) and its interactions, log drift
   and drift x growth, log age, a no-growth reach `log(30 * level / need)`, a spike-fading stump
   (the raw peak fell in the last 5 days at over 3x the earlier median, and the last day is
   already below 70% of it) and the main feature: a 30-day projection of the level growing at
   the clipped 7-day slope plus the drift, its growth rate decaying 15% a day, compared in log
   with the visits still needed (`100,000 - visits`).
3. **Two models by week kind.** L2-regularised logistic regressions (Newton's method in plain
   Python, l2 0.5) fitted in `tools/fit.py`, labelled by breakout. Weeks below viral drift are
   ranked by a model fitted only on the practice weeks below viral drift: in quiet and normal
   weeks young launches and fading spikes rarely break out, while in viral weeks they often do,
   and one shared model blurred the two. Viral weeks are ranked by a model fitted on every week
   without the spike-fading stump. The fitted means, scales and weights are constants in
   `main.py`; games are ranked by log-odds.

`tools/fit.py` prints each practice week's score by the rules' formula, a leave-one-week-out
(LOO) evaluation and an estimate of the hidden points from it: for each kind of week, the share
of its practice weeks whose LOO score clears each bar (0.2, 0.4, 0.6), weighted by the hidden
tests at that bar (6 points each: quiet 2 per bar, normal 1, viral 2), plus 5 points for each of
the 2 dead weeks when the list is empty. Every choice above was kept only when this estimate
rose without a kind of week getting worse: it went from 74 to 96 of 100 (LOO mean 0.659 to
0.750, all 12 weeks at the 0.4 bar). With 12 practice weeks this estimate is optimistic and
coarse; the hidden weeks will score lower.

## License

MIT, see [LICENSE](LICENSE).
