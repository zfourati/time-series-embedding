
import bisect

import numpy as np
import pandas as pd
import torch


class NightWatch:
    """Online drop detector for a daily nighttime-lights series: a drop score for each day, its online conformal p-value, an alarm when it falls to alpha.

    Vovk et al., Algorithmic Learning in a Random World (2005), https://doi.org/10.1007/b106715

    Parameters
    ----------
    score : str
    
        "logdrop": mean log1p radiance of the context minus that of the last `period` days, over the observed days.
        "chronos-pit": the observed recent days placed in the zero-shot Chronos-2 forecast from the context (probability integral transform),
        z = -Phi^-1(u) combined over the n observed days as sum(z) / sqrt(n); Ansari et al. (2025), https://arxiv.org/abs/2510.15821
    period : int
        Recent period in days.
    context_days : int or None
        Days before the recent period that the score compares it with; None: 49 for "logdrop", 364 for "chronos-pit".
    alpha : float
        Alarm level of the p-values.
    refractory : int
        Minimum number of days between two alarms.
    warmup : int
        Scored days before the first possible alarm: the p-values of the first days have too few references.
    device : str
        Where Chronos-2 runs.
    batch : int
        Days forecast together by Chronos-2.
    """

    def __init__(self, score="logdrop", period=7, context_days=None, alpha=0.01, refractory=10, warmup=364, device="cpu", batch=256):
        if score not in ("logdrop", "chronos-pit"):
            raise ValueError(f"unknown score {score!r}")
        self.score, self.period, self.alpha, self.refractory, self.warmup, self.device, self.batch = score, period, alpha, refractory, warmup, device, batch
        self.context_days = context_days or (49 if score == "logdrop" else 364)
        if score == "chronos-pit":
            from chronos import Chronos2Pipeline
            self.pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)

    def detect(self, ntl):
        """Scores, p-values and alarms of a series.

        Parameters
        ----------
        ntl : pd.Series
            Daily mean radiance, indexed by date; NaN or absent days = not observed.

        Returns
        -------
        pd.DataFrame indexed by date with columns score, pvalue, alarm (bool); NaN score before the first full window and on the days without one
        """
        scores = self.scores(ntl)
        pvalues = online_pvalues(scores.to_numpy())
        alarm = np.zeros(len(scores), bool)
        alarm[self.alarms(pvalues)] = True
        return pd.DataFrame({"score": scores, "pvalue": pvalues, "alarm": alarm}, index=scores.index)

    def scores(self, ntl):
        """Drop score of each day, from the window of the context_days + period days ending that day; see detect for ntl."""
        ntl = ntl.sort_index().asfreq("D")
        missing = ntl.isna().to_numpy()
        values = np.log1p(ntl.ffill().bfill().clip(lower=0).to_numpy(dtype=np.float32))  # last observed value on the missing days: no look-ahead
        size = self.context_days + self.period
        out = np.full(len(ntl), np.nan, np.float32)
        if len(ntl) < size:
            return pd.Series(out, index=ntl.index)
        windows = np.lib.stride_tricks.sliding_window_view(values, size)  # (days, size), window i ends on day i + size - 1
        masks = np.lib.stride_tricks.sliding_window_view(missing, size)
        if self.score == "logdrop":
            out[size - 1:] = self._logdrop(windows, masks)
        else:
            out[size - 1:] = np.concatenate([self._chronos_pit(windows[i:i + self.batch], masks[i:i + self.batch]) for i in range(0, len(windows), self.batch)])
        return pd.Series(out, index=ntl.index)

    def alarms(self, pvalues):
        """Positions of the alarms: p-value at most alpha after the warmup, then silent until it is back above alpha and refractory days have passed."""
        alarms, silent = [], False
        for t in np.flatnonzero(np.isfinite(pvalues))[self.warmup:]:
            p = pvalues[t]
            if silent and p > self.alpha and t - alarms[-1] >= self.refractory:
                silent = False
            if p <= self.alpha and not silent:
                alarms.append(t)
                silent = True
        return alarms

    def _logdrop(self, windows, masks):
        observed = ~masks
        p = self.period
        with np.errstate(invalid="ignore", divide="ignore"):  # 0 / 0 = NaN: no observed day
            before = (windows[:, :-p] * observed[:, :-p]).sum(axis=1) / observed[:, :-p].sum(axis=1)
            recent = (windows[:, -p:] * observed[:, -p:]).sum(axis=1) / observed[:, -p:].sum(axis=1)
        return before - recent

    def _chronos_pit(self, windows, masks):
        x = torch.as_tensor(np.where(masks, np.nan, windows), dtype=torch.float32)
        p, levels = self.period, self.pipeline.quantiles  # the 21 levels of Chronos-2, 0.01 to 0.99
        with torch.no_grad():
            q, _ = self.pipeline.predict_quantiles(x[:, None, :-p], prediction_length=p, quantile_levels=levels)
        q = torch.stack(q).float().cpu()[:, 0].cummax(dim=-1).values  # (days, period, levels), monotone
        recent, lv = x[:, -p:], torch.tensor(levels, dtype=torch.float32)
        i = torch.searchsorted(q.contiguous(), recent.nan_to_num(0.0)[..., None].contiguous())[..., 0].clamp(1, len(levels) - 1)
        low, high = q.gather(-1, (i - 1)[..., None])[..., 0], q.gather(-1, i[..., None])[..., 0]
        u = lv[i - 1] + (lv[i] - lv[i - 1]) * (recent - low) / (high - low).clamp(min=1e-6)  # linear beyond the extreme quantiles
        u = u.clamp(levels[0] / 2, 1 - (1 - levels[-1]) / 2)
        z = -torch.sqrt(torch.tensor(2.0)) * torch.erfinv(2 * u - 1)  # NaN on the missing days; positive when darker
        n = recent.isfinite().sum(dim=-1)
        return torch.where(n > 0, z.nansum(dim=-1) / n.clamp(min=1).sqrt(), torch.nan).numpy()


def online_pvalues(scores):
    """Online conformal p-values p_t = (1 + #{s < t : score_s >= score_t}) / (t + 1), over the earlier days with a score.

    Vovk et al., Algorithmic Learning in a Random World (2005), https://doi.org/10.1007/b106715

    Parameters
    ----------
    scores : array
        Daily scores; NaN = no score that day (no p-value, left out of the reference).
    """
    p, past = np.full(len(scores), np.nan), []  # past stays sorted
    for t, score in enumerate(scores):
        if np.isnan(score):
            continue
        if past:
            p[t] = (1 + len(past) - bisect.bisect_left(past, score)) / (len(past) + 1)
        bisect.insort(past, score)
    return p

