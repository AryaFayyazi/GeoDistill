"""Spend meter with the long-prompt rate card (added 2026-12-08 after the CX read ran out of credit).

The first meter (kit/verdictgate.SpendCap, used by CL, CT, CX) priced every request at the short-prompt rate.
Claude Haiku 5.5 bills a request whose prompt is longer than 100K tokens at 5x that rate
($0.50 / $2.50 per MTok instead of $0.10 / $0.50; cache writes 1.25x and cache reads 0.1x of the input rate
either way). The CX records had 17 such prompts among the 1,188 read calls, so the ledger under-counted.
Files cited by locks are not changed; future paid reads use LCMeter.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo_cl as CL  # noqa: E402

LONG = {"claude-haiku-5-5": (100_000, 0.50, 2.50)}   # model -> (prompt-token threshold, USD/MTok in, out above it)


class LCMeter(CL.Meter):
    def __init__(self, cap, model, ledger=None, margin=1.0):
        pi, po = CL.PRICE[model]
        super().__init__(cap, pi, po, ledger=ledger)
        self.base = (self.pi, self.po)
        self.long = LONG.get(model)
        self.margin = float(margin)          # extra safety factor on every charge (e.g. 1.1)
        self.n_long = 0

    def charge(self, u):
        cw = getattr(u, "cache_creation_input_tokens", 0) or 0
        cr = getattr(u, "cache_read_input_tokens", 0) or 0
        prompt = u.input_tokens + cw + cr
        if self.long and prompt > self.long[0]:
            self.pi, self.po = self.long[1] / 1e6, self.long[2] / 1e6
            self.n_long += 1
        else:
            self.pi, self.po = self.base
        before = self.spent
        super().charge(u)
        self.spent = before + (self.spent - before) * self.margin
        if self.ledger:
            self.ledger.write_text(CL.json.dumps({"spent": self.spent, "cap": self.cap, "n_long": self.n_long}))
