# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What the LoopModel parameter search chose, and why."""

from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Ranked:
  params: dict          #: the searched parameters, resolved
  score: float          #: tier-0 cycles per trip, what the ranking is on
  vgpr: int = 0
  units: int = 0        #: units both operands load per trip
  copies: int = 1       #: steady-body copies
  overlap: Optional[float] = None  #: tier 0 without the landing bound; None: the score

  def key(self):
    """The ranking; a sort on it is stable, so candidates tied on every count keep their
    tier-0 order."""
    return (self.score, self.score if self.overlap is None else self.overlap, self.units,
            self.copies)


@dataclass
class AutoResult:
  winner: Optional[Ranked]
  ranked: List[Ranked] = field(default_factory=list)     #: best first
  rejected: Counter = field(default_factory=Counter)      #: {stage: count}
  examples: dict = field(default_factory=dict)            #: {stage: one reason}
  searched: int = 0
  splitPairs: int = 0   #: TDM split pairs searched, Solution's refusals included
  seconds: float = 0.0
  emitCap: Optional[int] = None  #: the emit cap, when it ended the acceptance short of N

  def everySplitRefused(self) -> bool:
    """Whether Solution refused every split pair's starting derivation: then the config itself
    is what Solution refuses, and its own reason is the answer."""
    return self.splitPairs > 0 and self.rejected.get("split", 0) == self.splitPairs

  def reason(self) -> str:
    """Why nothing was chosen -- the most common refusal, with one example of it."""
    if not self.rejected:
      return "LoopModelAutoSelect found no candidate"
    stage, count = self.rejected.most_common(1)[0]
    return ("LoopModelAutoSelect: none of %d candidate(s) is buildable; most were refused at %s "
            "(%d), e.g. %s%s" % (self.searched, stage, count, self.examples.get(stage, ""),
                                 self.capNote()))

  def capNote(self) -> str:
    """Says that the emit cap ended the acceptance, or nothing."""
    if self.emitCap is None:
      return ""
    return "; stopped at the cap of %d emits" % self.emitCap

  def summary(self, top=5) -> str:
    lines = ["LoopModelAutoSelect: %d candidate(s) in %.1fs, refused %s%s"
             % (self.searched, self.seconds, dict(self.rejected), self.capNote())]
    for index, item in enumerate(self.ranked[:top]):
      lines.append("  %s%d. %s  vgpr=%d units=%d copies=%d  tier0=%.0f"
                   % ("*" if item is self.winner else " ", index + 1,
                      " ".join("%s=%s" % kv for kv in sorted(item.params.items())), item.vgpr,
                      item.units, item.copies, item.score))
    return "\n".join(lines)
