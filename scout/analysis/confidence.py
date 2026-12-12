"""One confidence rule for every figure, keyed on how many postings it rests on."""

from scout import config
from scout.schemas import Confidence

_LEVELS: list[Confidence] = ["Low", "Medium", "High"]


def confidence_for(n: int, *, scope_widened: bool = False, mixed: bool = False) -> tuple[Confidence, str]:
    high, medium = config.HIGH_CONFIDENCE_N, config.MEDIUM_CONFIDENCE_N
    if n >= high:
        level, band = 2, f"{high} or more gives roughly a +/-10 point margin on a share"
    elif n >= medium:
        level, band = 1, f"{medium} to {high - 1} gives roughly a +/-18 point margin on a share"
    else:
        level, band = 0, f"fewer than {medium} is too few for a dependable share"
    reasons = []
    if scope_widened:
        reasons.append("the search was widened beyond the requested location")
    if mixed:
        reasons.append("pay in these postings varies widely")
    label = _LEVELS[max(0, level - len(reasons))]
    if not reasons:
        return label, f"Rests on {n:,} postings: {band}."
    if level == 0:  # already Low: nothing to lower, but the caveat still matters
        return label, f"Rests on {n:,} postings: {band}; also, {' and '.join(reasons)}."
    steps = "one level" if len(reasons) == 1 else "two levels"
    return label, f"{n:,} postings would rate {_LEVELS[level]} ({band}), lowered {steps} because {' and '.join(reasons)}."
