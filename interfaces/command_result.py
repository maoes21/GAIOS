
from dataclasses import dataclass


@dataclass(frozen=True)
class CommandResult:
    output: str
    should_exit: bool = False
