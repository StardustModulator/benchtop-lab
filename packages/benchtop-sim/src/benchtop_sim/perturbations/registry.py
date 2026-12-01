# SPDX-FileCopyrightText: 2026 Benchtop Lab contributors
# SPDX-License-Identifier: Apache-2.0
"""Every perturbation family by name, and the `family:severity` spec strings suites and reports use.

A **spec** names one family at one severity: `"lighting:2"`, `"object_mass:3"`. Grader suites write it as a
string or as a mapping (`{family: object_mass, severity: 2}`), and report cards print it back; both forms
parse to the same `PerturbationSpec`, and `str(spec)` round-trips.

Examples:
    >>> spec = PerturbationSpec.parse("object_mass:2")
    >>> spec
    PerturbationSpec(family='object_mass', severity=2)
    >>> str(spec)
    'object_mass:2'
    >>> make_perturbation({"family": "latency", "severity": 3})
    Latency(severity=3)
    >>> make_perturbation("friction:1").spec
    'friction:1'
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import numpy as np

from benchtop_sim.perturbations.action_noise import ActionNoise
from benchtop_sim.perturbations.base import SEVERITIES, Perturbation
from benchtop_sim.perturbations.camera_pose import CameraPose
from benchtop_sim.perturbations.distractors import Distractors
from benchtop_sim.perturbations.friction import Friction
from benchtop_sim.perturbations.latency import Latency
from benchtop_sim.perturbations.lighting import Lighting
from benchtop_sim.perturbations.object_mass import ObjectMass
from benchtop_sim.perturbations.textures import Textures

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "FAMILIES",
    "PHYSICAL_FAMILIES",
    "VISUAL_FAMILIES",
    "PerturbationSpec",
    "all_specs",
    "make_perturbation",
]

VISUAL_FAMILIES: Final[tuple[type[Perturbation], ...]] = (Lighting, CameraPose, Distractors, Textures)
"""The families that change only what the cameras see."""

PHYSICAL_FAMILIES: Final[tuple[type[Perturbation], ...]] = (ObjectMass, Friction, ActionNoise, Latency)
"""The families that change the dynamics: the model's masses or friction, or the actions the arm receives."""

FAMILIES: Final[Mapping[str, type[Perturbation]]] = MappingProxyType(
    {family.family: family for family in (*VISUAL_FAMILIES, *PHYSICAL_FAMILIES)}
)
"""Every family by name, in the order of PLAN §6.4 (visual first)."""

# No zero padding (`lighting:02`), so every accepted string is the canonical one `str(spec)` prints.
_SPEC = re.compile(r"(?P<family>[a-z][a-z0-9_]*):(?P<severity>0|[1-9][0-9]*)")
_KEYS: Final[frozenset[str]] = frozenset({"family", "severity"})


def _unknown_family(family: str, given: object) -> ValueError:
    close = difflib.get_close_matches(family, list(FAMILIES), n=1)
    if not close and family:  # a part of a name: "mass", "noise", "camera"
        close = [name for name in FAMILIES if family in name.split("_")]
    hint = f" Did you mean {close[0]!r}?" if close else ""
    where = "" if given == family else f" in {given!r}"
    return ValueError(
        f"Unknown perturbation family {family!r}{where}.{hint} Families: {', '.join(FAMILIES)}."
    )


_FAMILY_NAME = re.compile(r"[a-z][a-z0-9_]*")


def _example(text: str) -> str:
    family = text.strip().split(":", 1)[0].strip().lower().replace("-", "_")
    return f"{family}:2" if family in FAMILIES else "lighting:2"


def _why_unreadable(text: str) -> str:
    """The most likely mistake in a spec that does not match `family:severity`."""
    family, colon, severity = text.partition(":")
    mistakes = (  # checked in order; the first that applies is the most likely cause
        (not text, "it is empty"),
        (not colon, "there is no ':severity' part"),
        (family != family.strip() or severity != severity.strip(), "there is a space around the colon"),
        (family != family.lower(), "family names are lower case"),
        (
            not _FAMILY_NAME.fullmatch(family),
            "family names use lower-case letters, digits and underscores, starting with a letter",
        ),
        (severity.isdigit() and severity.startswith("0"), "the severity has a leading zero"),
        (severity.startswith("-") and severity[1:].isdigit(), "the severity is negative"),
        (not severity, "the severity is missing"),
    )
    return next((why for applies, why in mistakes if applies), "the severity must be a whole number")


@dataclass(frozen=True, slots=True)
class PerturbationSpec:
    """One family at one severity, as suites and reports name it.

    Attributes:
        family: A name in `FAMILIES`, e.g. `"lighting"`.
        severity: 1 (mild), 2 (moderate) or 3 (strong).

    Raises:
        ValueError: If the family is unknown or the severity is not 1, 2 or 3.
    """

    family: str
    severity: int

    def __post_init__(self) -> None:
        family: object = self.family  # checked at run time too: suite files may hold anything
        if not isinstance(family, str) or family not in FAMILIES:
            raise _unknown_family(str(family), family)
        severity: object = self.severity
        valid = isinstance(severity, int | np.integer) and not isinstance(severity, bool)
        if not valid or severity not in SEVERITIES:
            raise ValueError(
                f"Perturbation {self.family!r}: severity must be 1, 2 or 3 (mild, moderate, strong), "
                f"got {self.severity!r}; e.g. '{self.family}:2'."
            )
        object.__setattr__(self, "severity", int(severity))

    def __str__(self) -> str:
        return f"{self.family}:{self.severity}"

    @classmethod
    def parse(cls, text: str) -> PerturbationSpec:
        """Read a `family:severity` string such as `"lighting:2"` (surrounding spaces are ignored).

        Args:
            text: The spec.

        Returns:
            The spec.

        Raises:
            ValueError: If the text is not `family:severity`, the family is unknown, or the severity is not
                1, 2 or 3. The message names what was wrong and shows a valid spec.
        """
        if not isinstance(text, str):
            raise TypeError(
                f"A perturbation spec is a string such as 'lighting:2', got {type(text).__name__}."
            )
        match = _SPEC.fullmatch(text.strip())
        if match is None:
            raise ValueError(
                f"Cannot read perturbation spec {text!r}: {_why_unreadable(text.strip())}. Write it as "
                f"family:severity with a severity of 1, 2 or 3, e.g. '{_example(text)}'. "
                f"Families: {', '.join(FAMILIES)}."
            )
        family = match["family"]
        if family not in FAMILIES:
            raise _unknown_family(family, text)
        return cls(family, int(match["severity"]))

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> PerturbationSpec:
        """Read `{"family": ..., "severity": ...}`, the form a suite file uses.

        Args:
            mapping: Exactly the keys `family` (a string) and `severity` (1, 2 or 3).

        Returns:
            The spec.

        Raises:
            ValueError: If keys are missing or extra, or the values are invalid.
        """
        keys = set(mapping)
        if len(keys) == 1 and next(iter(keys)) in FAMILIES:  # YAML read `lighting: 2` as {lighting: 2}
            name = next(iter(keys))
            value = mapping[name]
            raise ValueError(
                f"Got the mapping {{{name}: {value}}}: YAML reads `{name}: {value}` (a space after the "
                f"colon) as a mapping. Write '{name}:{value}' with no space, or "
                f"{{family: {name}, severity: {value}}}."
            )
        if keys != _KEYS:
            missing, extra = sorted(_KEYS - keys), sorted(keys - _KEYS)
            raise ValueError(
                f"A perturbation mapping needs exactly the keys family and severity (missing {missing}, "
                f"unexpected {extra}); e.g. {{family: object_mass, severity: 2}}."
            )
        family, severity = mapping["family"], mapping["severity"]
        if not isinstance(family, str):
            raise ValueError(f"Perturbation `family` must be a string such as 'lighting', got {family!r}.")
        return cls(family, severity)  # type: ignore[arg-type]  # checked in __post_init__

    @classmethod
    def of(cls, perturbation: Perturbation) -> PerturbationSpec:
        """The spec of a perturbation object (its family must be registered).

        Raises:
            ValueError: If the perturbation's family is not in `FAMILIES`.
        """
        return cls(perturbation.family, perturbation.severity)

    @property
    def family_class(self) -> type[Perturbation]:
        """The family's `Perturbation` subclass."""
        return FAMILIES[self.family]

    def build(self) -> Perturbation:
        """A new perturbation object for this spec (one per environment: it keeps per-episode state)."""
        return self.family_class(self.severity)


def make_perturbation(spec: str | Mapping[str, object] | PerturbationSpec) -> Perturbation:
    """Build a perturbation from a spec string, a suite mapping or a `PerturbationSpec`.

    Args:
        spec: `"lighting:2"`, `{"family": "lighting", "severity": 2}` or `PerturbationSpec("lighting", 2)`.

    Returns:
        A new perturbation, ready to pass to `BenchtopEnv(..., perturbation=...)`.

    Raises:
        ValueError: If the spec is malformed, the family unknown or the severity not 1, 2 or 3.
        TypeError: If `spec` is none of the accepted types.
    """
    if isinstance(spec, PerturbationSpec):
        return spec.build()
    if isinstance(spec, str):
        return PerturbationSpec.parse(spec).build()
    if isinstance(spec, Mapping):
        return PerturbationSpec.from_mapping(spec).build()
    raise TypeError(
        "make_perturbation() takes a spec string such as 'lighting:2', a mapping "
        f"{{'family': ..., 'severity': ...}} or a PerturbationSpec; got {type(spec).__name__}."
    )


def all_specs() -> Iterator[PerturbationSpec]:
    """Every family at every severity, families in `FAMILIES` order (for sweeps and robustness charts)."""
    for family in FAMILIES:
        for severity in SEVERITIES:
            yield PerturbationSpec(family, severity)
