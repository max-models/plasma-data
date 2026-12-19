r"""openPMD files of plasma-data's markers, for the codes that read openPMD.

`openPMD <https://www.openpmd.org>`_ is the file standard of WarpX, ImpactX, PIConGPU
and other particle-in-cell and tracking codes. This module writes plasma-data's two marker
layouts as openPMD 1.1.0 particle species in HDF5, and reads them back:

- :func:`beam_markers_to_openpmd` and :func:`beam_markers_from_openpmd`: beam markers
  (:mod:`plasma_data.beam_markers`), one openPMD species per charge state, in one iteration;
- :func:`samples_to_openpmd` and :func:`samples_from_openpmd`: the marker samples of the
  output layout (``sample_*`` on ``(t, species, sample)``, :mod:`plasma_data.output`), one
  openPMD species per species and one iteration per record of ``t``;
- :func:`beam_markers_to_impactx` and :func:`beam_markers_from_impactx`: beam markers in
  the layout ImpactX loads a beam from and writes its beam monitors in (the phase space
  relative to a reference particle, normalised momenta), the hand-off to ImpactX and
  back.

The files are written with h5py (``uv pip install "plasma-data[openpmd]"``), with no
dependency on openPMD-api; ADIOS2 files are made from them with openPMD-api's
``openpmd-pipe``. Only particles go to openPMD: the meshes of the output layout stay
netCDF.

**Records.** Every species has ``position`` (m) with a zero ``positionOffset``,
``momentum`` (kg m/s), ``weighting`` (real particles per macroparticle), ``charge``
(C) and ``mass`` (kg) per real particle as constant records, and ``id`` where the
markers have one. The momentum is the physical momentum $\mathbf p = \gamma m
\mathbf v$ whatever the kinetics of the layout, so that a reader that takes the
velocity from it (plasma-plots, openPMD-viewer, the tracking codes) gets the
velocity back; the readers here invert it with $\mathbf v = \mathbf p / (m \sqrt{1 +
(|\mathbf p| / m c)^2})$, which returns the velocity to rounding.

**Beam markers** stand for streams of particles (``weight`` in particles per second),
openPMD macroparticles for numbers of particles. ``weighting`` is the number of
particles that pass in ``duration`` (default 1 s), ``weight * duration``; the record
``rate`` keeps the particles per second, and ``id`` the marker's place in the dataset,
so that the reader restores the markers in their order. A charge state is a species
named by its charge number (``beam_minus``, ``beam_neutral``, ``beam_plus``,
``beam_2plus``) with the state's name in its ``chargeState`` attribute; ``beamlet``
is a record of its own.

**The layouts' attributes** (``Conventions``, ``frame``, ``kinetics``, ``mass``,
``states``, ``placement_*``, provenance, ...) are attributes of the file's root, next
to openPMD's own; the readers restore them, so a round trip returns the dataset. The
mass of each charge state is its species' ``mass`` record (the beam markers carry one
mass per state); the root's ``mass`` only fills in the states without a species.

Examples
--------
>>> import plasma_data
>>> from plasma_data.openpmd import beam_markers_to_openpmd, beam_markers_from_openpmd
>>> markers = plasma_data.read_beam_markers("lebt_exit.nc")
>>> beam_markers_to_openpmd(markers, "lebt_exit.h5", species="H")
>>> beam_markers_from_openpmd("lebt_exit.h5")
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scope_profiler as sp

from plasma_data._common import AXES, FormatError
from plasma_data._lazy import lazy_module
from plasma_data._profiling import PROFILE_TAGS
from plasma_data.beam_markers import (
    beam_markers,
    check_beam_markers,
    marker_mass,
    state_mass,
)
from plasma_data.output import FORMAT, check

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = [
    "ELEMENTARY_CHARGE",
    "IMPACTX_SPECIES",
    "OPENPMD_VERSION",
    "beam_markers_from_impactx",
    "beam_markers_from_openpmd",
    "beam_markers_to_impactx",
    "beam_markers_to_openpmd",
    "charge_number",
    "samples_from_openpmd",
    "samples_to_openpmd",
]

#: The version of the openPMD standard the files follow.
OPENPMD_VERSION = "1.1.0"

#: The elementary charge, C.
ELEMENTARY_CHARGE = 1.602176634e-19

_SPEED_OF_LIGHT = 299792458.0
_BASE_PATH = "/data/%T/"
_PARTICLES = "particles"

#: The powers of (length, mass, time, current, temperature, amount, luminosity).
_DIMENSIONS = {
    "position": (1, 0, 0, 0, 0, 0, 0),
    "momentum": (1, 1, -1, 0, 0, 0, 0),
    "charge": (0, 0, 1, 1, 0, 0, 0),
    "mass": (0, 1, 0, 0, 0, 0, 0),
    "rate": (0, 0, -1, 0, 0, 0, 0),
}
#: ``(macroWeighted, weightingPower)`` of each record: a per-particle quantity has
#: ``(0, 1)``, a per-macroparticle one ``(1, 1)``, a label ``(0, 0)``.
_WEIGHTING = {
    "position": (0, 0.0),
    "positionOffset": (0, 0.0),
    "momentum": (0, 1.0),
    "charge": (0, 1.0),
    "mass": (0, 1.0),
    "weighting": (1, 1.0),
    "rate": (1, 1.0),
}

#: The attributes of the file's root that openPMD defines; the others are the layout's.
_OPENPMD_ROOT = (
    "openPMD",
    "openPMDextension",
    "basePath",
    "meshesPath",
    "particlesPath",
    "iterationEncoding",
    "iterationFormat",
    "author",
    "software",
    "softwareVersion",
    "softwareDependencies",
    "machine",
    "date",
    "comment",
)
#: The attributes of the root this module adds for its own readers.
_OWN_ROOT = (
    "markerDuration",
    "sampleCount",
    "sampleDims",
    "speciesNames",
    "stateCharges",
)


def _h5py():
    """Return h5py, or say how to install it."""
    try:
        import h5py
    except ImportError as error:  # pragma: no cover - h5py is in the test extra
        raise ImportError(
            'openPMD files need h5py: uv pip install "plasma-data[openpmd]"'
        ) from error
    return h5py


def charge_number(state: str) -> int:
    """Return the charge number of a charge-state name.

    Parameters
    ----------
    state : str
        ``"-"``, ``"0"``, ``"+"``, or a number with a sign before or after it
        (``"2+"``, ``"+2"``, ``"-1"``).

    Returns
    -------
    int
        The charge in units of the elementary charge.

    Raises
    ------
    ValueError
        When the name is none of these; pass ``charges`` to the writer then.
    """
    text = str(state).strip()
    if text in ("-", "+"):
        return -1 if text == "-" else 1
    match = re.fullmatch(r"([+-]?)(\d+)([+-]?)", text)
    if match is None or (match.group(1) and match.group(3)):
        raise ValueError(
            f"cannot tell the charge of the state {state!r}; pass charges={{state: number}}"
        )
    sign = match.group(1) or match.group(3) or "+"
    return int(match.group(2)) * (-1 if sign == "-" else 1)


def _species_suffix(number: int) -> str:
    """Return ``neutral``, ``plus``, ``minus``, ``2plus``, ... for a charge number."""
    if number == 0:
        return "neutral"
    word = "plus" if number > 0 else "minus"
    return word if abs(number) == 1 else f"{abs(number)}{word}"


def _attribute(value: Any) -> Any:
    """Return ``value`` as an HDF5 attribute: strings as fixed-length bytes."""
    if isinstance(value, str):
        return np.bytes_(value.encode())
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.dtype.kind in "USO":
            return np.array([str(item).encode() for item in array.reshape(-1)])
        return array
    return value


def _value(value: Any) -> Any:
    """Return an HDF5 attribute as Python: bytes as ``str``, arrays of them as lists."""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode()
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "SO":
            return [_value(item) for item in value.reshape(-1)]
        if value.shape == ():
            return value[()].item()
        return value
    if isinstance(value, np.generic):
        return value.item()
    return value


def _velocity(momentum: np.ndarray, mass: float | np.ndarray) -> np.ndarray:
    """Return the velocity ``(k, n)`` of the momentum ``(k, n)`` (all components)."""
    with np.errstate(invalid="ignore"):
        scaled = momentum / (mass * _SPEED_OF_LIGHT)
        gamma = np.sqrt(1.0 + np.sum(scaled**2, axis=0))
        return momentum / (mass * gamma)


def _momentum(velocity: np.ndarray, mass: float | np.ndarray) -> np.ndarray:
    """Return the momentum ``gamma m v`` ``(k, n)`` of the velocity ``(k, n)``."""
    speed2 = np.sum(velocity**2, axis=0)
    if np.any(speed2 >= _SPEED_OF_LIGHT**2):
        raise ValueError("a marker moves at the speed of light or faster")
    return mass * velocity / np.sqrt(1.0 - speed2 / _SPEED_OF_LIGHT**2)


def _root(h5, attrs: Mapping[str, Any], own: Mapping[str, Any]) -> None:
    """Write openPMD's root attributes, the layout's ``attrs`` and this module's ``own``."""
    from plasma_data import __version__

    h5.attrs["openPMD"] = _attribute(OPENPMD_VERSION)
    h5.attrs["openPMDextension"] = np.uint32(0)
    h5.attrs["basePath"] = _attribute(_BASE_PATH)
    h5.attrs["particlesPath"] = _attribute(f"{_PARTICLES}/")
    h5.attrs["iterationEncoding"] = _attribute("groupBased")
    h5.attrs["iterationFormat"] = _attribute(_BASE_PATH)
    h5.attrs["software"] = _attribute("plasma-data")
    h5.attrs["softwareVersion"] = _attribute(__version__)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S %z")
    h5.attrs["date"] = _attribute(now)
    for key, value in {**attrs, **own}.items():
        if key in _OPENPMD_ROOT:
            raise FormatError(f"the attribute {key!r} is openPMD's own")
        h5.attrs[key] = _attribute(value)


def _iteration(h5, number: int, time: float, dt: float):
    """Create the group of an iteration with its time attributes."""
    group = h5.create_group(_BASE_PATH.replace("%T", str(number)))
    group.attrs["time"] = float(time)
    group.attrs["dt"] = float(dt)
    group.attrs["timeUnitSI"] = 1.0
    return group


def _record_attributes(item, name: str) -> None:
    """Set the attributes every particle record has."""
    item.attrs["unitDimension"] = np.asarray(
        _DIMENSIONS.get(name, (0,) * 7), dtype=float
    )
    item.attrs["timeOffset"] = np.float32(0.0)
    weighted, power = _WEIGHTING.get(name, (0, 0.0))
    item.attrs["macroWeighted"] = np.uint32(weighted)
    item.attrs["weightingPower"] = float(power)


def _scalar(species, name: str, values: np.ndarray) -> None:
    """Write a scalar record ``name`` as a dataset."""
    dataset = species.create_dataset(name, data=values)
    _record_attributes(dataset, name)
    dataset.attrs["unitSI"] = 1.0


def _constant(species, name: str, value: float, count: int) -> None:
    """Write a scalar record ``name`` of one value for every particle."""
    group = species.create_group(name)
    _record_attributes(group, name)
    group.attrs["value"] = float(value)
    group.attrs["shape"] = np.array([count], dtype=np.uint64)
    group.attrs["unitSI"] = 1.0


def _vector(
    species,
    name: str,
    components: Sequence[str],
    values: np.ndarray | None,
    count: int,
) -> None:
    """Write a vector record ``name``: one dataset per component, or zeros if ``None``."""
    group = species.create_group(name)
    _record_attributes(group, name)
    for k, component in enumerate(components):
        if values is None:
            item = group.create_group(component)
            item.attrs["value"] = 0.0
            item.attrs["shape"] = np.array([count], dtype=np.uint64)
        else:
            item = group.create_dataset(component, data=values[k])
        item.attrs["unitSI"] = 1.0


def _write_species(
    particles,
    name: str,
    *,
    position: np.ndarray,
    position_names: Sequence[str],
    momentum: np.ndarray | None,
    momentum_names: Sequence[str],
    weighting: np.ndarray,
    charge: float,
    mass: float,
    extra: Mapping[str, np.ndarray],
    attrs: Mapping[str, Any] | None = None,
):
    """Write one species: the standard records and the ``extra`` scalar records."""
    species = particles.create_group(name)
    count = int(weighting.size)
    _vector(species, "position", position_names, position, count)
    offset = species.create_group("positionOffset")
    _record_attributes(offset, "positionOffset")
    offset.attrs["unitDimension"] = np.asarray(_DIMENSIONS["position"], dtype=float)
    for component in position_names:
        item = offset.create_group(component)
        item.attrs["value"] = 0.0
        item.attrs["shape"] = np.array([count], dtype=np.uint64)
        item.attrs["unitSI"] = 1.0
    _vector(species, "momentum", momentum_names, momentum, count)
    _scalar(species, "weighting", weighting)
    _constant(species, "charge", charge, count)
    _constant(species, "mass", mass, count)
    for key, values in extra.items():
        _scalar(species, key, values)
    for key, value in (attrs or {}).items():
        species.attrs[key] = _attribute(value)
    return species


def _read_component(item, count: int) -> np.ndarray:
    """Return a record component's values in SI: a dataset, or a constant group."""
    unit = float(item.attrs.get("unitSI", 1.0))
    if "value" in item.attrs:
        return np.full(count, float(np.asarray(item.attrs["value"])) * unit)
    values = np.asarray(item[()])
    if unit != 1.0:
        return values.astype(float) * unit
    return values


def _count(species) -> int:
    """Return the number of particles of a species group."""
    h5py = _h5py()
    for key in ("weighting", "position", "momentum", "id"):
        if key not in species:
            continue
        item = species[key]
        if isinstance(item, h5py.Dataset):
            return int(np.asarray(item.shape).prod())
        if "shape" in item.attrs:
            return int(np.prod(item.attrs["shape"]))
        for component in item.values():
            if isinstance(component, h5py.Dataset):
                return int(np.asarray(component.shape).prod())
            return int(np.prod(component.attrs["shape"]))
    raise FormatError(f"{species.name}: no weighting, position, momentum or id")


def _read_vector(species, name: str, count: int) -> dict[str, np.ndarray]:
    """Return ``{component: values}`` of a vector record (``{}`` if missing)."""
    if name not in species:
        return {}
    return {c: _read_component(species[name][c], count) for c in species[name]}


def _read_scalar(species, name: str, count: int) -> np.ndarray | None:
    """Return the values of a scalar record, or ``None`` if missing."""
    if name not in species:
        return None
    return _read_component(species[name], count)


def _read_species(species) -> dict[str, Any]:
    """Return the records of a species: positions with offsets, momenta, the scalars."""
    count = _count(species)
    position = _read_vector(species, "position", count)
    offset = _read_vector(species, "positionOffset", count)
    position = {c: v.astype(float) + offset.get(c, 0.0) for c, v in position.items()}
    momentum = _read_vector(species, "momentum", count)
    mass = _read_scalar(species, "mass", count)
    if mass is None:
        raise FormatError(f"{species.name}: no mass")
    weighting = _read_scalar(species, "weighting", count)
    return {
        "count": count,
        "position": position,
        "momentum": momentum,
        "mass": np.asarray(mass, dtype=float),
        "charge": _read_scalar(species, "charge", count),
        "weighting": None if weighting is None else weighting.astype(float),
        "id": _read_scalar(species, "id", count),
        "rate": _read_scalar(species, "rate", count),
        "beamlet": _read_scalar(species, "beamlet", count),
        "attrs": {key: _value(value) for key, value in species.attrs.items()},
    }


def _iterations(h5) -> list[int]:
    """Return the iteration numbers of a group-based openPMD file, in order."""
    encoding = _value(h5.attrs.get("iterationEncoding", "groupBased"))
    if encoding != "groupBased":
        raise FormatError(
            f"{h5.filename}: iteration encoding {encoding!r}; only group-based files "
            "are read here (openpmd-pipe converts the others)"
        )
    base = _value(h5.attrs.get("basePath", _BASE_PATH))
    root = base.split("%T")[0]
    numbers = sorted(int(name) for name in h5.get(root, {}) if str(name).isdigit())
    if not numbers:
        raise FormatError(f"{h5.filename} holds no iterations")
    return numbers


def _open_iteration(h5, iteration: int | None) -> tuple[int, Any]:
    """Return the number and group of an iteration (default: the only or last one)."""
    if "openPMD" not in h5.attrs:
        raise FormatError(
            f"{h5.filename} is not an openPMD file (no openPMD attribute)"
        )
    numbers = _iterations(h5)
    if iteration is None:
        number = numbers[-1]
    elif iteration in numbers:
        number = int(iteration)
    elif iteration < 0 and -iteration <= len(numbers):
        number = numbers[iteration]
    else:
        raise KeyError(f"no iteration {iteration}; the file has {numbers}")
    base = _value(h5.attrs.get("basePath", _BASE_PATH))
    return number, h5[base.replace("%T", str(number))]


def _particles(h5, group):
    """Return the particles group of an iteration (``None`` if it has none)."""
    path = _value(h5.attrs.get("particlesPath", f"{_PARTICLES}/")).rstrip("/")
    return group.get(path)


def _layout_attributes(h5) -> dict[str, Any]:
    """Return the root attributes that are not openPMD's or this module's own."""
    return {
        key: _value(value)
        for key, value in h5.attrs.items()
        if key not in _OPENPMD_ROOT and key not in _OWN_ROOT
    }


def _charge_numbers(states: Sequence[str], charges: Mapping[str, int] | None) -> dict:
    """Return ``{state: charge number}``, from ``charges`` or the names."""
    numbers = {s: (charges or {}).get(s, None) for s in states}
    numbers = {s: charge_number(s) if n is None else int(n) for s, n in numbers.items()}
    if len(set(numbers.values())) != len(numbers):
        raise FormatError(f"two charge states have the same charge: {numbers}")
    return numbers


@sp.profile("plasma_data.beam_markers_to_openpmd", tags=PROFILE_TAGS)
def beam_markers_to_openpmd(
    ds: xr.Dataset,
    path: str | Path,
    *,
    species: str = "beam",
    duration: float = 1.0,
    charges: Mapping[str, int] | None = None,
) -> Path:
    """Write beam markers to the openPMD file ``path``, one species per charge state.

    Parameters
    ----------
    ds : xarray.Dataset
        Beam markers (:func:`plasma_data.beam_markers`).
    path : str or Path
        The HDF5 file (``.h5``).
    species : str
        The start of the species' names: ``<species>_plus``, ``<species>_neutral``,
        ...
    duration : float
        The time the markers' streams stand for, s: the ``weighting`` of a marker is
        the number of particles that pass in it, ``weight * duration``.
    charges : mapping of str to int, optional
        The charge number of each state, where :func:`charge_number` cannot read it
        from the state's name.

    Returns
    -------
    Path
        The path written.

    Raises
    ------
    FormatError
        When the markers do not follow the layout, or two states have one charge.
    """
    h5py = _h5py()
    path = Path(path)
    markers = check_beam_markers(ds)
    if not duration > 0.0:
        raise ValueError(f"duration is {duration}, expected a positive time in s")
    states = [str(name) for name in markers.attrs["states"]]
    numbers = _charge_numbers(states, charges)
    state = markers["state"].values.astype(str)
    position = markers["position"].values
    momentum = _momentum(markers["velocity"].values, marker_mass(markers))
    weight = markers["weight"].values
    attrs = {k: v for k, v in markers.attrs.items()}
    with h5py.File(path, "w") as h5:
        _root(h5, attrs, {"markerDuration": float(duration)})
        particles = _iteration(h5, 0, 0.0, 1.0).create_group(_PARTICLES)
        for name in states:
            chosen = np.flatnonzero(state == name)
            if chosen.size == 0:
                continue
            extra = {"rate": weight[chosen], "id": chosen.astype(np.uint64)}
            if "beamlet" in markers:
                extra["beamlet"] = markers["beamlet"].values[chosen]
            _write_species(
                particles,
                f"{species}_{_species_suffix(numbers[name])}",
                position=position[:, chosen],
                position_names=AXES,
                momentum=momentum[:, chosen],
                momentum_names=AXES,
                weighting=weight[chosen] * duration,
                charge=numbers[name] * ELEMENTARY_CHARGE,
                mass=state_mass(markers, name),
                extra=extra,
                attrs={"chargeState": name},
            )
    return path


@sp.profile("plasma_data.beam_markers_from_openpmd", tags=PROFILE_TAGS)
def beam_markers_from_openpmd(
    path: str | Path,
    *,
    species: str | Sequence[str] | None = None,
    iteration: int | None = None,
    duration: float | None = None,
    relativistic: bool | None = None,
) -> xr.Dataset:
    """Read the particles of an openPMD file as beam markers.

    Reads the files of :func:`beam_markers_to_openpmd` back to the dataset written,
    and the particles of other codes (ImpactX's beam monitors, WarpX's species) as
    beam markers: each species a charge state, named by its charge.

    Parameters
    ----------
    path : str or Path
        A group-based openPMD file in HDF5.
    species : str or sequence of str, optional
        The species to read; default all.
    iteration : int, optional
        The iteration, or a negative index from the last; default the only or the
        last one.
    duration : float, optional
        The time the particles stand for, s: ``weight = weighting / duration``.
        Needed for files without a ``rate`` record (other codes'); default the one
        the file was written with.
    relativistic : bool, optional
        The kinetics of the markers' power; default the file's, else relativistic.

    Returns
    -------
    xarray.Dataset
        The beam markers.

    Raises
    ------
    FormatError
        When the file is not openPMD, has none of the species, or no mass for
        one of the states.
    """
    h5py = _h5py()
    wanted = [species] if isinstance(species, str) else species
    with h5py.File(path, "r") as h5:
        _, group = _open_iteration(h5, iteration)
        attrs = _layout_attributes(h5)
        stored = h5.attrs.get("markerDuration")
        particles = _particles(h5, group)
        names = [] if particles is None else list(particles)
        if wanted is not None:
            names = [name for name in names if name in wanted]
        if particles is None or not names:
            raise FormatError(f"{path} has no particles of species {wanted or 'any'}")
        parts = [_read_species(particles[name]) for name in names]
    duration = float(stored) if duration is None and stored is not None else duration
    positions, velocities, weights, states, ids, beamlets = [], [], [], [], [], []
    masses: dict[str, float] = {}
    for name, part in zip(names, parts, strict=True):
        count = part["count"]
        positions.append(np.vstack([part["position"].get(c, np.zeros(count)) for c in AXES]))  # fmt: skip
        momentum = np.vstack([part["momentum"].get(c, np.zeros(count)) for c in AXES])
        velocities.append(_velocity(momentum, part["mass"]))
        rate = part["rate"]
        if rate is None:
            if duration is None or part["weighting"] is None:
                raise FormatError(
                    f"{name}: no rate record; pass duration= to turn the weighting "
                    "into particles per second"
                )
            rate = part["weighting"] / duration
        weights.append(np.asarray(rate, dtype=float))
        state = part["attrs"].get("chargeState")
        if state is None:
            charge = 0.0 if part["charge"] is None else float(part["charge"][0])
            number = int(round(charge / ELEMENTARY_CHARGE))
            state = {0: "0", 1: "+", -1: "-"}.get(number, f"{abs(number)}{'+' if number > 0 else '-'}")  # fmt: skip
        states.append(np.full(count, str(state)))
        if part["mass"].size:
            masses[str(state)] = float(part["mass"][0])
        ids.append(part["id"])
        beamlets.append(part["beamlet"])
    order = slice(None)
    if all(item is not None for item in ids):
        joined = np.concatenate(ids).astype(np.int64)
        if np.array_equal(np.sort(joined), np.arange(joined.size)):
            order = np.argsort(joined)
    beamlet = None
    if all(item is not None for item in beamlets):
        beamlet = np.concatenate(beamlets)[order]
    state = np.concatenate(states)[order]
    known = attrs.get("states")
    states_list = [str(s) for s in np.atleast_1d(known)] if known is not None else None
    if states_list is None:
        states_list = sorted(set(state.tolist()), key=lambda s: charge_number(s))
    stored_mass = attrs.get("mass")
    if known is not None and stored_mass is not None:
        for name, value in zip(states_list, np.atleast_1d(stored_mass), strict=False):
            masses.setdefault(name, float(value))
    missing = [name for name in states_list if name not in masses]
    if missing:
        raise FormatError(f"no mass for the states {missing}")
    kinetics = attrs.get("kinetics")
    if relativistic is None:
        relativistic = kinetics != "classical"
    markers = beam_markers(
        np.concatenate(positions, axis=1)[:, order],
        np.concatenate(velocities, axis=1)[:, order],
        np.concatenate(weights)[order],
        mass=masses,
        state=state,
        states=states_list,
        beamlet=beamlet,
        relativistic=bool(relativistic),
        source=str(attrs.get("source", "")),
    )
    for key, value in attrs.items():
        if key in ("states", "mass"):  # the builder's, one mass per state
            continue
        if key.startswith("placement_") and key != "placement_axis_point":
            value = [float(v) for v in np.atleast_1d(value)]
        markers.attrs[key] = value
    markers.attrs["kinetics"] = "relativistic" if relativistic else "classical"
    return check_beam_markers(markers)


def _sample_components(ds: xr.Dataset) -> tuple[list[str], list[str]]:
    """Return the position and velocity components of the samples, in order."""
    position = [c for c in AXES if f"sample_{c}" in ds]
    velocity = [c for c in AXES if f"sample_v{c}" in ds]
    if not position:
        raise FormatError("the dataset has no marker samples (sample_x, ...)")
    return position, velocity


@sp.profile("plasma_data.samples_to_openpmd", tags=PROFILE_TAGS)
def samples_to_openpmd(
    ds: xr.Dataset, path: str | Path, *, species: str = "markers"
) -> Path:
    """Write the marker samples of an output dataset to the openPMD file ``path``.

    One iteration per record of ``t`` (numbered 0, 1, ...; ``time`` the record's),
    one species per entry of ``species``; the padding (``sample_id = -1``, or NaN
    positions without ids) is left out. The other variables of the dataset (fields,
    moments) are not written.

    Parameters
    ----------
    ds : xarray.Dataset
        Output in the format of :mod:`plasma_data.output`, with ``sample_*`` variables
        and, with a ``species`` dim, the attributes ``mass`` and ``charge`` per
        species (without one, one value each).
    path : str or Path
        The HDF5 file (``.h5``).
    species : str
        The species' name when the dataset has no ``species`` dim.

    Returns
    -------
    Path
        The path written.

    Raises
    ------
    FormatError
        When the dataset does not follow the format or has no samples, mass or
        charge.
    """
    h5py = _h5py()
    path = Path(path)
    check(ds, require_provenance=False)
    position_names, velocity_names = _sample_components(ds)
    variables = [f"sample_{c}" for c in position_names]
    variables += [f"sample_v{c}" for c in velocity_names]
    variables += [name for name in ("sample_weight", "sample_id") if name in ds]
    samples = ds[variables]
    dims = [d for d in ("t", "species") if d in samples.dims] + ["sample"]
    samples = samples.transpose(*dims)
    if "species" not in samples.dims:
        samples = samples.expand_dims(species=[species])
    if "t" not in samples.dims:
        samples = samples.expand_dims(t=[0.0])
    names = [str(name) for name in samples["species"].values]
    for key in ("mass", "charge"):
        if key not in ds.attrs:
            raise FormatError(f"the attribute {key} is missing")
    masses = np.atleast_1d(np.asarray(ds.attrs["mass"], dtype=float))
    charges = np.atleast_1d(np.asarray(ds.attrs["charge"], dtype=float))
    times = np.asarray(samples["t"].values, dtype=float)
    steps = np.diff(times)
    with h5py.File(path, "w") as h5:
        _root(
            h5,
            dict(ds.attrs),
            {
                "sampleCount": np.uint64(ds.sizes["sample"]),
                "sampleDims": " ".join(dims),
                "speciesNames": names,
            },
        )
        for k, time in enumerate(times):
            dt = steps[min(k, steps.size - 1)] if steps.size else 1.0
            particles = _iteration(h5, k, time, dt).create_group(_PARTICLES)
            for s, name in enumerate(names):
                record = samples.isel(t=k, species=s)
                position = np.vstack([record[f"sample_{c}"].values for c in position_names])  # fmt: skip
                if "sample_id" in record:
                    keep = record["sample_id"].values != -1
                else:
                    keep = np.all(np.isfinite(position), axis=0)
                if velocity_names:
                    velocity = np.vstack(
                        [record[f"sample_v{c}"].values[keep] for c in velocity_names]
                    )
                    momentum = _momentum(velocity, masses[s])
                else:
                    momentum = None
                weighting = (
                    record["sample_weight"].values[keep]
                    if "sample_weight" in record
                    else np.ones(int(keep.sum()))
                )
                extra = {}
                if "sample_id" in record:
                    extra["id"] = record["sample_id"].values[keep].astype(np.uint64)
                _write_species(
                    particles,
                    name,
                    position=position[:, keep],
                    position_names=position_names,
                    momentum=momentum,
                    momentum_names=velocity_names or position_names,
                    weighting=np.asarray(weighting, dtype=float),
                    charge=charges[s],
                    mass=masses[s],
                    extra=extra,
                )
    return path


@sp.profile("plasma_data.samples_from_openpmd", tags=PROFILE_TAGS)
def samples_from_openpmd(
    path: str | Path,
    *,
    species: str | Sequence[str] | None = None,
    num_samples: int | None = None,
) -> xr.Dataset:
    """Read the particles of an openPMD file as the marker samples of the output layout.

    Reads the files of :func:`samples_to_openpmd` back to the samples written, and the
    particles of other codes: every iteration a record of ``t``, every species an
    entry of ``species``, the markers along ``sample`` padded with ``sample_id = -1``
    and NaN.

    Parameters
    ----------
    path : str or Path
        A group-based openPMD file in HDF5.
    species : str or sequence of str, optional
        The species to read; default all.
    num_samples : int, optional
        The length of ``sample``; default the file's, else the most markers of a
        species in an iteration.

    Returns
    -------
    xarray.Dataset
        ``sample_<x|y|z>``, ``sample_v<x|y|z>``, ``sample_weight`` and, where the file
        has ids, ``sample_id``, with the file's attributes (``mass`` and ``charge`` per
        species).

    Raises
    ------
    FormatError
        When the file is not openPMD or has none of the species.
    """
    h5py = _h5py()
    wanted = [species] if isinstance(species, str) else species
    with h5py.File(path, "r") as h5:
        if "openPMD" not in h5.attrs:
            raise FormatError(f"{path} is not an openPMD file (no openPMD attribute)")
        attrs = _layout_attributes(h5)
        stored_names = h5.attrs.get("speciesNames")
        stored_count = h5.attrs.get("sampleCount")
        stored_dims = _value(h5.attrs.get("sampleDims", "t species sample")).split()
        numbers = _iterations(h5)
        frames = []
        times = []
        for number in numbers:
            _, group = _open_iteration(h5, number)
            time = float(group.attrs.get("time", 0.0))
            times.append(time * float(group.attrs.get("timeUnitSI", 1.0)))
            particles = _particles(h5, group)
            present = {} if particles is None else {
                name: _read_species(particles[name]) for name in particles
            }  # fmt: skip
            frames.append(present)
    if stored_names is not None:
        names = [str(name) for name in _value(stored_names)]
    else:
        names = sorted({name for frame in frames for name in frame})
    if wanted is not None:
        names = [name for name in names if name in wanted]
    if not names:
        raise FormatError(f"{path} has no particles of species {wanted or 'any'}")
    parts = [frame[name] for frame in frames for name in names if name in frame]
    positions = [c for c in AXES if any(c in part["position"] for part in parts)]
    velocities = [c for c in AXES if any(c in part["momentum"] for part in parts)]
    has_id = all(part["id"] is not None for part in parts)
    size = max((part["count"] for part in parts), default=0)
    if num_samples is None and stored_count is not None:
        num_samples = int(stored_count)
    size = size if num_samples is None else int(num_samples)
    shape = (len(frames), len(names), size)
    data = {f"sample_{c}": np.full(shape, np.nan) for c in positions}
    data |= {f"sample_v{c}": np.full(shape, np.nan) for c in velocities}
    data["sample_weight"] = np.full(shape, np.nan)
    if has_id:
        data["sample_id"] = np.full(shape, -1, dtype=np.int64)
    mass = np.full(len(names), np.nan)
    charge = np.full(len(names), np.nan)
    for k, frame in enumerate(frames):
        for s, name in enumerate(names):
            part = frame.get(name)
            if part is None:
                continue
            count = min(part["count"], size)
            mass[s] = part["mass"][0] if part["mass"].size else mass[s]
            if part["charge"] is not None and part["charge"].size:
                charge[s] = part["charge"][0]
            for c in positions:
                if c in part["position"]:
                    data[f"sample_{c}"][k, s, :count] = part["position"][c][:count]
            if velocities and part["mass"].size:
                momentum = np.vstack([part["momentum"].get(c, np.zeros(part["count"])) for c in velocities])  # fmt: skip
                velocity = _velocity(momentum, part["mass"])
                for i, c in enumerate(velocities):
                    data[f"sample_v{c}"][k, s, :count] = velocity[i, :count]
            weighting = part["weighting"]
            if weighting is not None:
                data["sample_weight"][k, s, :count] = weighting[:count]
            if has_id:
                data["sample_id"][k, s, :count] = part["id"][:count].astype(np.int64)
    units = {f"sample_{c}": "m" for c in positions}
    units |= {f"sample_v{c}": "m/s" for c in velocities}
    units |= {"sample_weight": "1", "sample_id": "1"}
    dataset = xr.Dataset(
        {
            key: (("t", "species", "sample"), values, {"units": units[key]})
            for key, values in data.items()
        },
        coords={"t": ("t", np.asarray(times), {"units": "s"}), "species": names},
    )
    dataset.attrs.update(attrs)
    dataset.attrs.setdefault("Conventions", FORMAT)
    dataset.attrs.setdefault("frame", "cartesian")
    if wanted is not None or "mass" not in attrs:
        dataset.attrs["mass"] = mass
        dataset.attrs["charge"] = charge
    for dim in ("t", "species"):
        if dim not in stored_dims and dataset.sizes[dim] == 1:
            dataset = dataset.isel({dim: 0}, drop=True)
            if dim == "species":
                for key in ("mass", "charge"):
                    value = np.atleast_1d(dataset.attrs[key])
                    dataset.attrs[key] = float(value[0])
    return dataset


#: The species of ImpactX's particle files: the one beam it tracks.
IMPACTX_SPECIES = "beam"


def _gamma_minus_one(velocity: np.ndarray) -> np.ndarray:
    """Return ``gamma - 1`` of the velocities ``(3, n)``, without cancellation."""
    beta2 = np.sum(velocity**2, axis=0) / _SPEED_OF_LIGHT**2
    if np.any(beta2 >= 1.0):
        raise ValueError("a marker moves at the speed of light or faster")
    gamma = 1.0 / np.sqrt(1.0 - beta2)
    return gamma**2 * beta2 / (gamma + 1.0)


def _impactx_ids(values: np.ndarray) -> np.ndarray:
    """Return the particle ids of an ImpactX file: AMReX packs them with the CPU (idcpu)."""
    values = np.asarray(values, dtype=np.uint64)
    if values.size and values.max() >= np.uint64(1 << 63):
        return ((values >> np.uint64(24)) & np.uint64((1 << 40) - 1)).astype(
            np.int64
        ) - (1 << 39)
    return values.astype(np.int64)


@sp.profile("plasma_data.beam_markers_to_impactx", tags=PROFILE_TAGS)
def beam_markers_to_impactx(
    ds: xr.Dataset,
    path: str | Path,
    *,
    duration: float = 1.0,
    kinetic_energy: float | None = None,
    reference_state: str | None = None,
    arrival_time: Any = None,
    charges: Mapping[str, int] | None = None,
    gyromagnetic_anomaly: float = 0.0,
) -> Path:
    r"""Write beam markers as a beam ImpactX loads (``elements.Source("openPMD", path)``).

    ImpactX tracks the phase space relative to a reference particle at a fixed ``s``
    along the beamline, and reads it from an openPMD file in its own layout: one
    species ``beam`` with the reference particle in its attributes (``mass_ref``,
    ``charge_ref``, ``beta_gamma_ref``, ``s_ref``, ...) and the records

    - ``position`` ``x``, ``y`` (m), transverse, and ``t`` (m), the arrival time
      after the reference particle times $c$;
    - ``momentum`` ``x``, ``y``, $p_{x,y} / p_\mathrm{ref}$, and ``t``,
      $p_t = -(\gamma - \gamma_\mathrm{ref}) / (\beta\gamma)_\mathrm{ref}$;
    - ``weighting`` (particles), ``qm`` (charge over mass, C/kg), ``id`` and a zero
      ``spin`` (ImpactX 26.11 stops without one).

    The beamline frame (``x`` along the beam, ``z`` up) maps to ImpactX's with its
    ``x`` the beamline's ``y``, its ``y`` the beamline's ``z`` and ``s`` the beamline's
    ``x``; placed markers are taken back to the beamline frame first. ImpactX starts
    at the markers' mean ``x``, the plane ``s_ref``; a marker off it reaches the plane
    in a straight line, $\Delta t = (s_\mathrm{ref} - x) / v_x$ late (early when
    ahead), at the transverse position $(y, z) + (v_y, v_z) \Delta t$.

    One charge state per file: ImpactX 26.11 gives every particle it loads the
    reference particle's charge over mass, whatever its ``qm``. With markers of
    several states, ``reference_state`` chooses the one written.

    Parameters
    ----------
    ds : xarray.Dataset
        Beam markers (:func:`plasma_data.beam_markers`), moving along ``+x`` of the
        beamline frame.
    path : str or Path
        The HDF5 file (``.h5``).
    duration : float
        The time the markers' streams stand for, s: the ``weighting`` of a marker is
        ``weight * duration``, the bunch ImpactX tracks the particles that pass in it
        (one RF period, for a beam into an RFQ).
    kinetic_energy : float, optional
        The reference particle's kinetic energy, J; default the mean of the reference
        state's markers, weighted by their particles per second.
    reference_state : str, optional
        The charge state of the reference particle, and of the markers written;
        needed when the markers have more than one.
    arrival_time : array_like, optional
        ``(N,)`` times added to the markers' arrival (one per marker of the dataset),
        s: a DC beam spread over
        ``duration``, for instance. Not kept: the reader puts such markers off the
        plane.
    charges : mapping of str to int, optional
        The charge number of each state, where :func:`charge_number` cannot read it
        from the state's name.
    gyromagnetic_anomaly : float
        The reference particle's anomalous magnetic moment, for ImpactX's spin
        tracking (the markers' spins are zero); ImpactX requires the attribute.

    Returns
    -------
    Path
        The path written.

    Raises
    ------
    ValueError
        When a marker does not move along the beam, or as fast as light, or the
        markers have several charge states and no ``reference_state``.
    FormatError
        When the markers do not follow the layout, or two states have one charge.
    """
    from plasma_data.beam_markers import Placement

    h5py = _h5py()
    path = Path(path)
    markers = check_beam_markers(ds)
    if not duration > 0.0:
        raise ValueError(f"duration is {duration}, expected a positive time in s")
    states = [str(name) for name in markers.attrs["states"]]
    numbers = _charge_numbers(states, charges)
    position = markers["position"].values
    velocity = markers["velocity"].values
    if markers.attrs["frame"] == "machine":
        placement = Placement.from_attrs(markers.attrs)
        position = placement.points_to_beamline(position)
        velocity = placement.vectors_to_beamline(velocity)
    weight = markers["weight"].values
    state = markers["state"].values.astype(str)
    present = [s for s in states if np.any(state == s)]
    if reference_state is None:
        if len(present) != 1:
            totals = {s: float(weight[state == s].sum()) for s in present}
            raise ValueError(
                f"markers of the states {totals} (particles per second); ImpactX loads "
                "one charge state per file: pass reference_state="
            )
        reference_state = present[0]
    if reference_state not in present:
        raise ValueError(
            f"no markers of the state {reference_state!r}; there are {present}"
        )
    chosen = state == reference_state
    position, velocity = position[:, chosen], velocity[:, chosen]
    weight, state = weight[chosen], state[chosen]
    if np.any(velocity[0] <= 0.0):
        raise ValueError("ImpactX tracks markers moving along +x of the beamline")
    mass = state_mass(markers, reference_state)
    rest = mass * _SPEED_OF_LIGHT**2
    gm1 = _gamma_minus_one(velocity)
    if kinetic_energy is None:
        kinetic_energy = float(np.average(gm1, weights=weight)) * rest
    gm1_ref = float(kinetic_energy) / rest
    gamma_ref = 1.0 + gm1_ref
    bg_ref = float(np.sqrt(gm1_ref * (gm1_ref + 2.0)))
    p_ref = mass * _SPEED_OF_LIGHT * bg_ref
    plane = float(position[0].mean())
    delay = (plane - position[0]) / velocity[0]
    # a marker off the plane reaches it in a straight line, delay later
    across = position[1:] + velocity[1:] * delay
    if arrival_time is not None:
        extra = np.broadcast_to(np.asarray(arrival_time, float), chosen.shape)
        delay = delay + extra[chosen]
    gamma = 1.0 + gm1
    charge = np.array([numbers[s] for s in state], dtype=float) * ELEMENTARY_CHARGE
    count = int(weight.size)
    reference = {
        "beta_ref": bg_ref / gamma_ref,
        "gamma_ref": gamma_ref,
        "beta_gamma_ref": bg_ref,
        "mass_ref": mass,
        "charge_ref": numbers[reference_state] * ELEMENTARY_CHARGE,
        "x_ref": 0.0,
        "y_ref": 0.0,
        "z_ref": plane,
        "t_ref": 0.0,
        "px_ref": 0.0,
        "py_ref": 0.0,
        "pz_ref": bg_ref,
        "pt_ref": -gamma_ref,
        "s_ref": plane,
        "charge_C": float(np.sum(weight * duration * charge)),
        "gyromagnetic_anomaly_ref": float(gyromagnetic_anomaly),
    }
    with h5py.File(path, "w") as h5:
        own = {
            "markerDuration": float(duration),
            "stateCharges": np.array([numbers[s] for s in states], dtype=np.int64),
        }
        _root(h5, dict(markers.attrs), own)
        beam = _iteration(h5, 0, plane, 1.0).create_group(
            f"{_PARTICLES}/{IMPACTX_SPECIES}"
        )
        for key, value in reference.items():
            beam.attrs[key] = float(value)
        position_rows = np.vstack([across, _SPEED_OF_LIGHT * delay])
        momentum_rows = np.vstack(
            [
                mass * gamma * velocity[1] / p_ref,
                mass * gamma * velocity[2] / p_ref,
                -(gm1 - gm1_ref) / bg_ref,
            ]
        )
        components = ("x", "y", "t")
        _vector(beam, "position", components, position_rows, count)
        offset = beam.create_group("positionOffset")
        _record_attributes(offset, "positionOffset")
        offset.attrs["unitDimension"] = np.asarray(_DIMENSIONS["position"], dtype=float)
        for component in components:
            item = offset.create_group(component)
            item.attrs["value"] = 0.0
            item.attrs["shape"] = np.array([count], dtype=np.uint64)
            item.attrs["unitSI"] = 1.0
        _vector(beam, "momentum", components, momentum_rows, count)
        beam["momentum"].attrs["unitDimension"] = np.zeros(7)  # normalised
        _vector(beam, "spin", AXES, np.zeros((3, count)), count)
        _scalar(beam, "weighting", weight * duration)
        _scalar(beam, "qm", charge / mass)
        beam["qm"].attrs["unitDimension"] = np.array([0, -1, 1, 1, 0, 0, 0], float)
        _scalar(beam, "id", np.arange(1, count + 1, dtype=np.uint64))
    return path


@sp.profile("plasma_data.beam_markers_from_impactx", tags=PROFILE_TAGS)
def beam_markers_from_impactx(
    path: str | Path,
    *,
    iteration: int | None = None,
    duration: float | None = None,
) -> xr.Dataset:
    """Read the beam of an ImpactX particle file as beam markers.

    The inverse of :func:`beam_markers_to_impactx`, and the reader of ImpactX's own
    beam monitors (``elements.BeamMonitor``): the markers in the beamline frame at
    the monitor's ``s`` (``s_ref``), a marker that arrives ``t / c`` after the
    reference particle placed where it was then, ``v t / c`` before its crossing of
    the plane.

    Parameters
    ----------
    path : str or Path
        An ImpactX particle file in HDF5 (group-based; ImpactX's ``h5`` backend).
    iteration : int, optional
        The ImpactX step, or a negative index from the last; default the last.
    duration : float, optional
        The time the bunch stands for, s: ``weight = weighting / duration``. Needed for
        files ImpactX wrote; default the one the file was written with.

    Returns
    -------
    xarray.Dataset
        The beam markers, relativistic, with the charge states named by their charge
        (``"-"``, ``"0"``, ``"+"``, ``"2+"``) unless the file says otherwise.

    Raises
    ------
    FormatError
        When the file has no ImpactX beam, or no duration is known.
    """
    from plasma_data.beam_markers import Placement

    h5py = _h5py()
    with h5py.File(path, "r") as h5:
        _, group = _open_iteration(h5, iteration)
        attrs = _layout_attributes(h5)
        stored = h5.attrs.get("markerDuration")
        stored_charges = h5.attrs.get("stateCharges")
        particles = _particles(h5, group)
        if particles is None or IMPACTX_SPECIES not in particles:
            raise FormatError(
                f"{path} has no ImpactX beam (species {IMPACTX_SPECIES!r})"
            )
        beam = particles[IMPACTX_SPECIES]
        reference = {key: float(np.asarray(beam.attrs[key])) for key in ("mass_ref", "beta_gamma_ref", "s_ref")}  # fmt: skip
        count = _count(beam)
        position = _read_vector(beam, "position", count)
        offset = _read_vector(beam, "positionOffset", count)
        momentum = _read_vector(beam, "momentum", count)
        weighting = np.asarray(_read_scalar(beam, "weighting", count), dtype=float)
        qm = np.asarray(_read_scalar(beam, "qm", count), dtype=float)
        ids = _read_scalar(beam, "id", count)
    if duration is None:
        if stored is None:
            raise FormatError(
                f"{path}: no duration; pass duration= to turn the weighting into "
                "particles per second"
            )
        duration = float(stored)
    mass = reference["mass_ref"]
    bg_ref = reference["beta_gamma_ref"]
    gm1_ref = bg_ref**2 / (1.0 + np.sqrt(1.0 + bg_ref**2))
    gm1 = gm1_ref - bg_ref * momentum["t"]
    gamma = 1.0 + gm1
    total = np.sqrt(gm1 * (gm1 + 2.0))  # |p| / (m c)
    transverse = bg_ref * np.vstack([momentum["x"], momentum["y"]])
    along = np.sqrt(total**2 - np.sum(transverse**2, axis=0))
    velocity = _SPEED_OF_LIGHT * np.vstack([along, transverse]) / gamma
    delay = position["t"] / _SPEED_OF_LIGHT  # relative to the reference particle
    crossing = np.vstack(
        [
            np.full(count, reference["s_ref"]),
            position["x"] + offset.get("x", 0.0),
            position["y"] + offset.get("y", 0.0),
        ]
    )
    beamline = crossing - velocity * delay
    numbers = np.rint(qm * mass / ELEMENTARY_CHARGE).astype(int)
    states = attrs.get("states")
    if states is not None and stored_charges is not None:
        names = {int(n): str(s) for s, n in zip(np.atleast_1d(states), np.atleast_1d(stored_charges), strict=True)}  # fmt: skip
    else:
        names = {}
    for number in np.unique(numbers):
        sign = "+" if number > 0 else "-"
        default = {0: "0", 1: "+", -1: "-"}.get(int(number), f"{abs(number)}{sign}")
        names.setdefault(int(number), default)
    state = np.array([names[int(n)] for n in numbers])
    states_list = (
        [str(s) for s in np.atleast_1d(states)] if states is not None else None
    )
    if states_list is None:
        states_list = [names[n] for n in sorted(names)]
    order = slice(None)
    if ids is not None:
        decoded = _impactx_ids(ids)
        if np.array_equal(np.sort(decoded), np.arange(1, count + 1)):
            order = np.argsort(decoded)
    placement = None
    if attrs.get("frame") == "machine":
        placement = Placement.from_attrs(attrs)
    # ImpactX gives every particle the reference's mass; the others' come from the
    # masses the file was written with, if it has them
    masses: dict[str, float] = dict.fromkeys(states_list, mass)
    stored_mass = attrs.get("mass")
    if stored_mass is not None and np.size(stored_mass) == len(states_list):
        stored = np.atleast_1d(stored_mass).astype(float)
        masses.update(zip(states_list, stored, strict=True))
        masses.update(dict.fromkeys(np.unique(state).tolist(), mass))
    markers = beam_markers(
        beamline[:, order],
        velocity[:, order],
        (weighting / duration)[order],
        mass=masses,
        state=state[order],
        states=states_list,
        placement=placement,
        relativistic=attrs.get("kinetics", "relativistic") != "classical",
        source=str(attrs.get("source", "")),
    )
    for key, value in attrs.items():
        if key in ("states", "mass") or key.startswith("placement_"):
            continue
        markers.attrs[key] = value
    return check_beam_markers(markers)
