r"""Beam markers: the particles one beam code hands to the next, and where they are.

A beamline code (beamtracer's rays, picnic's tracked markers) ends at a plane, the
port of a tokamak for instance; the code after it (freeofcharge's deposition) starts
there. What crosses is a set of markers, each a stream of particles: a position, a
velocity, the particles per second it stands for and its charge state. The same layout
carries the fast ions a beam leaves in a plasma (freeofcharge's births, handed to an
orbit or hybrid code), with their flux label and pitch.
:func:`beam_markers` builds the dataset, :func:`validate_beam_markers` lists what a
dataset gets wrong, :func:`check_beam_markers` raises on it, and
:func:`write_beam_markers` and :func:`read_beam_markers` store it as netCDF.

The layout:

- dims ``marker`` (no coordinate values) and ``component`` (``"x", "y", "z"``);
- ``position`` (``m``) and ``velocity`` (``m/s``) on ``(component, marker)``;
- ``weight`` (``1/s``, particles per second) and ``power`` (``W``) on ``marker``, with
  ``power = weight * kinetic energy`` of a particle of its state's ``mass`` at the
  marker's speed;
- ``state`` on ``marker``: the charge state of each marker, one of ``states``; a state
  names a species and its charge (``"-", "0", "+"`` for one atom; ``"H+", "H2+",
  "H3+"`` and the neutrals they leave for a positive-ion beam);
- optionally ``beamlet`` (``1``) on ``marker``: the index of the beamlet (the aperture
  of the grid) a marker comes from, kept through the beamline so that a result
  downstream can be traced back to it;
- optionally ``energy_component`` on ``marker``: which energy component of a
  positive-ion beam a marker belongs to, one of :data:`ENERGY_COMPONENTS` (the full
  energy, or the half and third energy of the atoms from ``H2+`` and ``H3+``), kept
  through the neutralizer and the beamline;
- optionally ``rho`` and ``pitch`` (``1``) on ``marker``: for markers in a plasma, the
  flux label of the surface a marker is on and its pitch $v_\parallel / v$ (the sign
  along the magnetic field), as an equilibrium gives them;
- attributes ``Conventions`` (:data:`BEAM_MARKERS_FORMAT`), ``mass`` (kg, the mass of
  one particle of each state, in the order of ``states``), ``states`` (the
  charge-state names), ``kinetics``
  (``"classical"``: the energy is $\tfrac12 m v^2$, or ``"relativistic"``:
  $(\gamma - 1) m c^2$), ``frame`` (``"beamline"`` or ``"machine"``) and optionally
  ``source`` (what produced the markers).

**Frames.** The ``"beamline"`` frame has ``x`` along the beam and ``z`` up. A
:class:`Placement` puts it in the frame of a machine (``"machine"``: Cartesian, ``z``
vertical, the tokamak's): the point ``(axis_point, 0, 0)`` of the beam axis goes to
``origin``, the ``x`` axis to ``direction`` and the ``z`` axis to the part of ``up``
normal to ``direction``. Placed markers carry the placement as the attributes
``placement_origin``, ``placement_direction``, ``placement_up`` and
``placement_axis_point``, so that a reader can go back to the beamline frame; markers
that never were in a beamline (fast ions born in a plasma) are in the machine frame
without a placement. A field of the machine can be sampled along the beamline
(:meth:`Placement.field_in_beamline`), e.g. the tokamak's stray field as a field map.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from methodcard import method

from plasma_data._common import AXES, FormatError
from plasma_data._lazy import lazy_module

if TYPE_CHECKING:
    import xarray as xr
else:
    xr = lazy_module("xarray")

__all__ = [
    "BEAM_MARKERS_FORMAT",
    "ENERGY_COMPONENTS",
    "MARKER_FRAMES",
    "Placement",
    "beam_markers",
    "check_beam_markers",
    "kinetic_energy",
    "marker_mass",
    "read_beam_markers",
    "state_mass",
    "validate_beam_markers",
    "write_beam_markers",
]

#: The name and version of the beam-marker layout, in the ``Conventions`` attribute.
BEAM_MARKERS_FORMAT = "max-models-beam-markers-2.0"

#: The frames beam markers can be in.
MARKER_FRAMES = ("beamline", "machine")

#: The energy components of a positive-ion beam: the atoms of H+, H2+ and H3+.
ENERGY_COMPONENTS = ("full", "half", "third")

#: How the energy of a particle follows from its speed.
KINETICS = ("classical", "relativistic")

_SPEED_OF_LIGHT = 299792458.0
_UNITS = {
    "position": "m",
    "velocity": "m/s",
    "weight": "1/s",
    "power": "W",
    "beamlet": "1",
    "rho": "1",
    "pitch": "1",
}
_PLACEMENT = ("origin", "direction", "up", "axis_point")


@method(
    equations={
        "classical": r"E = \tfrac12 m |\mathbf v|^2",
        "relativistic": r"E = (\gamma - 1)\, m c^2, \qquad \gamma = \left(1 - \frac{|\mathbf v|^2}{c^2}\right)^{-1/2}",
    },
    assumptions=(
        r"the relativistic form is evaluated as $m |\mathbf v|^2 \gamma^2 / (\gamma + 1)$, exact and without cancellation at low speed",
    ),
)
def kinetic_energy(
    mass: float | np.ndarray, velocity: Any, relativistic: bool = False
) -> Any:
    """Return the kinetic energy (J) of particles of ``mass`` at ``velocity``.

    Parameters
    ----------
    mass : float or ndarray
        The mass of one particle, kg, or one per particle (``(N,)``).
    velocity : array_like
        ``(3, N)`` velocities, m/s.
    relativistic : bool
        The relativistic energy instead of the classical one.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` energies, J.
    """
    speed2 = np.sum(np.asarray(velocity, dtype=float) ** 2, axis=0)
    if not relativistic:
        return 0.5 * mass * speed2
    gamma = 1.0 / np.sqrt(1.0 - speed2 / _SPEED_OF_LIGHT**2)
    return mass * speed2 * gamma**2 / (gamma + 1.0)


@dataclass(frozen=True, eq=False)
@method(
    equations={
        "rotation": r"R = [\hat{\mathbf e}_x, \hat{\mathbf e}_z \times \hat{\mathbf e}_x, \hat{\mathbf e}_z], \qquad \hat{\mathbf e}_x = \frac{\mathbf d}{|\mathbf d|}, \quad \hat{\mathbf e}_z \propto \mathbf u - (\mathbf u \cdot \hat{\mathbf e}_x)\, \hat{\mathbf e}_x",
        "to_machine": r"\mathbf x' = \mathbf o + R\, (\mathbf x - x_0 \hat{\mathbf x}), \qquad \mathbf v' = R\, \mathbf v",
        "to_beamline": r"\mathbf x = R^\mathsf{T} (\mathbf x' - \mathbf o) + x_0 \hat{\mathbf x}, \qquad \mathbf v = R^\mathsf{T} \mathbf v'",
        "field": r"\mathbf B_\mathrm{beamline}(\mathbf x) = R^\mathsf{T}\, \mathbf B_\mathrm{machine}\!\left(\mathbf o + R\, (\mathbf x - x_0 \hat{\mathbf x})\right)",
    },
    assumptions=(
        r"both frames Cartesian and right-handed; $\mathbf d$ the `direction`, $\mathbf u$ the `up`, $\mathbf o$ the `origin`, $x_0$ the `axis_point`",
        r"`up` must not be along `direction`",
    ),
)
class Placement:
    """Where a beamline sits in a machine: the map between their two frames.

    Parameters
    ----------
    origin : array_like
        ``(3,)`` where the point ``(axis_point, 0, 0)`` of the beam axis is in the
        machine frame, m.
    direction : array_like
        ``(3,)`` the beam axis (the beamline's ``x``) in the machine frame, any length.
    up : array_like
        ``(3,)`` the machine's vertical; the beamline's ``z`` is its part normal to
        ``direction``.
    axis_point : float
        The ``x`` of the point of the beam axis that goes to ``origin``, m.
    """

    origin: Any
    direction: Any
    up: Any = (0.0, 0.0, 1.0)
    axis_point: float = 0.0

    def __post_init__(self) -> None:
        """Convert to arrays, normalize the axis and check ``up``."""
        origin = np.asarray(self.origin, dtype=float).reshape(-1)
        direction = np.asarray(self.direction, dtype=float).reshape(-1)
        up = np.asarray(self.up, dtype=float).reshape(-1)
        if origin.shape != (3,) or direction.shape != (3,) or up.shape != (3,):
            raise ValueError("origin, direction and up need three components each")
        norm = np.linalg.norm(direction)
        if norm == 0.0:
            raise ValueError("the direction must not vanish")
        direction = direction / norm
        normal = up - (up @ direction) * direction
        if np.linalg.norm(normal) < 1e-12 * max(float(np.linalg.norm(up)), 1e-300):
            raise ValueError("up must not be along the direction")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "up", up)
        object.__setattr__(self, "axis_point", float(self.axis_point))

    @property
    def rotation(self) -> np.ndarray:
        """``(3, 3)`` the rotation taking beamline components to machine ones."""
        ex = self.direction
        ez = self.up - (self.up @ ex) * ex
        ez = ez / np.linalg.norm(ez)
        return np.column_stack([ex, np.cross(ez, ex), ez])

    def points_to_machine(self, points: Any) -> np.ndarray:
        """Return beamline points ``(3, N)`` (m) in the machine frame."""
        points = np.asarray(points, dtype=float).reshape(3, -1)
        offset = points - np.array([self.axis_point, 0.0, 0.0])[:, None]
        return self.rotation @ offset + self.origin[:, None]

    def points_to_beamline(self, points: Any) -> np.ndarray:
        """Return machine points ``(3, N)`` (m) in the beamline frame."""
        points = np.asarray(points, dtype=float).reshape(3, -1)
        back = self.rotation.T @ (points - self.origin[:, None])
        return back + np.array([self.axis_point, 0.0, 0.0])[:, None]

    def vectors_to_machine(self, vectors: Any) -> np.ndarray:
        """Return beamline vectors ``(3, N)`` (velocities, fields) in the machine frame."""
        return self.rotation @ np.asarray(vectors, dtype=float).reshape(3, -1)

    def vectors_to_beamline(self, vectors: Any) -> np.ndarray:
        """Return machine vectors ``(3, N)`` in the beamline frame."""
        return self.rotation.T @ np.asarray(vectors, dtype=float).reshape(3, -1)

    def field_in_beamline(
        self, field: Callable[[np.ndarray], Any]
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return a machine field as a function of beamline points.

        Parameters
        ----------
        field : callable
            The field at machine points ``(N, 3)`` (m), as ``(N, 3)`` machine
            components.

        Returns
        -------
        callable
            The same field at beamline points ``(N, 3)``, as ``(N, 3)`` beamline
            components: what :meth:`plasma_data.FieldMap.from_function` samples on a
            grid along the beamline. Points with fewer columns (a map on ``x``
            alone, or on ``x`` and ``y``) lie at zero in the others.
        """

        def in_beamline(points: np.ndarray) -> np.ndarray:
            points = np.atleast_2d(np.asarray(points, dtype=float))
            full = np.zeros((points.shape[0], 3))
            full[:, : points.shape[1]] = points
            machine = self.points_to_machine(full.T).T
            values = np.asarray(field(machine), dtype=float).reshape(-1, 3)
            return self.vectors_to_beamline(values.T).T

        return in_beamline

    def attrs(self) -> dict[str, Any]:
        """Return the placement as the ``placement_*`` attributes of a dataset."""
        return {
            "placement_origin": [float(v) for v in self.origin],
            "placement_direction": [float(v) for v in self.direction],
            "placement_up": [float(v) for v in self.up],
            "placement_axis_point": self.axis_point,
        }

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any]) -> Placement:
        """Return the placement stored in the ``placement_*`` attributes.

        Raises
        ------
        FormatError
            When an attribute is missing.
        """
        missing = [name for name in _PLACEMENT if f"placement_{name}" not in attrs]
        if missing:
            raise FormatError(
                "no placement: missing " + ", ".join(f"placement_{n}" for n in missing)
            )
        return cls(
            np.asarray(attrs["placement_origin"], dtype=float),
            np.asarray(attrs["placement_direction"], dtype=float),
            np.asarray(attrs["placement_up"], dtype=float),
            float(attrs["placement_axis_point"]),
        )

    def __eq__(self, other: object) -> bool:
        """Compare the two frames: origin, axis, vertical and axis point."""
        if not isinstance(other, Placement):
            return NotImplemented
        return (
            np.array_equal(self.origin, other.origin)
            and np.array_equal(self.direction, other.direction)
            and np.array_equal(self.up, other.up)
            and self.axis_point == other.axis_point
        )

    __hash__ = None  # type: ignore[assignment]


def _masses(value: Any) -> np.ndarray | None:
    """Return the ``mass`` attribute as an array of floats, or None if it is not one."""
    try:
        masses = np.atleast_1d(np.asarray(value, dtype=float))
    except (TypeError, ValueError):
        return None
    return masses if masses.ndim == 1 and masses.size else None


def validate_beam_markers(ds: xr.Dataset) -> list[str]:
    """Return what ``ds`` gets wrong against the beam-marker layout.

    Parameters
    ----------
    ds : xarray.Dataset
        Beam markers.

    Returns
    -------
    list of str
        One message per problem; empty when the markers follow the layout.
    """
    problems = []
    attrs = ds.attrs
    if attrs.get("Conventions") != BEAM_MARKERS_FORMAT:
        problems.append(
            f"attribute Conventions is {attrs.get('Conventions')!r}, "
            f"expected {BEAM_MARKERS_FORMAT!r}"
        )
    if attrs.get("frame") not in MARKER_FRAMES:
        problems.append(
            f"attribute frame is {attrs.get('frame')!r}, expected one of {MARKER_FRAMES}"
        )
    kinetics = attrs.get("kinetics")
    if kinetics not in KINETICS:
        problems.append(
            f"attribute kinetics is {kinetics!r}, expected one of {KINETICS}"
        )
    states = [str(name) for name in np.atleast_1d(attrs.get("states", []))]
    if not states:
        problems.append("attribute states is missing: the charge-state names")
    masses = _masses(attrs.get("mass"))
    if masses is None or len(masses) != len(states) or not np.all(masses > 0.0):
        problems.append(
            f"attribute mass is {attrs.get('mass')!r}, expected one particle mass (kg) "
            f"per state of {states}"
        )
        masses = None
    placed = [name for name in _PLACEMENT if f"placement_{name}" in attrs]
    if attrs.get("frame") == "machine" and placed and len(placed) != len(_PLACEMENT):
        problems.append("the placement_* attributes are incomplete")
    if attrs.get("frame") == "beamline" and placed:
        problems.append("markers in the beamline frame carry no placement")
    if "component" not in ds.coords or [str(c) for c in ds["component"].values] != list(
        AXES
    ):
        problems.append('the coordinate component must be ["x", "y", "z"]')
    expected = {
        "position": ("component", "marker"),
        "velocity": ("component", "marker"),
        "weight": ("marker",),
        "power": ("marker",),
        "state": ("marker",),
    }
    for name in ("beamlet", "energy_component", "rho", "pitch"):
        if name in ds:
            expected[name] = ("marker",)
    missing = False
    for name, dims in expected.items():
        if name not in ds:
            problems.append(f"{name}: missing")
            missing = True
            continue
        variable = ds[name]
        if tuple(str(dim) for dim in variable.dims) != dims:
            problems.append(f"{name}: dims {variable.dims}, expected {dims}")
            missing = True
        units = _UNITS.get(name)
        if units is not None and variable.attrs.get("units") != units:
            problems.append(
                f"{name}: units {variable.attrs.get('units')!r}, expected {units!r}"
            )
    if missing:
        return problems
    found = {str(name) for name in np.unique(ds["state"].values)}
    unknown = sorted(found - set(states))
    if states and unknown:
        problems.append(f"state: {unknown} are not among the states {states}")
    weight = np.asarray(ds["weight"].values, dtype=float)
    power = np.asarray(ds["power"].values, dtype=float)
    for name in ("position", "velocity", "weight", "power"):
        if not np.all(np.isfinite(np.asarray(ds[name].values, dtype=float))):
            problems.append(f"{name}: not finite")
    if np.any(weight < 0.0):
        problems.append("weight: negative")
    if "beamlet" in ds and not np.issubdtype(ds["beamlet"].dtype, np.integer):
        problems.append(f"beamlet: dtype {ds['beamlet'].dtype}, expected integers")
    if "energy_component" in ds:
        found = {str(name) for name in np.unique(ds["energy_component"].values)}
        if not found <= set(ENERGY_COMPONENTS):
            problems.append(
                f"energy_component: {sorted(found - set(ENERGY_COMPONENTS))} are not "
                f"among {ENERGY_COMPONENTS}"
            )
    for name in ("rho", "pitch"):
        if name in ds and not np.all(np.isfinite(np.asarray(ds[name].values, float))):
            problems.append(f"{name}: not finite")
    if "rho" in ds and np.any(np.asarray(ds["rho"].values, float) < 0.0):
        problems.append("rho: negative")
    if "pitch" in ds and np.any(np.abs(np.asarray(ds["pitch"].values, float)) > 1.0):
        problems.append("pitch: beyond [-1, 1]")
    if masses is not None and kinetics in KINETICS and not problems:
        mass = masses[[states.index(str(s)) for s in ds["state"].values]]
        energy = kinetic_energy(mass, ds["velocity"].values, kinetics == "relativistic")
        if not np.allclose(power, weight * energy, rtol=1e-9, atol=0.0):
            problems.append(
                "power: not weight times the kinetic energy of a particle of its "
                f"state's mass ({kinetics})"
            )
    return problems


def state_mass(ds: xr.Dataset, state: str) -> float:
    """Return the mass (kg) of one particle of ``state``.

    Parameters
    ----------
    ds : xarray.Dataset
        Beam markers.
    state : str
        One of the dataset's ``states``.

    Returns
    -------
    float
        The mass, kg.
    """
    states = [str(name) for name in np.atleast_1d(ds.attrs["states"])]
    if state not in states:
        raise FormatError(f"no state {state!r} among {states}")
    return float(np.atleast_1d(ds.attrs["mass"])[states.index(state)])


def marker_mass(ds: xr.Dataset) -> np.ndarray:
    """Return ``(N,)`` the mass (kg) of one particle of each marker's state.

    Parameters
    ----------
    ds : xarray.Dataset
        Beam markers.

    Returns
    -------
    numpy.ndarray
        The masses, kg.
    """
    states = [str(name) for name in np.atleast_1d(ds.attrs["states"])]
    masses = np.atleast_1d(np.asarray(ds.attrs["mass"], dtype=float))
    index = np.array([states.index(str(s)) for s in ds["state"].values], dtype=int)
    return masses[index]


def check_beam_markers(ds: xr.Dataset) -> xr.Dataset:
    """Return ``ds`` if it follows the beam-marker layout.

    Raises
    ------
    FormatError
        Listing every problem :func:`validate_beam_markers` found.
    """
    problems = validate_beam_markers(ds)
    if problems:
        raise FormatError(
            "the dataset does not follow the beam-marker layout:\n  "
            + "\n  ".join(problems)
        )
    return ds


def beam_markers(
    position: Any,
    velocity: Any,
    weight: Any,
    *,
    mass: float | Mapping[str, float],
    state: Any = "0",
    states: Sequence[str] = ("-", "0", "+"),
    beamlet: Any = None,
    energy_component: Any = None,
    rho: Any = None,
    pitch: Any = None,
    placement: Placement | None = None,
    frame: str = "beamline",
    relativistic: bool = False,
    source: str = "",
) -> xr.Dataset:
    """Return markers in the beam-marker layout.

    Parameters
    ----------
    position : array_like
        ``(3, N)`` positions in the beamline frame, m.
    velocity : array_like
        ``(3, N)`` velocities in the beamline frame, m/s.
    weight : array_like
        ``(N,)`` particles per second of each marker.
    mass : float or mapping
        The mass of one particle, kg: one for every state, or one per state name.
    state : str or array_like
        The charge state of every marker, or one per marker: names from ``states``.
    states : sequence of str
        The charge-state names.
    beamlet : array_like, optional
        ``(N,)`` the index of the beamlet each marker comes from.
    energy_component : str or array_like, optional
        The energy component of every marker, or one per marker: names from
        :data:`ENERGY_COMPONENTS`.
    rho : array_like, optional
        ``(N,)`` the flux label of each marker in a plasma.
    pitch : array_like, optional
        ``(N,)`` the pitch (parallel over total speed) of each marker in a plasma.
    placement : Placement, optional
        Where the beamline is in the machine; the markers are then written in the
        machine frame, with the placement in the attributes.
    frame : str
        The frame ``position`` and ``velocity`` are given in without a
        ``placement``: ``"beamline"``, or ``"machine"`` for markers that never were
        in a beamline (fast ions born in a plasma); then no placement is stored.
    relativistic : bool
        The power with the relativistic kinetic energy.
    source : str
        What produced the markers (a code and its model).

    Returns
    -------
    xarray.Dataset
        The markers; :func:`validate_beam_markers` finds nothing wrong with it.
    """
    position = np.asarray(position, dtype=float).reshape(3, -1)
    velocity = np.asarray(velocity, dtype=float).reshape(3, -1)
    num = position.shape[1]
    weight = np.broadcast_to(np.asarray(weight, dtype=float), (num,)).copy()
    states = tuple(str(name) for name in states)
    state = np.broadcast_to(np.asarray(state).astype(str), (num,)).copy()
    if isinstance(mass, Mapping):
        missing = [name for name in states if name not in mass]
        if missing:
            raise ValueError(f"mass: no value for the states {missing}")
        masses = [float(mass[name]) for name in states]
    else:
        masses = [float(mass)] * len(states)
    unknown = sorted(set(state) - set(states))
    if unknown:
        raise ValueError(f"state: {unknown} are not among the states {list(states)}")
    per_marker = np.array(masses)[[states.index(s) for s in state]]
    power = weight * kinetic_energy(per_marker, velocity, relativistic)
    attrs: dict[str, Any] = {
        "Conventions": BEAM_MARKERS_FORMAT,
        "mass": masses,
        "states": list(states),
        "kinetics": KINETICS[int(bool(relativistic))],
        "frame": frame,
    }
    if frame not in MARKER_FRAMES:
        raise ValueError(f"frame: {frame!r}, expected one of {MARKER_FRAMES}")
    if placement is not None and frame != "beamline":
        raise ValueError("a placement takes markers from the beamline frame")
    if source:
        attrs["source"] = source
    if placement is not None:
        position = placement.points_to_machine(position)
        velocity = placement.vectors_to_machine(velocity)
        attrs["frame"] = "machine"
        attrs.update(placement.attrs())
    on_markers = ("component", "marker")
    variables: dict[str, Any] = {
        "position": (on_markers, position, {"units": "m"}),
        "velocity": (on_markers, velocity, {"units": "m/s"}),
        "weight": ("marker", weight, {"units": "1/s"}),
        "power": ("marker", power, {"units": "W"}),
        "state": ("marker", state),
    }
    if beamlet is not None:
        ids = np.broadcast_to(np.asarray(beamlet, dtype=np.int64), (num,)).copy()
        variables["beamlet"] = ("marker", ids, {"units": "1"})
    if energy_component is not None:
        tags = np.broadcast_to(np.asarray(energy_component).astype(str), (num,)).copy()
        variables["energy_component"] = ("marker", tags)
    for name, values in (("rho", rho), ("pitch", pitch)):
        if values is not None:
            values = np.broadcast_to(np.asarray(values, dtype=float), (num,)).copy()
            variables[name] = ("marker", values, {"units": "1"})
    dataset = xr.Dataset(variables, coords={"component": list(AXES)}, attrs=attrs)
    return check_beam_markers(dataset)


def write_beam_markers(ds: xr.Dataset, path: str | Path, **kwargs: Any) -> Path:
    """Check the markers and write them to the netCDF file ``path``.

    Parameters
    ----------
    ds : xarray.Dataset
        Beam markers.
    path : str or Path
        The file.
    **kwargs
        Passed to ``xarray.Dataset.to_netcdf``.

    Returns
    -------
    Path
        The path written.
    """
    path = Path(path)
    out = check_beam_markers(ds)
    # bytes, not unicode: netCDF3 (scipy's engine) has no unicode strings
    out = out.assign(state=out["state"].astype("S"))
    if "energy_component" in out:
        out = out.assign(energy_component=out["energy_component"].astype("S"))
    out = out.assign_coords(component=out["component"].astype("S"))
    # nor lists of strings as attributes: the state names joined by commas
    out.attrs["states"] = ",".join(out.attrs["states"])
    out.to_netcdf(path, **kwargs)
    return path


def read_beam_markers(path: str | Path, **kwargs: Any) -> xr.Dataset:
    """Read the markers of the netCDF file ``path`` and check them.

    Parameters
    ----------
    path : str or Path
        The file.
    **kwargs
        Passed to ``xarray.open_dataset``.

    Returns
    -------
    xarray.Dataset
        The markers, in memory.
    """
    with xr.open_dataset(path, **kwargs) as opened:
        dataset = opened.load()
    # the state names joined by commas (`write_beam_markers`), the strings as bytes
    if "states" in dataset.attrs:
        states = dataset.attrs["states"]
        if isinstance(states, (str, bytes)):
            states = (states.decode() if isinstance(states, bytes) else states).split(
                ","
            )
        dataset.attrs["states"] = [str(name) for name in np.atleast_1d(states)]
    if "mass" in dataset.attrs:
        dataset.attrs["mass"] = [float(v) for v in np.atleast_1d(dataset.attrs["mass"])]
    for name in _PLACEMENT[:3]:
        key = f"placement_{name}"
        if key in dataset.attrs:
            dataset.attrs[key] = [float(v) for v in np.atleast_1d(dataset.attrs[key])]
    for name in ("state", "energy_component"):
        if name in dataset:
            dataset[name] = dataset[name].astype(str)
    if "component" in dataset.coords:
        dataset = dataset.assign_coords(component=dataset["component"].astype(str))
    return check_beam_markers(dataset)
