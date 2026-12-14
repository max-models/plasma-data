"""Analyses of model output: functions of datasets, independent of the code that ran.

- :mod:`takeout.analysis.instabilities`: what grows in a run, how fast and what it is,
  from an instability record (needs ``takeout[analysis]``);
- :mod:`takeout.analysis.rotating_frame`: positions in a frame rotating about ``z``;
- :mod:`takeout.analysis.ion_acoustic`: the ion-acoustic root (the kinetic theory is
  plasma-plots') and the frequency and damping of a recorded mode;
- :mod:`takeout.analysis.spokes`: rotating spokes of an E x B discharge, their mode, phase
  velocity and the averages of a quantity conditioned on the spoke phase.

The submodules are imported one by one, so that the optional dependencies of one do not
weigh on the others.
"""
