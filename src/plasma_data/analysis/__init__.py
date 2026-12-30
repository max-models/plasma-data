"""Analyses of model output: functions of datasets, independent of the code that ran.

- :mod:`plasma_data.analysis.instabilities`: what grows in a run, how fast and what it is,
  from an instability record (needs ``plasma-data[analysis]``);
- :mod:`plasma_data.analysis.waves`: the amplitude, growth rate and frequency of one Fourier mode,
  as functions for a parameter scan (needs ``plasma-data[analysis]``);
- :mod:`plasma_data.analysis.rotating_frame`: positions in a frame rotating about ``z``;
- :mod:`plasma_data.analysis.ion_acoustic`: the ion-acoustic root (the kinetic theory is
  plasma-plots') and the frequency and damping of a recorded mode;
- :mod:`plasma_data.analysis.spokes`: rotating spokes of an E x B discharge, their mode, phase
  velocity and the averages of a quantity conditioned on the spoke phase.

The submodules are imported one by one, so that the optional dependencies of one do not
weigh on the others.
"""
