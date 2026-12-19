"""The scope-profiler tag of plasma-data's profiling regions.

The regions are opt-in: :mod:`plasma_data` registers the tag on import, so they
record nothing unless the application enables it, e.g. with
``scope_profiler.setup(enable_tags=["plasma_data"])``.
"""

#: Tags of every plasma-data region; the first is the opt-in tag.
PROFILE_TAGS = ("plasma_data",)
