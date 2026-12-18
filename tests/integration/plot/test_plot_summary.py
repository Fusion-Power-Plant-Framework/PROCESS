"""Integration tests for plot_summary.py."""

from shutil import copy

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.ticker import NullLocator

from process.core.io.mfile import MFile
from process.core.io.plot.cli import plot_summary_cli
from process.core.io.plot.summary.magnets.superconductor import (
    plot_tf_superconductor_state,
)


def test_input_file(temp_data, mfile_name, cli_runner):
    """Run plot_summary on an input MFILE and check for an output.

    :param temp_data: temporary data dir
    :type temp_data: Path
    :param mfile_name: name of the mfile in the data dir
    :type mfile_name: str
    """
    mfile = temp_data / mfile_name
    mfile_str = str(mfile)
    mfile_str = str(mfile)
    cli_runner(plot_summary_cli, args=["-f", mfile_str])

    # Assert the pdf has been created, named after the MFILE
    assert (temp_data / f"{mfile_name}.SUMMARY.pdf").exists()


def test_input_file_cwd(temp_data_cwd, mfile_name, cli_runner):
    """Run plot_summary on an MFILE in the cwd.

    :param temp_data_cwd: temporary data dir, which is also the cwd
    :type temp_data_cwd: Path
    :param mfile_name: name of the mfile in the data dir
    :type mfile_name: str
    """
    # Copy the mfile to its default name
    copy(temp_data_cwd / mfile_name, temp_data_cwd / "MFILE.DAT")

    # Run plot_summary with no args, which will look for the default-named mfile
    cli_runner(plot_summary_cli, args=["-f", (temp_data_cwd / "MFILE.DAT").as_posix()])

    # Assert the pdf has been created, named after the MFILE
    assert (temp_data_cwd / "MFILE.DAT.SUMMARY.pdf").exists()


def test_tf_superconductor_margins_and_view(temp_data, mfile_name):
    mfile = MFile(temp_data / mfile_name)
    fig = plt.figure()
    try:
        plot_tf_superconductor_state(fig, mfile, 1)
        fig.canvas.draw()
        for ax, name, unit in (
            (fig.axes[1], "b_tf_inboard_peak_with_ripple", "T"),
            (fig.axes[2], "temp_tf_operating", "K"),
        ):
            start = mfile.get(name, scan=1)
            span = ax.patches[0]
            assert span.get_x() == pytest.approx(start)
            end = span.get_x() + span.get_width()
            x, y = ax.lines[0].get_data()
            j_op = mfile.get("j_tf_superconductor_critical", scan=1) * mfile.get(
                "f_c_tf_turn_operating_critical", scan=1
            )
            assert np.interp(end, x, y) == pytest.approx(j_op / 1e6)
            assert ax.texts[0].get_position()[0] == pytest.approx((start + end) / 2)
            assert ax.texts[0].get_text() == f"{end - start:.2f} {unit}"

        for ax in fig.axes[:4]:
            assert not isinstance(ax.xaxis.get_minor_locator(), NullLocator)
            assert not isinstance(ax.yaxis.get_minor_locator(), NullLocator)
        surface = fig.axes[3]
        assert surface.azim == 125
        assert not isinstance(surface.zaxis.get_minor_locator(), NullLocator)
    finally:
        plt.close(fig)


def test_tf_field_margin_absent_outside_plot_range(temp_data, mfile_name):
    mfile = MFile(temp_data / mfile_name)
    mfile.data["f_c_tf_turn_operating_critical"].set_scan(1, 0.01)
    fig = plt.figure()
    try:
        plot_tf_superconductor_state(fig, mfile, 1)
        assert not fig.axes[1].patches
        assert not fig.axes[1].texts
    finally:
        plt.close(fig)
