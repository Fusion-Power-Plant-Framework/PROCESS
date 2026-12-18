from pathlib import Path

import numpy as np
import pytest

import process.core.data_structure.input as process_input
from process.core.data_structure import check_input
from process.core.data_structure.base import DataStructure
from process.core.exceptions import ProcessValidationError
from process.data_structure.numerics import PROCESSRunMode


@pytest.fixture(autouse=True)
def turn_off_check_process(monkeypatch):
    """These are parser tests; configuration validation is not a part of test."""
    monkeypatch.setattr(check_input, "check_process", lambda *_: None)


def _create_input_file(directory, content: str):
    file_location = directory / "IN.DAT"
    Path(file_location).write_text(content)

    return str(file_location)


@pytest.mark.parametrize(
    ("epsvmc", "expected"),
    [
        (string, 1.0)
        for string in [
            "1.0",
            "1.0D0",
            "1.0d0",
            "1.0e0",
            "1.0E0",
            "1.0D+0",
            "1.0d+0",
            "1.0e+0",
            "1.0E+0",
            "1.0D-0",
            "1.0d-0",
            "1.0e-0",
            "1.0E-0",
            "0.10D1",
            "0.10d1",
            "0.10E1",
            "0.10e1",
            "0.10D+1",
            "0.10d+1",
            "0.10E+1",
            "0.10e+1",
            "10.0D-1",
            "10.0d-1",
            "10.0E-1",
            "10.0e-1",
        ]
    ]
    + [
        (string, 0.0080000000000000002)
        for string in ["0.008", "8.0E-3", "8.0D-3", "8.0d-3", "8.0e-3"]
    ]
    + [("0.546816593988753", 0.546816593988753)],
)
def test_parse_real(epsvmc, expected, tmp_path):
    """Tests the parsing of real numbers into PROCESS.

    Program to get the expected value for 0.008 provided at https://github.com/ukaea/PROCESS/pull/3067
    """
    input_file = _create_input_file(tmp_path, f"epsvmc = {epsvmc}")
    ds = DataStructure.from_indat(input_file)

    assert ds.numerics.epsvmc == expected


@pytest.mark.parametrize(
    "value", [0.546816593988753, 0.13134204235647895, 0.75, 0.7, 0.3, 0.1293140904093427]
)
def test_exact_parsing(value, tmp_path):
    """Tests the parsing of real numbers into PROCESS.

    These tests failed using the old input parser and serve to show that
    the Python parser generally produces more accurate floats and accumulates
    less error.
    """
    input_file = _create_input_file(tmp_path, f"epsvmc = {value}")
    ds = DataStructure.from_indat(input_file)

    assert ds.numerics.epsvmc == value


def test_parse_input(tmp_path):
    input_file = _create_input_file(
        tmp_path,
        (
            "runtitle = my run title\ni_process_run_mode = -2\nepsvmc = 0.6\nboundl(1) "
            "= 0.5"
        ),
    )
    ds = DataStructure.from_indat(input_file)

    assert ds.globals.runtitle == "my run title"
    assert ds.numerics.i_process_run_mode == PROCESSRunMode.EVALUATION
    assert pytest.approx(ds.numerics.epsvmc) == 0.6
    assert pytest.approx(ds.numerics.boundl[0]) == 0.5


def test_input_choices(tmp_path):
    input_file = _create_input_file(tmp_path, ("i_process_run_mode = -1"))

    with pytest.raises(ProcessValidationError, match="i_process_run_mode"):
        DataStructure.from_indat(input_file)


@pytest.mark.parametrize(
    ("input_file_value"), [(-0.01,), (1.1,)], ids=("violate lower", "violate upper")
)
def test_input_range(tmp_path, input_file_value):
    input_file = _create_input_file(tmp_path, (f"epsvmc = {input_file_value}"))

    # check that the test data doesn't change
    assert process_input.INPUT_VARIABLES["epsvmc"].range == (0.0, 1.0)

    with pytest.raises(ProcessValidationError, match="epsvmc"):
        DataStructure.from_indat(input_file)


def test_input_array_when_not(tmp_path):
    input_file = _create_input_file(tmp_path, ("epsvmc(1) = 0.5"))

    with pytest.raises(ProcessValidationError, match="epsvmc"):
        DataStructure.from_indat(input_file)


def test_input_not_array_when_is(tmp_path):
    input_file = _create_input_file(tmp_path, ("boundl = 0.5"))

    with pytest.raises(ProcessValidationError, match="boundl"):
        DataStructure.from_indat(input_file)


def test_input_float_when_int(tmp_path):
    input_file = _create_input_file(tmp_path, ("i_process_run_mode = 0.5"))

    with pytest.raises(ProcessValidationError, match="i_process_run_mode"):
        DataStructure.from_indat(input_file)


def test_input_array(tmp_path):
    input_file = _create_input_file(
        tmp_path, ("f_nd_impurity_electrons = 0.1, 0.2, 1.0, 0.0, 1.0e2")
    )

    ds = DataStructure.from_indat(input_file)
    np.testing.assert_array_equal(
        ds.impurity_radiation.f_nd_impurity_electrons[:6], [0.1, 0.2, 1.0, 0.0, 1.0e2, 0]
    )


def test_input_on_new_data_structure(tmp_path):
    input_file = _create_input_file(tmp_path, ("windspeed = 1.22"))
    ds = DataStructure.from_indat(input_file)
    assert ds.water_use.windspeed == pytest.approx(1.22)
