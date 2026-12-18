"""TF superconductor critical-surface summary plots."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.ticker import AutoMinorLocator
from scipy.optimize import brentq

from process.models import superconductors
from process.models.superconductors import SuperconductorModel

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from process.core.io.mfile import MFile

logger = logging.getLogger(__name__)


def plot_tf_superconductor_state(fig: Figure, mfile: MFile, scan: int) -> None:
    """Plot the TF operating point and critical-current surface for one scan."""
    required = (
        "i_tf_sc_mat",
        "b_tf_inboard_peak_with_ripple",
        "temp_tf_operating",
        "j_tf_superconductor_critical",
        "f_c_tf_turn_operating_critical",
    )
    missing = [name for name in required if name not in mfile.data]
    if "i_tf_sc_mat" not in missing:
        model = SuperconductorModel(mfile.get("i_tf_sc_mat", scan=scan))
        if model == SuperconductorModel.USER_DEFINED_NB3SN:
            missing.extend(
                name
                for name in (
                    "b_tf_superconductor_critical_zero_temp_strain",
                    "temp_tf_superconductor_critical_zero_field_strain",
                )
                if name not in mfile.data
            )
        if model == SuperconductorModel.HAZELTON_ZHAI_REBCO:
            missing.extend(
                name
                for name in (
                    "dr_tf_hts_tape",
                    "dx_tf_hts_tape_rebco",
                    "dx_tf_hts_tape_total",
                )
                if name not in mfile.data
            )
    if missing:
        logger.warning("Cannot plot TF critical surface: MFILE is missing %s", missing)
        fig.text(
            0.5, 0.5, "TF critical surface unavailable: missing MFILE data", ha="center"
        )
        return

    model = SuperconductorModel(mfile.get("i_tf_sc_mat", scan=scan))
    b_op = mfile.get("b_tf_inboard_peak_with_ripple", scan=scan)
    t_op = mfile.get("temp_tf_operating", scan=scan)
    j_crit = mfile.get("j_tf_superconductor_critical", scan=scan)
    j_op = j_crit * mfile.get("f_c_tf_turn_operating_critical", scan=scan)
    if not all(np.isfinite(v) and v > 0 for v in (b_op, t_op, j_crit, j_op)):
        logger.warning("Cannot plot TF critical surface: invalid operating point")
        fig.text(
            0.5,
            0.5,
            "TF critical surface unavailable: invalid operating point",
            ha="center",
        )
        return

    b_c0 = model.b_crit_zero_field_strain
    t_c0 = model.temp_crit_zero_field_strain
    if model == SuperconductorModel.USER_DEFINED_NB3SN:
        b_c0 = mfile.get("b_tf_superconductor_critical_zero_temp_strain", scan=scan)
        t_c0 = mfile.get("temp_tf_superconductor_critical_zero_field_strain", scan=scan)
        if not all(np.isfinite(v) and v > 0 for v in (b_c0, t_c0)):
            logger.warning("Cannot plot TF critical surface: invalid critical limits")
            fig.text(
                0.5, 0.5, "TF critical surface unavailable: invalid limits", ha="center"
            )
            return

    strain = 0.0
    strain_models = {
        SuperconductorModel.ITER_NB3SN,
        SuperconductorModel.USER_DEFINED_NB3SN,
        SuperconductorModel.WST_NB3SN,
        SuperconductorModel.DURHAM_NBTI,
        SuperconductorModel.DURHAM_REBCO,
    }
    if model in strain_models:
        candidates = []
        for names in (
            ("strain_z_tf_inboard_wp", "str_wp"),
            ("strain_tf_superconductor_residual", "str_tf_con_res"),
        ):
            name = next((name for name in names if name in mfile.data), None)
            if name is not None:
                candidates.append(mfile.get(name, scan=scan))
        matches = []
        if len(candidates) == 2:
            for candidate in candidates:
                if not np.isfinite(candidate):
                    continue
                effective_strain = candidate
                if model in {
                    SuperconductorModel.ITER_NB3SN,
                    SuperconductorModel.USER_DEFINED_NB3SN,
                    SuperconductorModel.WST_NB3SN,
                }:
                    effective_strain = np.clip(candidate, -0.005, 0.005)
                    surface = (
                        superconductors.western_superconducting_nb3sn
                        if model == SuperconductorModel.WST_NB3SN
                        else superconductors.itersc
                    )
                else:
                    if model == SuperconductorModel.DURHAM_REBCO:
                        effective_strain = np.clip(candidate, -0.007, 0.007)
                    surface = (
                        superconductors.gl_nbti
                        if model == SuperconductorModel.DURHAM_NBTI
                        else superconductors.gl_rebco
                    )
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    current = surface(
                        np.float64(t_op), np.float64(b_op), effective_strain, b_c0, t_c0
                    )[0]
                if np.isfinite(current) and np.isclose(current, j_crit, rtol=1e-4):
                    matches.append(effective_strain)
        if not matches or (len(matches) > 1 and matches[0] != matches[1]):
            logger.warning(
                "Cannot plot TF critical surface: selected strain cannot be "
                "determined from the MFILE"
            )
            fig.text(
                0.5,
                0.5,
                "TF critical surface unavailable: selected strain is ambiguous",
                ha="center",
            )
            return
        strain = matches[0]

    if model in {
        SuperconductorModel.ITER_NB3SN,
        SuperconductorModel.USER_DEFINED_NB3SN,
        SuperconductorModel.WST_NB3SN,
    }:
        strain = np.clip(strain, -0.005, 0.005)
        constants = (
            (50.06, 0.00312)
            if model == SuperconductorModel.WST_NB3SN
            else (44.48, 0.00256)
        )
        _, b_limit, t_limit = superconductors._bottura_strain_scaling(
            constants[0], 0.0, constants[1], strain, b_c0, t_c0
        )
    elif model == SuperconductorModel.DURHAM_REBCO:
        strain = np.clip(strain, -0.007, 0.007)

    tape_dimensions = ()
    if model == SuperconductorModel.HAZELTON_ZHAI_REBCO:
        tape_dimensions = tuple(
            mfile.get(name, scan=scan)
            for name in (
                "dr_tf_hts_tape",
                "dx_tf_hts_tape_rebco",
                "dx_tf_hts_tape_total",
            )
        )
        if not all(np.isfinite(v) and v > 0 for v in tape_dimensions):
            logger.warning("Cannot plot TF critical surface: invalid tape dimensions")
            fig.text(
                0.5, 0.5, "TF critical surface unavailable: invalid tape", ha="center"
            )
            return

    def evaluate(b: float, temp: float) -> float:  # noqa: PLR0911
        """Evaluate the same current-density convention as the TF coil model.

        Raises
        ------
        ValueError
            If the superconductor model is unsupported.
        """
        match model:
            case (
                SuperconductorModel.ITER_NB3SN
                | SuperconductorModel.USER_DEFINED_NB3SN
                | SuperconductorModel.WST_NB3SN
            ):
                if b >= b_limit or temp >= t_limit:
                    return 0.0
                surface = (
                    superconductors.western_superconducting_nb3sn
                    if model == SuperconductorModel.WST_NB3SN
                    else superconductors.itersc
                )
                return max(0.0, surface(temp, b, strain, b_c0, t_c0)[0])
            case SuperconductorModel.BI2212:
                if temp > 20.0 or b < 6.0 or b * np.exp(0.168 * (temp - 4.2)) > 104.0:
                    return np.nan
                return max(0.0, superconductors.bi2212(b, 0.0, temp, 1.0)[0])
            case SuperconductorModel.OLD_LUBELL_NBTI:
                if b >= b_c0 or temp >= t_c0 * (1 - b / b_c0) ** 0.59:
                    return 0.0
                return max(
                    0.0, superconductors.jcrit_nbti(temp, b, 1.0e10, b_c0, t_c0)[0]
                )
            case SuperconductorModel.CROCO_REBCO:
                return max(0.0, superconductors._jcrit_rebco_kernel(temp, b, t_c0, b_c0))
            case SuperconductorModel.DURHAM_NBTI | SuperconductorModel.DURHAM_REBCO:
                if temp >= t_c0:
                    return 0.0
                surface = (
                    superconductors.gl_nbti
                    if model == SuperconductorModel.DURHAM_NBTI
                    else superconductors.gl_rebco
                )
                value, b_critical, _ = surface(temp, b, strain, b_c0, t_c0)
                return max(0.0, value) if b < b_critical and np.isfinite(value) else 0.0
            case SuperconductorModel.HAZELTON_ZHAI_REBCO:
                if temp >= t_c0 or b >= b_c0 * (1.0 - temp / t_c0) ** 1.4:
                    return 0.0
                return max(
                    0.0,
                    superconductors.hijc_rebco(temp, b, b_c0, t_c0, *tape_dimensions)[0],
                )
        raise ValueError(f"Unsupported superconductor model: {model}")

    # Bi-2212 returns strand density; the TF model applies strain and copper fractions.
    # The ratio at the operating point converts the whole surface to the same basis.
    scale = 1.0
    if model == SuperconductorModel.BI2212:
        reference = evaluate(b_op, t_op)
        if not np.isfinite(reference) or reference <= 0:
            logger.warning(
                "Cannot plot TF critical surface: Bi-2212 operating point "
                "outside validity range"
            )
            fig.text(
                0.5,
                0.5,
                "TF critical surface unavailable: Bi-2212 outside validity range",
                ha="center",
            )
            return
        scale = j_crit / reference

    b_max = 1.6 * b_op
    if model == SuperconductorModel.BI2212:
        b_max_valid = np.nextafter(104.0 * np.exp(-0.168 * (t_op - 4.2)), 0.0)
        b_max = min(b_max, b_max_valid)
    elif model in {
        SuperconductorModel.ITER_NB3SN,
        SuperconductorModel.USER_DEFINED_NB3SN,
        SuperconductorModel.WST_NB3SN,
    }:
        b_max_valid = b_limit
    else:
        b_max_valid = b_c0

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        while b_max < b_max_valid:
            current = evaluate(np.float64(b_max), np.float64(t_op)) * scale
            if not np.isfinite(current):
                logger.warning("Cannot extend TF critical surface: invalid field value")
                break
            if current <= j_op:
                break
            b_max = min(1.5 * b_max, b_max_valid)

    bs = np.unique(np.append(np.linspace(0.3 * b_op, b_max, 80), b_op))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        j_field = np.array([evaluate(b, np.float64(t_op)) * scale for b in bs])
        crossings = np.flatnonzero(
            (j_field[:-1] >= j_op)
            & (j_field[1:] <= j_op)
            & (j_field[:-1] > j_field[1:])
            & (bs[:-1] >= b_op)
        )
        if crossings.size:
            i = crossings[0]
            crossing = brentq(
                lambda b: evaluate(np.float64(b), np.float64(t_op)) * scale - j_op,
                bs[i],
                bs[i + 1],
            )
            bs = np.unique(np.append(bs, crossing))
    ts = np.unique(
        np.append(
            np.linspace(
                min(2.0, t_op / 2),
                max(2 * t_op, min(t_c0 or 20.0, 0.4 * (t_c0 or 20.0) + 12)),
                80,
            ),
            t_op,
        )
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        j_grid = np.array([[evaluate(b, t) * scale for b in bs] for t in ts])

    j_vs_b = j_grid[np.searchsorted(ts, t_op)]
    j_vs_t = j_grid[:, np.searchsorted(bs, b_op)]
    ax_bt = fig.add_subplot(221)
    ax_jb = fig.add_subplot(223)
    ax_jt = fig.add_subplot(224)
    ax_surface = fig.add_subplot(222, projection="3d")
    ax_bt.set_position([0.08, 0.53, 0.38, 0.38])
    ax_surface.set_position([0.54, 0.49, 0.4, 0.44])
    ax_jb.set_position([0.08, 0.1, 0.33, 0.3])
    ax_jt.set_position([0.57, 0.1, 0.33, 0.3])
    contour = ax_bt.contourf(
        bs,
        ts,
        j_grid / 1e6,
        levels=np.linspace(0, 3 * j_op / 1e6, 16),
        cmap="viridis",
        extend="max",
    )
    fig.colorbar(contour, ax=ax_bt, label="$J_c$ [MA/m$^2$]")
    finite = j_grid[np.isfinite(j_grid)]
    if finite.size and finite.min() < j_op < finite.max():
        ax_bt.contour(bs, ts, j_grid, levels=[j_op], colors="white", linestyles="--")
        ax_bt.plot([], [], "--", color="white", label="$J_c = J_{op}$")
    ax_bt.plot(
        b_op,
        t_op,
        "*",
        color="tab:red",
        markersize=14,
        markeredgecolor="white",
        label="Operating point",
    )
    title = f"{model.full_name}: critical surface"
    if model in strain_models:
        title += f" at $\\epsilon$ = {strain:.2e}"
    ax_bt.set(xlabel="Magnetic field $B$ [T]", ylabel="Temperature $T$ [K]", title=title)
    ax_bt.legend(facecolor="lightgrey")

    b_grid, t_grid = np.meshgrid(bs, ts)
    ax_surface.plot_surface(
        b_grid, t_grid, j_grid / 1e6, cmap="viridis", alpha=0.6, rcount=81, ccount=81
    )
    j_op_plot = j_op / 1e6
    ax_surface.plot([bs[0], b_op], [t_op, t_op], [j_op_plot, j_op_plot], "r--")
    ax_surface.plot([b_op, b_op], [ts[0], t_op], [j_op_plot, j_op_plot], "r--")
    ax_surface.plot([b_op, b_op], [t_op, t_op], [0, j_op_plot], "r--")
    ax_surface.plot([b_op], [t_op], [j_op_plot], "r*", markersize=10)
    ax_surface.set(
        xlabel="$B$ [T]",
        ylabel="$T$ [K]",
        zlabel="$J_c$ [MA/m$^2$]",
        title="3D critical surface",
    )
    ax_surface.view_init(elev=25, azim=125)
    ax_surface.grid(False)
    for ax in (ax_bt, ax_jb, ax_jt, ax_surface):
        ax.minorticks_on()
    ax_surface.zaxis.set_minor_locator(AutoMinorLocator())

    for ax, x, values, operating, label in (
        (ax_jb, bs, j_vs_b, b_op, "Magnetic field $B$ [T]"),
        (ax_jt, ts, j_vs_t, t_op, "Temperature $T$ [K]"),
    ):
        ax.plot(x, values / 1e6, color="tab:blue", label="$J_c$")
        ax.plot(
            operating, j_op / 1e6, "*", color="tab:red", markersize=12, label="Operating"
        )
        ax.set_xlim(ax.get_xlim())
        j_critical_at_operating = values[np.searchsorted(x, operating)] / 1e6
        if np.isfinite(j_critical_at_operating):
            ax.plot(
                [operating, operating],
                [j_op_plot, j_critical_at_operating],
                color="tab:red",
                linestyle="--",
                linewidth=1,
                zorder=1.5,
            )
            ax.plot(
                [ax.get_xlim()[0], operating],
                [j_critical_at_operating, j_critical_at_operating],
                color="tab:red",
                linestyle="--",
                linewidth=1,
                zorder=1.5,
            )
        else:
            logger.warning("Cannot draw TF critical-current guide at operating point")
        crossings = np.flatnonzero(
            (values[:-1] >= j_op)
            & (values[1:] <= j_op)
            & (values[:-1] > values[1:])
            & (x[:-1] >= operating)
        )
        if crossings.size:
            i = crossings[0]
            crossing = x[i] + (j_op - values[i]) * (x[i + 1] - x[i]) / (
                values[i + 1] - values[i]
            )
            ax.plot(
                [operating, crossing],
                [j_op_plot, j_op_plot],
                color="tab:red",
                linestyle="--",
                linewidth=1,
                zorder=1.5,
            )
            ax.plot(
                [crossing, crossing],
                [0, j_op_plot],
                color="tab:red",
                linestyle="--",
                linewidth=1,
                zorder=1.5,
            )
            ax.axvspan(operating, crossing, color="tab:red", alpha=0.15)
            ax.text(
                (operating + crossing) / 2,
                0.75,
                f"{crossing - operating:.2f} {'T' if ax is ax_jb else 'K'}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                rotation=90,
            )
        y_max = 3 * j_op_plot
        if np.isfinite(j_critical_at_operating):
            y_max = max(y_max, 1.05 * j_critical_at_operating)
        ax.set(xlabel=label, ylabel="$J_c$ [MA/m$^2$]", ylim=(0, y_max))
        secondary = ax.secondary_yaxis(
            "right",
            functions=(
                lambda current: current / j_op_plot,
                lambda fraction: fraction * j_op_plot,
            ),
        )
        secondary.set_ylabel("$J_c / J_{op}$")
        secondary.minorticks_on()
        ax.grid(alpha=0.3)
        ax.legend()
