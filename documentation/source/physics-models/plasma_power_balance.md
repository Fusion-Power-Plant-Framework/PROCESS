# Plasma Power Balance

PROCESS solutions model a steady-state plasma in which the total heating power is balanced by radiation and thermal transport losses. This is referred to as the plasma power balance.

This can be enforced collectively for the ion and electron populations (the global power balance) or separately for each species.

## Core and edge regions

For the purposes of the plasma power balance, PROCESS distinguishes between two spatial regions in the plasma: the core and the edge. The radial extent of the core is defined by the normalised plasma radius `radius_plasma_core_norm`. The edge region extends from the core boundary to the last closed flux surface (LCFS).

The core-edge boundary is a modelling convention used to distinguish between radiation losses in the two regions, as illustrated in the schematic below. Core radiation, $P_{\text{rad,core}}$, reduces the power available for outward thermal transport through the bulk of the plasma, whereas edge radiation, $P_{\text{rad,edge}}$, is treated as a loss on power that has already been transported outwards. 

Empirical energy confinement scalings generally depend on a characteristic loss power, referred to here as the confinement loss power. This is calculated as the total plasma heating power minus a specified contribution from plasma radiation.

Different confinement scalings adopt different radiation conventions. In PROCESS, the radiation contribution subtracted from the total heating power is controlled by `i_rad_loss`, allowing total plasma radiation, reduced core radiation only, or no radiation to be subtracted. Distinguishing between core and edge radiation allows the confinement loss power to be defined consistently with the selected scaling.

The power crossing the LCFS is referred to as the separatrix power, $P_{\text{sep}}$. Unlike the confinement loss power, the separatrix power accounts for radiation losses in both the core and edge regions, irrespective of the radiation convention selected by `i_rad_loss`.

The separatrix power enters the scrape-off layer (SOL) and provides the link between the confined plasma power balance and the divertor power balance.

![Schematic of the core and edge radiation losses and the separatrix power entering the scrape-off layer](../img/plasma_regions.svg)

## Global plasma power balance

The plasma comprises a population of ions and electrons confined by a magnetic field formed through a combination of externally generated magnetic fields and the current flowing through the plasma.

The plasma must be maintained at sufficiently high temperatures for fusion reactions to occur. Charged fusion products deposit energy into the plasma, providing a source of internal heating. Additional heating is provided by ohmic dissipation due to the electrical resistivity of the plasma and by external heating and current drive systems.

The plasma continuously loses energy through radiation and thermal transport. The energy confinement time, $\tau_{\text{E}}$, characterises the ability of the plasma to retain its stored thermal energy in the presence of transport losses.

The global plasma power balance is a steady-state thermal equilibrium condition and is one of the [governing equations](../solver/solver-guide.md) defining a PROCESS solution. It is enforced through the equality constraint `icc = 2`.

The constraint ensures that the stored thermal energy of the plasma remains constant by balancing the total heating power against the total power losses:

$$
P_{\text{heat}} = P_{\text{loss,total}}
$$

### Plasma heating power

The total heating power is given by:

$$
P_{\text{heat}} =
f_{\alpha,\text{dep}}P_{\alpha}
+ P_{\text{c}}
+ P_{\text{OH}}
+ P_{\text{HCD}}
$$

where:

- $P_{\alpha}$ is the alpha particle power produced by fusion reactions.
- $f_{\alpha,\text{dep}}$ is the fraction of alpha particle power deposited in the plasma.
- $P_{\text{c}}$ is the heating power from non-alpha charged fusion products.
- $P_{\text{OH}}$ is the ohmic heating power.
- $P_{\text{HCD}}$ is the heating power deposited by external heating and current drive systems.

The external heating and current drive contribution, $P_{\text{HCD}}$, is zero when the plasma is assumed to be ignited (`i_plasma_ignited = 1`).

### Plasma power losses

The total power losses are represented by the sum of the radiation and thermal transport contributions:

$$
P_{\text{loss,total}} =
P_{\text{rad}} + P_{\text{transport}}
$$

where $P_{\text{rad}}$ is the radiation loss power accounted for explicitly in the power balance, and $P_{\text{transport}}$ is the corresponding thermal transport loss power.

The definition of these contributions depends on the radiation convention adopted in the energy confinement model.

### Energy confinement and loss power

In PROCESS, the energy confinement time is determined using empirical confinement scalings. Most of these scalings require a characteristic loss power, $P_{\text{loss}}$ (`p_plasma_loss_mw`), as an input.

The confinement loss power is calculated by subtracting the radiation contribution selected by `i_rad_loss` from the total heating power:

$$
P_{\text{loss}} =
P_{\text{heat}} - P_{\text{rad}}
$$

The radiation contribution is defined as:

$$
P_{\text{rad}} =
\begin{cases}
P_{\text{rad,core}} + P_{\text{rad,edge}}
& \text{Full radiation} \\
P_{\text{rad,core}}
& \text{Core radiation only} \\
0
& \text{No radiation}
\end{cases}
$$

!!! note "Core radiation reduction"

    The core radiation contribution used in the confinement loss power calculation can be modified using `f_p_plasma_core_rad_reduction`. A value of 1.0 corresponds to no reduction in core radiation and should be used unless there is a specific physical or modelling justification for reducing this contribution.

The appropriate radiation convention depends on the definition of the loss power used in the selected empirical confinement scaling. See [plasma confinement](plasma_confinement.md) for further details.

When the global plasma power balance is satisfied, the confinement loss power is equal to the thermal transport loss power:

$$
P_{\text{loss}} = P_{\text{transport}}
$$

### Separatrix power

Unlike the confinement loss power, the separatrix power represents the physical power crossing the last closed flux surface into the scrape-off layer.

Under steady-state conditions, the separatrix power accounts for radiation losses in both the core and edge regions:

$$
P_{\text{sep}} =
P_{\text{heat}}
- P_{\text{rad,core}}
- P_{\text{rad,edge}}
$$

When the full core radiation power is subtracted in the confinement loss power definition, the separatrix power can therefore be expressed as:

$$
P_{\text{sep}} =
P_{\text{loss}} - P_{\text{rad,edge}}
$$

The confinement loss power and separatrix power are therefore not generally equivalent.

## Plasma species power balance

Rather than enforcing thermal equilibrium collectively for the ion and electron populations, the power balance can be enforced separately for each species.

The species balances account for the distribution of heating power between the ions and electrons, their respective thermal transport losses, and the exchange of thermal energy between the two populations.

The ion-electron equilibration power, $P_{\text{ei}}$, is positive when energy is transferred from electrons to ions and negative when energy is transferred from ions to electrons.

The deposited alpha power is distributed between the two species according to the fractions $f_{\alpha,\text{i}}$ and $f_{\alpha,\text{e}}$, such that:

$$
f_{\alpha,\text{i}} + f_{\alpha,\text{e}} = 1
$$

Similarly, the external heating and current drive power is distributed between the two species:

$$
P_{\text{HCD,i}} + P_{\text{HCD,e}}
= P_{\text{HCD}}
$$

Both external heating contributions are zero when the plasma is assumed to be ignited (`i_plasma_ignited = 1`).

Summing the ion and electron power balances recovers the global power balance, since the equilibration terms cancel. The three equality constraints are therefore not independent.

!!! warning "Constraint redundancy"

    Do not activate the global power balance (`icc = 2`) together with both species power balances (`icc = 3` and `icc = 4`). The resulting redundancy can cause the solver Jacobian to lose rank.

    Use either the global power balance alone or both species power balances.

!!! tip "Solving for species power balance"

    Using `f_temp_plasma_ion_electron` (the ion-to-electron temperature ratio $T_{\text{i}}/T_{\text{e}}$) as an iteration variable provides an additional degree of freedom when solving the species power balances.

### Ion power balance

The ion power balance is enforced through the equality constraint `icc = 3`.

The net ion heating power must balance the ion thermal transport losses:

$$
\underbrace{
P_{\text{HCD,i}}
+ f_{\alpha,\text{i}} f_{\alpha,\text{dep}}P_{\alpha}
+ P_{\text{c}}
+ P_{\text{ei}}
}_{\text{Net ion heating}}
=
\underbrace{
P_{\text{transport,i}}
}_{\text{Ion transport losses}}
$$

where:

- $f_{\alpha,\text{i}}$ is the fraction of deposited alpha power heating the ions.
- $P_{\text{HCD,i}}$ is the external heating and current drive power coupled to the ions.

Non-alpha charged fusion product heating is attributed to the ion population.

### Electron power balance

The electron power balance is enforced through the equality constraint `icc = 4`.

The electron heating power must balance the electron thermal transport losses, radiation losses and net energy transfer to the ions:

$$
\underbrace{
P_{\text{OH}}
+ P_{\text{HCD,e}}
+ f_{\alpha,\text{e}} f_{\alpha,\text{dep}}P_{\alpha}
}_{\text{Electron heating}}
=
\underbrace{
P_{\text{transport,e}}
+ P_{\text{ei}}
+ P_{\text{rad}}
}_{\text{Net electron losses}}
$$

where:

- $f_{\alpha,\text{e}}$ is the fraction of deposited alpha power heating the electrons.
- $P_{\text{HCD,e}}$ is the external heating and current drive power coupled to the electrons.

Ohmic heating and radiation losses are attributed to the electron population. The radiation contribution, $P_{\text{rad}}$, follows the same definition selected by `i_rad_loss` as in the global power balance.