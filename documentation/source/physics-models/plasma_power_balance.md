# Plasma Power Balance

The plasma power balance comprises a global balance and separate ion and electron balances. All powers below are in MW.

!!! warning "Global and species power balance"

    Do not use `icc = 2` together with both species constraints, `icc = 3` and `icc = 4`. The constraints can be redundant and cause the solver Jacobian to lose rank.

    Use either the global balance alone or both species balances.

## Global plasma power balance

This constraint can be activated by stating `icc = 2` in the input file.

This constraint ensures consistency between the transport loss power used for the confinement scaling and the plasma's stored thermal energy and confinement time:

$$
\underbrace{\frac{W_{\text{i}}}{\tau_{\text{E,i}}} + \frac{W_{\text{e}}}{\tau_{\text{E,e}}}}_{\text{Transport loss power}}
= \underbrace{f_{\alpha,\text{dep}}P_{\alpha} + P_{\text{c}} + P_{\text{OH}} + P_{\text{HCD}} - P_{\text{rad}}}_{P_{\text{L}}}
$$

$W_{\text{i}}$ and $W_{\text{e}}$ are the total stored ion and electron thermal energies in MJ. $\tau_{\text{E,i}}$ and $\tau_{\text{E,e}}$ are their energy confinement times in seconds, calculated using the scaling selected by `i_confinement_time`.

The constraint depends on `i_rad_loss`, which governs the radiation contribution to the loss power definition; see [plasma confinement](plasma_confinement.md). The injected heating and current drive contribution $P_{\text{HCD}}$ is included or excluded depending on the `i_plasma_ignited` switch.

----------

## Plasma Species Power Balance

The species balances account for alpha heating, species-specific auxiliary heating, ion-electron energy exchange, and transport losses. The equilibration power $P_{\text{ei}}$ is positive when energy transfers from electrons to ions.

!!! tip "Solving for particle power balance"

    Using `f_temp_plasma_ion_electron` (the ion-to-electron temperature ratio $T_{\text{i}}/T_{\text{e}}$) as an iteration variable gives the solver another degree of freedom to change fusion and equilibration power.

-------------------

## Ion Power Balance

Activate this constraint with `icc = 3` in the input file.

The ion heating must balance ion transport losses:

$$
\underbrace{P_{\text{HCD,i}} + f_{\text{i}} f_{\alpha,\text{dep}}P_{\alpha}
+ P_{\text{c}} + P_{\text{ei}}}_{\text{Ion heating}}
= \underbrace{P_{\text{i,tr}}}_{\text{Ion transport loss}}
$$

Here, $f_{\text{i}}$ is the fraction of deposited alpha power heating ions, and $P_{\text{HCD,i}}$ is the injected power coupled to ions for a non-ignited plasma and zero for an ignited plasma. Non-alpha charged fusion products heat the ions. Positive $P_{\text{ei}}$ adds power to the ions.

## Electron Power Balance

Activate this constraint with `icc = 4` in the input file.

Electron heating must balance electron transport, equilibration, and the radiation loss selected by `i_rad_loss`:

$$
\underbrace{P_{\Omega} + P_{\text{HCD,e}}
+ f_{\text{e}} f_{\alpha,\text{dep}}P_{\alpha}}_{\text{Electron heating}}
= \underbrace{P_{\text{e,tr}} + P_{\text{ei}} + P_{\text{rad}}}_{\text{Electron losses}}
$$

Here, $f_{\text{e}}$ is the fraction of deposited alpha power heating electrons. $P_{\text{HCD,e}}$ is the injected power coupled to electrons for a non-ignited plasma and zero for an ignited plasma. $P_{\text{rad}}$ follows the `i_rad_loss` selection described above. Non-alpha charged fusion products do not appear in the electron heating term.
