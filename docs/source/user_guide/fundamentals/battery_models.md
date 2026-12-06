# Battery Models

References for the battery models used in PyBaMM simulations can be found calling
```python
pybamm.print_citations()
```
However, each model can be defined in slightly different ways depending on the paper. For this reason, this page states some of the standard battery models with the exact definition used in PyBaMM. The goal is not to provide a thorough explanation of the models, but just to state them. For more details, we strongly advise the reader to follow the references provided in this page.

## Lithium-ion battery models

The standard models for lithium-ion batteries can be classified in a hierarchical structure, from simple to complex. Here, as shown in the figure, we focus on the SPM, SPMe and DFN models. This hierarchy, and how the models are derived, is discussed in a lot more detail in the review article by [Brosa Planella et al. (2022)](https://doi.org/10.1088/2516-1083/ac7d31).

![A diagram showing the hierarchy of lithium-ion battery models, from simple (SPM) to complex (DFN). The diagram also includes what each model captures and misses compared to the others.](../../../_static/model_hierarchy.png)

These models impose conservation of lithium and charge, so the variables we are interested in are the lithium concentration in the solid and electrolyte phases, $c_k$ and $c_\mathrm{e}$ respectively, and the electric potential in the solid and electrolyte phases, $\phi_k$ and $\phi_\mathrm{e}$ respectively. The subscript $k \in \{\mathrm{n}, \mathrm{p}\}$ denotes the negative and positive electrodes, respectively.

**Important remark:** these models account for the electrochemistry of the battery, and thus do not include thermal and degradation effects. These effects can be added to the electrochemical models as additional equations (through the PyBaMM model options).

The parameters involved in these models are defined in the following table (where parameters with $k \in \{\mathrm{n}, \mathrm{s}, \mathrm{p}\}$ may have different values for each electrode and the separator):

| Symbol | Description | Units |
|:------:|:-----------:|:-----:|
| $R_k$ | Particle radius | m |
| $L_k$ | Electrode/separator thickness | m |
| $D_k (c_k)$ | Electrode particle diffusivity | m $^2$ s $^{-1}$ |
| $\sigma_k$ | Effective electrode conductivity | S m $^{-1}$ |
| $U_k (c_k)$ | Open-circuit potential | V |
| $j_{0 k} (c_k, c_\mathrm{e})$ | Exchange current density | A m $^{-2}$ |
| $\varepsilon_{\mathrm{s}, k}$ | Solid phase volume fraction | - |
| $\varepsilon$ | Porosity | - |
| $\mathcal{B}$ | Transport efficiency | - |
| $D_\mathrm{e}(c_\mathrm{e})$ | Electrolyte diffusivity | m $^2$ s $^{-1}$ |
| $\kappa_\mathrm{e}(c_\mathrm{e})$ | Electrolyte conductivity | S m $^{-1}$ |
| $t^+(c_\mathrm{e})$ | Transference number | - |
| $f_\mathrm{therm}(c_\mathrm{e})$ | Thermodynamic factor | - |
| $c_\mathrm{e0}$ | Initial electrolyte concentration | mol m $^{-3}$ |
| $T$ | Temperature | K |
| $i_\mathrm{app}$ | Applied current density | A m $^{-2}$ |

The surface area per unit volume $a_k$ is defined as $a_k = 3 \varepsilon_{\mathrm{s}, k}/ R_k$. The two physical constants appearing in the models are the Faraday constant $F$ and the gas constant $R$. The applied current density $i_\mathrm{app}$ is positive for discharge.

Note that not all models use all of these parameters. For example, the SPM only uses a subset.

### Single particle model (SPM)
The SPM is the simplest of the three models considered here. It assumes that the active material particles in each electrode behave similarly, so they can be described by an averaged particle. The model considers two particles: one for the positive electrode and one for the negative electrode, where we model the lithium concentration as a function of space and time, denoted as $c_\mathrm{p}$ and $c_\mathrm{n}$ respectively. The model assumes spherical symmetry and the domains are $0 \leq r \leq R_k$. Two (independent) diffusion equations need to be solved for the two particles, and any additional quantities (such as the cell voltage) are computed from explicit expressions.

In PyBaMM, the Single Particle Model is defined as follows:

$$\begin{align}
\frac{\partial c_\mathrm{n}}{\partial t} &= \frac{1}{r^2} \frac{\partial}{\partial r} \left (r^2 D_\mathrm{n} (c_\mathrm{n}) \frac{\partial c_\mathrm{n}}{\partial r} \right), & \text{ in } \quad 0 < r < R_\mathrm{n},\\
\frac{\partial c_\mathrm{p}}{\partial t} &= \frac{1}{r^2} \frac{\partial}{\partial r} \left (r^2 D_\mathrm{p} (c_\mathrm{p}) \frac{\partial c_\mathrm{p}}{\partial r} \right), & \text{ in } \quad 0 < r < R_\mathrm{p},
\end{align}$$

with boundary conditions

$$\begin{align}
\frac{\partial c_\mathrm{n}}{\partial r} &= 0, & \text{ at } \quad r = 0,\\
-D_\mathrm{n} (c_\mathrm{n}) \frac{\partial c_\mathrm{n}}{\partial r} &= \frac{i_\mathrm{app}(t)}{a_\mathrm{n} L_\mathrm{n} F}, & \text{ at } \quad r = R_\mathrm{n},\\
\frac{\partial c_\mathrm{p}}{\partial r} &= 0, & \text{ at } \quad r = 0,\\
-D_\mathrm{p} (c_\mathrm{p}) \frac{\partial c_\mathrm{p}}{\partial r} &= -\frac{i_\mathrm{app}(t)}{a_\mathrm{p} L_\mathrm{p} F}, & \text{ at } \quad r = R_\mathrm{p},
\end{align}$$

and initial conditions

$$\begin{align}
c_\mathrm{n}(r, 0) &= c_\mathrm{n0}(r), \\
c_\mathrm{p}(r, 0) &= c_\mathrm{p0}(r).
\end{align}$$

The voltage can then be computed from $c_\mathrm{n}$ and $c_\mathrm{p}$ as

$$\begin{align}
V(t) &= U_\mathrm{p}(c_\mathrm{p}(R_\mathrm{p}, t)) - U_\mathrm{n}(c_\mathrm{n}(R_\mathrm{n}, t)) \\
& \quad - \frac{2 R T}{F} \mathrm{arcsinh} \left(\frac{i_\mathrm{app}(t)}{2 a_\mathrm{n} L_\mathrm{n} j_{0\mathrm{n}}} \right) - \frac{2 R T}{F} \mathrm{arcsinh} \left(\frac{i_\mathrm{app}(t)}{2 a_\mathrm{p} L_\mathrm{p} j_{0\mathrm{p}}} \right),\nonumber
\end{align}$$

where the exchange current densities $j_{0\mathrm{n}}$ and $j_{0\mathrm{p}}$ are evaluated at the particle surface concentrations and the initial electrolyte concentration, and can be defined in the parameter set by the user.

### Single particle model with electrolyte (SPMe)
The SPMe enhances the SPM by including the electrolyte. This model is more complex than the SPM, but still relatively simple. In addition to the two particles, the model considers the electrolyte concentration $c_\mathrm{e}$ across the thickness of the cell $0 \leq x \leq L$ (where $L = L_\mathrm{n} + L_\mathrm{s} + L_\mathrm{p}$).

The equations for the particles are the same as in the SPM. The equation for the electrolyte concentration is given by

$$\begin{equation}
\varepsilon\frac{\partial c_\mathrm{e}}{\partial t} = \frac{\partial}{\partial x} \left(D_\mathrm{e}(c_\mathrm{e}) \mathcal{B} \frac{\partial c_\mathrm{e}}{\partial x} - \frac{t^+(c_\mathrm{e})}{F} i_\mathrm{e}\right) + \frac{1}{F} \frac{\partial i_\mathrm{e}}{\partial x},
\end{equation}$$

with boundary conditions

$$\begin{align}
\frac{\partial c_\mathrm{e}}{\partial x} &= 0, & \text{ at } \quad x = 0 \quad \text{and} \quad x = L,
\end{align}$$

and initial condition

$$\begin{align}
c_\mathrm{e}(x, 0) &= c_\mathrm{e0}.
\end{align}$$

The current in the electrolyte can be explicitly computed as

$$\begin{equation}
i_\mathrm{e}(x, t) = \begin{cases}
\dfrac{i_\mathrm{app}(t)}{L_\mathrm{n}} x, & \text{ in } \quad 0 \leq x < L_\mathrm{n},\\
i_\mathrm{app}(t), & \text{ in } \quad L_\mathrm{n} \leq x < L - L_\mathrm{p},\\
\dfrac{i_\mathrm{app}(t)}{L_\mathrm{p}} (L - x), & \text{ in } \quad L - L_\mathrm{p} \leq x \leq L.
\end{cases}
\end{equation}$$

The electrolyte potential is obtained by integrating the expression for the electrolyte current (see the DFN model below) with this known current,

$$\begin{equation}
\phi_\mathrm{e}(x, t) = \phi_\mathrm{e}(0, t) + \eta_\mathrm{c}(x, t) - \Delta \phi_\mathrm{e}(x, t),
\end{equation}$$

where

$$\begin{align}
\eta_\mathrm{c}(x, t) &= \frac{2 R T}{F} \int_0^x (1 - t^+(c_\mathrm{e})) f_\mathrm{therm}(c_\mathrm{e}) \frac{\partial \log c_\mathrm{e}}{\partial s} \mathrm{d} s,\\
\Delta \phi_\mathrm{e}(x, t) &= \int_0^x\frac{i_\mathrm{e}(s, t)}{\kappa_\mathrm{e}(c_\mathrm{e}) \mathcal{B}} \mathrm{d} s.
\end{align}$$

Note that the electrolyte properties are evaluated at the local electrolyte concentration $c_\mathrm{e}(s, t)$, not at its average. This is the formulation of [Brosa Planella et al. (2021)](https://doi.org/10.1016/j.electacta.2021.138524) and [Brosa Planella & Widanage (2023)](https://doi.org/10.1016/j.apm.2022.12.009), which retains more of the nonlinearities than the original formulation in [Marquis et al. (2019)](https://doi.org/10.1149/2.0341915jes), and reduces to it when the electrolyte properties are constant and the electrolyte concentration is close to its average.

Denoting the average over each electrode by

$$\begin{equation}
\overline{f}_\mathrm{n} = \frac{1}{L_\mathrm{n}}\int_0^{L_\mathrm{n}} f \, \mathrm{d} x, \qquad \overline{f}_\mathrm{p} = \frac{1}{L_\mathrm{p}}\int_{L - L_\mathrm{p}}^L f \, \mathrm{d} x,
\end{equation}$$

the voltage can be computed as

$$\begin{align}
V(t) &= U_\mathrm{eq} + \eta_\mathrm{r} + \eta_\mathrm{c,av} + \Delta \phi_\mathrm{e,av} + \Delta \phi_\mathrm{s,av},
\end{align}$$

where each component is defined as

$$\begin{align}
U_\mathrm{eq} &= U_\mathrm{p}(c_\mathrm{p}(R_\mathrm{p}, t)) - U_\mathrm{n}(c_\mathrm{n}(R_\mathrm{n}, t)),\\
\eta_\mathrm{r} &= -\frac{2 R T}{F} \left( \overline{\mathrm{arcsinh} \left(\frac{i_\mathrm{app}(t)}{2 a_\mathrm{p} L_\mathrm{p} j_{0\mathrm{p}}} \right)}_\mathrm{p} + \overline{\mathrm{arcsinh} \left(\frac{i_\mathrm{app}(t)}{2 a_\mathrm{n} L_\mathrm{n} j_{0\mathrm{n}}} \right)}_\mathrm{n} \right),\\
\eta_\mathrm{c,av} &= \overline{\eta_\mathrm{c}}_\mathrm{p} - \overline{\eta_\mathrm{c}}_\mathrm{n},\\
\Delta \phi_\mathrm{e,av} &= - \left(\overline{\Delta \phi_\mathrm{e}}_\mathrm{p} - \overline{\Delta \phi_\mathrm{e}}_\mathrm{n} \right),\\
\Delta \phi_\mathrm{s,av} &= -\frac{i_\mathrm{app}(t)}{3} \left( \frac{L_\mathrm{p}}{\sigma_\mathrm{p}} + \frac{L_\mathrm{n}}{\sigma_\mathrm{n}} \right),
\end{align}$$

where now $j_{0k}(c_k, c_\mathrm{e})$ depends both on the particle surface concentration and the local electrolyte concentration. These components are available in the solution as `"X-averaged concentration overpotential [V]"`, `"X-averaged electrolyte ohmic losses [V]"` and `"X-averaged solid phase ohmic losses [V]"`.

### Doyle-Fuller-Newman model (DFN)
Finally, we present the DFN model, which is the most complex of the models considered here. The model still considers the multiscale domain of the particles $0 \leq r \leq R_k$ and the electrolyte $0 \leq x \leq L$, but now the model allows for a different particle at each point $x$ of the macroscale. Then, the model requires solving for the concentrations and potentials in both electrodes and the electrolyte: $c_k(r, x, t)$, $c_\mathrm{e}(x, t)$, $\phi_k(x, t)$, $\phi_\mathrm{e}(x, t)$.

The concentration in the particles is described at the microscale by

$$\begin{align}
\frac{\partial c_k}{\partial t} &= \frac{1}{r^2} \frac{\partial}{\partial r} \left (r^2 D_k (c_k) \frac{\partial c_k}{\partial r} \right), & \text{ in } \quad 0 < r < R_k,
\end{align}$$

with boundary and initial conditions

$$\begin{align}
\frac{\partial c_k}{\partial r} &= 0, & \text{ at } \quad r = 0,\\
-D_k (c_k) \frac{\partial c_k}{\partial r} &= \frac{J_k}{a_k F}, & \text{ at } \quad r = R_k,\\
c_k(r, x, 0) &= c_{k0}(r, x).
\end{align}$$

The concentration in the electrolyte is described by

$$\begin{equation}
\varepsilon\frac{\partial c_\mathrm{e}}{\partial t} = \frac{\partial}{\partial x} \left(D_\mathrm{e}(c_\mathrm{e}) \mathcal{B} \frac{\partial c_\mathrm{e}}{\partial x} - \frac{t^+(c_\mathrm{e})}{F} i_\mathrm{e}\right) + \frac{J}{F}, \quad \text{ in } \quad 0 < x < L,
\end{equation}$$

with boundary and initial conditions

$$\begin{align}
\frac{\partial c_\mathrm{e}}{\partial x} &= 0, & \text{ at } \quad x = 0 \quad \text{and} \quad x = L,\\
c_\mathrm{e}(x, 0) &= c_\mathrm{e0}.
\end{align}$$

The potential in the electrodes is described by

$$\begin{align}
\frac{\partial i_k}{\partial x} = -J_k,
\end{align}$$

with

$$\begin{align}
i_k = -\sigma_k \frac{\partial \phi_k}{\partial x},
\end{align}$$

which for $k = \mathrm{n}$ is defined in $x \in [0, L_\mathrm{n}]$, and for $k = \mathrm{p}$ is defined in $x \in [L - L_\mathrm{p}, L]$. The boundary conditions are

$$\begin{align}
\phi_\mathrm{n} &= 0, & \text{ at } \quad x = 0,\\
i_\mathrm{n} &= 0, & \text{ at } \quad x = L_\mathrm{n},\\
i_\mathrm{p} &= 0, & \text{ at } \quad x = L - L_\mathrm{p},\\
i_\mathrm{p} &= i_\mathrm{app}(t), & \text{ at } \quad x = L.
\end{align}$$

Finally, the potential in the electrolyte is described by

$$\begin{align}
\frac{\partial i_\mathrm{e}}{\partial x} = J, & \quad \text{ in } \quad 0 < x < L,
\end{align}$$

with

$$\begin{align}
i_\mathrm{e} = -\kappa_\mathrm{e}(c_\mathrm{e}) \mathcal{B} \left(\frac{\partial \phi_\mathrm{e}}{\partial x} - 2 (1 - t^+(c_\mathrm{e})) f_\mathrm{therm}(c_\mathrm{e}) \frac{R T}{F} \frac{\partial \log c_\mathrm{e}}{\partial x}\right),
\end{align}$$

and boundary conditions

$$\begin{align}
i_\mathrm{e} &= 0, & \text{ at } \quad x = 0 \quad \text{ and } \quad x = L.
\end{align}$$

The volumetric interfacial current density $J$ is defined as

$$\begin{align}
J = \begin{cases}
J_\mathrm{n}, & \text{ in } \quad 0 \leq x \leq L_\mathrm{n},\\
0, & \text{ in } \quad L_\mathrm{n} < x \leq L - L_\mathrm{p},\\
J_\mathrm{p}, & \text{ in } \quad L - L_\mathrm{p} < x \leq L,
\end{cases}
\end{align}$$

where $J_\mathrm{n}$ and $J_\mathrm{p}$ are the volumetric interfacial current densities in the negative and positive electrodes, respectively, defined as

$$\begin{align}
J_k = 2 a_k j_{0 k} \sinh \left( \frac{F}{2RT} \left(\phi_k - \phi_\mathrm{e} - U_k(c_k(R_k, x, t)) \right) \right).
\end{align}$$

The voltage is $V(t) = \phi_\mathrm{p}(L, t)$.

## Lead-acid battery models

[Isothermal porous-electrode model](https://doi.org/10.1149/2.0301910jes)

[Leading-Order Quasi-Static model](https://doi.org/10.1149/2.0441908jes)

## Further references

1. M. Doyle, T.F. Fuller, J. Newman, [Modeling of Galvanostatic Charge and Discharge of the Lithium/Polymer/Insertion Cell](https://doi.org/10.1149/1.2221597), Journal of The Electrochemical Society 140 (1993) 1526–1533.

2. T.F. Fuller, M. Doyle, J. Newman, [Simulation and Optimization of the Dual Lithium Ion Insertion Cell](https://doi.org/10.1149/1.2054684), Journal of The Electrochemical Society 141 (1994) 1–10.

3. S.G. Marquis, V. Sulzer, R. Timms, C.P. Please, S.J. Chapman, [An Asymptotic Derivation of a Single Particle Model with Electrolyte](https://doi.org/10.1149/2.0341915jes), Journal of The Electrochemical Society 166 (2019) A3693–A3706.

4. F. Brosa Planella, M. Sheikh, W.D. Widanage, [Systematic derivation and validation of a reduced thermal-electrochemical model for lithium-ion batteries using asymptotic methods](https://doi.org/10.1016/j.electacta.2021.138524), Electrochimica Acta 388 (2021) 138524.

5. F. Brosa Planella, W. Ai, A.M. Boyce, A. Ghosh, I. Korotkin, S. Sahu, V. Sulzer, R. Timms, T.G. Tranter, M. Zyskin, S.J. Cooper, J.S. Edge, J.M. Foster, M. Marinescu, B. Wu, G. Richardson, [A continuum of physics-based lithium-ion battery models reviewed](https://doi.org/10.1088/2516-1083/ac7d31), Progress in Energy 4 (2022) 042003.

6. F. Brosa Planella, W.D. Widanage, [A Single Particle model with electrolyte and side reactions for degradation of lithium-ion batteries](https://doi.org/10.1016/j.apm.2022.12.009), Applied Mathematical Modelling 121 (2023) 586–610.

7. A.A. Wang, S.E.J. O'Kane, F. Brosa Planella, J. Le Houx, K. O'Regan, M. Zyskin, J. Edge, C.W. Monroe, S.J. Cooper, D.A. Howey, E. Kendrick, J.M. Foster, [Review of parameterisation and a novel database (LiionDB) for continuum Li-ion battery models](https://doi.org/10.1088/2516-1083/ac692c), Progress in Energy 4 (2022) 032004.
