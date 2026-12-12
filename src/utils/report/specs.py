"""Static problem / experiment specs for LaTeX reports."""

from __future__ import annotations

from typing import Any

import pandas as pd

# Mirrors scripts/generate_configs.py main (non-smoke) settings.
MAIN_PROBLEM_SPECS: dict[str, dict[str, Any]] = {
    "burgers1d": {
        "display": "Burgers 1D",
        "pde": (
            r"$u_t + u\,u_x - \nu\,u_{xx} = 0$ on $t \in [0,1]$, $x \in [-1,1]$"
        ),
        "coeff": r"$\nu = 0.003183\ldots$ (viscosity)",
        "ic": r"$u(x,0) = -\sin(\pi x)$",
        "bc": r"Dirichlet $u(t,-1)=u(t,1)=0$",
        "reference": r"Closed-form decaying sine (used for Rel.\ $L_2$)",
        "width": 20,
        "depth": 3,
        "n_domain": 256,
        "n_boundary": 128,
        "n_initial": 128,
        "tmax": 1.0,
    },
    "allen_cahn1d": {
        "display": "Allen--Cahn 1D",
        "pde": (
            r"$u_t - \varepsilon^2 u_{xx} + 5u^3 - 5u = 0$ on $t \in [0,1]$, $x \in [-1,1]$"
        ),
        "coeff": r"$\varepsilon = 0.01$",
        "ic": r"$u(x,0) = x^2 \cos(\pi x)$",
        "bc": r"Dirichlet $u(t,-1)=u(t,1)=-1$",
        "reference": r"None (Rel.\ $L_2$ not reported)",
        "width": 20,
        "depth": 3,
        "n_domain": 256,
        "n_boundary": 128,
        "n_initial": 128,
        "tmax": 1.0,
    },
}

EXPERIMENT_BUDGET = {
    "max_evals": 64_000,
    "max_steps": 1_000,
    "population_size": 64,
    "soo_bp_steps": 64_000,
}

# LaTeX symbols for PINN losses (Rel.\ L_2 error metric keeps plain L_2).
L_PDE = r"\mathcal{L}_{\mathrm{pde}}"
L_IC = r"\mathcal{L}_{\mathrm{ic}}"
L_BC = r"\mathcal{L}_{\mathrm{bc}}"
L_TOTAL = r"\mathcal{L}_{\mathrm{total}}"
L_SUM = rf"{L_PDE} + {L_IC} + {L_BC}"
L_VECTOR = rf"({L_PDE}, {L_IC}, {L_BC})"


def mlp_param_count(width: int, depth: int, in_size: int = 2, out_size: int = 1) -> int:
    """Trainable weights in the default tanh MLP (Equinox Linear stack)."""
    sizes = [in_size] + [width] * depth + [out_size]
    total = 0
    for i in range(len(sizes) - 1):
        total += sizes[i] * sizes[i + 1] + sizes[i + 1]
    return total


def problem_setup_section(df: pd.DataFrame) -> list[str]:
    """LaTeX section: PINN task, architecture, PDEs, collocation, search space."""
    lines: list[str] = []
    problems = sorted(df["problem"].dropna().unique()) if not df.empty and "problem" in df.columns else []
    if not problems:
        problems = list(MAIN_PROBLEM_SPECS.keys())

    lines.append(r"\section{Problem setup and PINN task}\label{sec:problem-setup}")
    lines.append(
        r"\textbf{Task.} For each spatio-temporal PDE below, approximate the solution "
        r"$u(x,t)$ with a neural network $\hat{u}_\theta(x,t)$. Training minimizes "
        r"physics-informed losses on collocation samples (\S\ref{sec:training-losses}). "
        r"Optimizers either minimize a scalar sum (SOO) or a three-objective vector "
        r"(MOO) over network weights~$\theta$."
    )
    lines.append(r"\subsection{Network architecture}")
    lines.append(
        r"The surrogate is a fully connected \textbf{MLP}: input $(t,x)\in\mathbb{R}^2$, "
        r"hidden width $w$, depth $L$ hidden layers, $\tanh$ activations, linear output "
        r"$u\in\mathbb{R}$. Main experiments use $w=20$, $L=3$ "
        r"(layer sizes $2 \to 20 \to 20 \to 20 \to 1$)."
    )
    w, L = MAIN_PROBLEM_SPECS["burgers1d"]["width"], MAIN_PROBLEM_SPECS["burgers1d"]["depth"]
    d = mlp_param_count(w, L)
    n_params_note = ""
    if not df.empty and "n_params" in df.columns:
        observed = df["n_params"].dropna().unique()
        if len(observed) == 1:
            n_params_note = f" (observed $d={int(observed[0])}$ in metrics)"
    lines.append(
        rf"This yields \textbf{{{d} trainable parameters}}{n_params_note}. "
        r"Backprop-free (BP-free) methods optimize the flattened weight vector "
        r"$\theta \in \mathbb{R}^d$ from loss values only; backprop-based (BP) "
        r"methods update $\theta$ with gradients obtained by backpropagation."
    )

    lines.append(r"\subsection{Collocation and data}")
    spec0 = MAIN_PROBLEM_SPECS["burgers1d"]
    lines.append(
        rf"Collocation draws uniform samples on $[0,{spec0['tmax']}] \times [-1,1]$: "
        rf"{spec0['n_domain']} domain, {spec0['n_boundary']} boundary, and "
        rf"{spec0['n_initial']} initial points per batch. "
        r"Loss weights on PDE, IC, and BC terms are all~$1$."
    )

    lines.append(r"\subsection{PDE problems}")
    for pname in problems:
        spec = MAIN_PROBLEM_SPECS.get(str(pname))
        if spec is None:
            continue
        lines.append(rf"\subsubsection{{{spec['display']}}}")
        lines.append(r"\begin{itemize}")
        lines.append(rf"\item \textbf{{PDE:}} {spec['pde']}.")
        lines.append(rf"\item \textbf{{Parameter:}} {spec['coeff']}.")
        lines.append(rf"\item \textbf{{IC:}} {spec['ic']}.")
        lines.append(rf"\item \textbf{{BC:}} {spec['bc']}.")
        lines.append(rf"\item \textbf{{Reference:}} {spec['reference']}.")
        lines.append(r"\end{itemize}")

    b = EXPERIMENT_BUDGET
    lines.append(r"\subsection{Optimization budget and methods}")
    lines.append(
        rf"Fair comparison uses up to \textbf{{{b['max_evals']}}} function evaluations. "
        rf"SOO/BP trains one network for \textbf{{{b['soo_bp_steps']}}} steps. "
        rf"Population methods (SOO/BP-free, MOO/BP, MOO/BP-free) run "
        rf"\textbf{{{b['max_steps']}}} steps with population "
        rf"\textbf{{{b['population_size']}}}. Methods compared: SOO/BP (Adam, SGD, "
        r"SGD+Nesterov, L-BFGS; NGD and ssBFGS as SOO-only baselines), SOO/BP-free "
        r"(CMA-ES, Open-ES, DE, GA, PSO), MOO/BP (the same Adam, SGD, SGD+Nesterov and "
        r"L-BFGS on sampled loss weightings), MOO/BP-free (NSGA-II, NSGA-III). "
        r"Each setting is run with seeds $0,1,2$."
    )
    lines.append(
        r"MOO/BP-free runs use decision bounds $[-2,2]^d$; SOO/BP-free uses the "
        r"same search box where applicable."
    )
    return lines


def training_objectives_section() -> list[str]:
    """LaTeX section: loss terms, training objectives, and reported metrics."""
    lines: list[str] = []
    lines.append(r"\section{Training losses and objectives}\label{sec:training-losses}")
    lines.append(
        r"Every run uses the same three physics-informed loss terms on a collocation "
        r"batch. Table~\ref{tab:loss-terms} defines the symbols used in later tables."
    )
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{PINN loss terms (unit weights in all configs).}")
    lines.append(r"\label{tab:loss-terms}")
    lines.append(r"\begin{tabular}{ll}")
    lines.append(r"\toprule Symbol & Definition \\")
    lines.append(r"\midrule")
    lines.append(
        rf"${L_PDE}$ & Mean-squared PDE residual on interior $(x,t)$ samples \\"
    )
    lines.append(
        rf"${L_IC}$ & Mean-squared initial-condition error on $t=0$ \\"
    )
    lines.append(
        rf"${L_BC}$ & Mean-squared Dirichlet boundary error \\"
    )
    lines.append(
        rf"${L_TOTAL}$ & ${L_SUM}$ (weighted sum with unit weights) \\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    lines.append(r"\subsection{What optimizers minimize during training}")
    lines.append(
        rf"\textbf{{SOO}} methods minimize one scalar over $\theta$: "
        rf"${L_TOTAL} = {L_SUM}$ on a fixed batch. SOO/BP methods use backpropagated "
        rf"gradients; SOO/BP-free methods (CMA-ES, Open-ES, DE, GA, PSO) use loss "
        rf"values only."
    )
    lines.append("")
    lines.append(
        rf"\textbf{{MOO}} methods treat $\mathbf{{f}}(\theta) = {L_VECTOR}$ as three "
        r"competing objectives and return a Pareto set. MOO/BP-free methods (NSGA-II, "
        r"NSGA-III) search without scalarization; MOO/BP trains a population of "
        r"networks, each on its own weighting of the three terms."
    )

    lines.append(r"\subsection{What the comparison tables report}")
    lines.append(
        rf"Columns ${L_PDE}$, ${L_IC}$, ${L_BC}$, and ${L_TOTAL}$ in "
        r"\S\ref{sec:single-solution} are \emph{post-training} "
        r"diagnostics on a fresh evaluation batch (not necessarily the training batch). "
        r"Lower is better. For MOO runs, the single-solution row uses the Pareto member "
        rf"with minimum ${L_TOTAL}$; \S\ref{{sec:multi-solution}} scores full-front "
        r"quality."
    )
    lines.append("")
    lines.append(
        r"\textbf{NHV} (nadir-normalized hypervolume, \S\ref{sec:multi-solution}) "
        r"reports $\mathrm{HV}(F/\mathrm{nadir}_{\mathrm{init}},\,\mathbf{r}=(1,1,1))$ "
        r"where $\mathrm{nadir}_{\mathrm{init}}$ is the per-objective maximum over "
        r"16 freshly initialized PINN weight vectors (jinns default init)."
    )
    lines.append("")
    lines.append(
        r"\textbf{Rel.\ $L_2$} is \emph{not} a training loss: when a reference "
        r"$u_{\mathrm{ref}}$ exists (Burgers only), it reports "
        r"$\|\hat{u}-u_{\mathrm{ref}}\|_2 / \|u_{\mathrm{ref}}\|_2$ on a fixed "
        r"$(t,x)$ grid. Allen--Cahn has no reference ($\text{---}$)."
    )
    return lines
