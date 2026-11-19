"""
Viability via entropic risk and its softmin relaxation (viability_softmin.pdf).

Subpackages
    core         finite MDPs, action sets, fixed-point loop, risk measures, schedules f
    part1        Section 1: entropic risk of the discounted return, non-viability detection
    part2        Sections 2-8: softmin value V(beta), its Bellman operators and iteration
    examples     car wall, inverted pendulum, slippery gridworld, random MDPs, analytic toys
    experiments  one experiment per claim, figures and a report

Run all experiments:  uv run python -m viability.experiments
"""
