"""Short explanations for classroom discussion."""

import streamlit as st


def learn() -> None:
    st.subheader("The problem")
    st.markdown(
        "The Travelling Salesperson Problem (TSP) asks for the shortest round trip through a set of locations. "
        "Here, one driver leaves the depot, visits each delivery stop exactly once, and returns to the depot. "
        "The map uses straight-line Euclidean distances in abstract coordinate units. A tour is stored as an ordered list "
        "of stops, with the depot added to both ends when measuring or drawing it. On a route map, **B (3)** means "
        "stop B is the third delivery after leaving the depot."
    )
    st.markdown(
        "With *m* delivery stops, there are *m!* visit orders. A route and its reverse have the same length. "
        "Local search starts with a complete tour and tries small changes. A **local minimum** has no strictly shorter "
        "neighbor under the selected operator. A **global optimum** is a shortest tour across all valid orders."
    )

    st.subheader("Four ways to search")
    methods = (
        ("Steepest Hill Climbing", "Checks the full neighborhood and accepts its largest strict improvement. "
         "It can spend many evaluations per move and stops at a verified local minimum or its budget."),
        ("First-choice Hill Climbing", "Checks neighbors in random order and accepts the first strictly shorter route. "
         "It often moves after fewer evaluations and may follow a different path."),
        ("Random-restart Hill Climbing", "Starts from the shared tour and makes additional seeded starts. "
         "Every search draws from a shared evaluation budget. The returned tour is the shortest found across the searches."),
        ("Simulated Annealing", "Proposes one random neighbor per evaluation. Shorter and equal-cost moves are accepted. "
         "A longer move of cost Δ is accepted with probability exp(−Δ/T). As temperature T cools geometrically, "
         "longer moves become less likely. The algorithm remembers its best tour throughout."),
    )
    for row in range(0, len(methods), 2):
        for column, (heading, body) in zip(st.columns(2), methods[row:row + 2]):
            with column.container(border=True):
                st.markdown(f"**{heading}**")
                st.write(body)
    with st.expander("Algorithm pseudocode"):
        st.code(
            "Hill climbing\n"
            "  repeat while evaluations remain\n"
            "    inspect neighbors in fixed order (steepest) or random order (first-choice)\n"
            "    steepest: after a full scan, take the largest strict improvement\n"
            "    first-choice: take the first strict improvement immediately\n"
            "    stop if a full scan found no strict improvement\n\n"
            "Annealing\n"
            "  while T > Tmin and evaluations remain\n"
            "    propose a random neighbor and calculate delta = candidate − current\n"
            "    accept if delta <= 0 or a uniform draw is below exp(−delta / T)\n"
            "    retain the best tour encountered and set T = alpha × T\n"
            "  return the best tour",
            language="text",
        )

    st.subheader("Moves and starting tours")
    st.markdown(
        "**Swap** exchanges two stops. **2-opt** removes two edges and reverses the section between them. "
        "For example, reversing B–C–D in Depot → A → B → C → D → E → Depot reconnects A to D and B to E. "
        "The route still contains every delivery stop and the return edge.\n\n"
        "A **random start** shuffles the delivery stops. **Nearest Neighbor** starts at the depot and visits "
        "the closest unvisited stop until all are visited, then closes the loop. A shorter starting route can "
        "give an algorithm fewer immediate gains. Use the same start to compare search behavior."
    )

    st.subheader("Interpreting the measurements")
    st.markdown(
        "- **Distances and improvement.** Initial and final distances include the depot return edge. "
        "Improvement is 100 × (start − final) / start, with 0% for a zero-distance instance.\n"
        "- **Effort and time.** Each scored neighbor counts as one evaluation, including rejected proposals "
        "and all restarts. The evaluation budget is a shared ceiling per method. Runtime uses a Python "
        "performance counter on a trace-free run. Use both time and search effort when comparing outcomes.\n"
        "- **Moves.** Every accepted transition counts, including longer or equal-cost annealing moves. "
        "A restart changes the starting tour and is recorded separately.\n"
        "- **Exact gap.** 100 × (final − optimum) / optimum. A matching zero optimum yields a 0% gap.\n"
        "- **Optimal-hit rate.** The percentage of runs within abs_tol=10⁻⁸ or rel_tol=10⁻⁹ of the exact optimum. "
        "Gap and hit rate require a known optimum."
    )
    with st.expander("How Held–Karp establishes a reference"):
        st.markdown(
            "Held–Karp remembers the shortest partial route for every visited subset and final stop. "
            "It adds the return edge after every stop has been visited, then reconstructs the best tour. "
            "The number of subsets grows exponentially. The lab computes exact references for maps up to "
            "12 locations including the depot, and the benchmark uses it for the 10-location maps."
        )
    st.divider()
    st.markdown(
        "**CS246/346 Artificial Intelligence · American University of Armenia · Fall 2026**\n\n"
        "Roman Ghukasyan · Elen Aydinyan · Levon Hakobyan · Rafayel Torosyan  \n"
        "Presentation · Saturday, December 5, 2026"
    )
    with st.expander("Course references"):
        st.markdown(
            "- Russell and Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., §4.1.\n"
            "- Monika Stepanyan, *Local Search*, CS 246 lecture slides, Fall 2026.\n"
            "- Johnson and McGeoch, *The Traveling Salesman Problem: A Case Study in Local Optimization*, 1997.\n"
            "- Kirkpatrick, Gelatt and Vecchi, *Optimization by Simulated Annealing*, 1983.\n"
            "- Held and Karp, *A Dynamic Programming Approach to Sequencing Problems*, 1962."
        )
