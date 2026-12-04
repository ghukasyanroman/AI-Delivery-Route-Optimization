# Delivery Route Optimization Lab

**Version 2.0 · American University of Armenia · CS246/346 Artificial Intelligence · Fall 2026**

Roman Ghukasyan, Elen Aydinyan, Levon Hakobyan, and Rafayel Torosyan

We built an interactive lab to compare four local search methods on the same delivery map and starting tour. The app lets you build a map, replay search decisions, compare the routes each method returns, and explore a benchmark of 1,200 recorded runs.

**Live application:** [Delivery Route Optimization Lab](https://ai-dro.streamlit.app/)

## Problem and search methods

We model one driver’s route as a symmetric Euclidean Travelling Salesperson Problem (TSP). A tour starts at the depot, visits every other location exactly once, and returns to the depot. Its length is the sum of the straight-line distances between consecutive locations, including the final leg back to the depot. The goal is to minimize this round-trip length. Distances are in abstract coordinate units. Reversing a tour gives the same length, and locations at the same coordinates can still have distinct identities.

| Method | How it searches |
| --- | --- |
| Steepest Hill Climbing | Scores the full neighborhood and takes the largest strict improvement. |
| First-choice Hill Climbing | Scans the neighborhood in a seeded random order without replacement and takes the first strict improvement. |
| Random-restart Hill Climbing | Begins from the shared starting tour and runs the selected hill climbing variant from additional seeded starts. The searches share one evaluation budget, and the shortest tour found is returned. |
| Simulated Annealing | Samples one neighbor at a time. It accepts shorter and equal-cost moves, and accepts a longer move with probability `exp(-Δ/T)`, where `Δ` is the increase in distance and `T` is the current temperature. Temperature decreases geometrically, and the method returns the best tour it found. |

**Swap** exchanges two stops. **2-opt** reconnects two edges by reversing the order of stops between them. Both keep the depot fixed. Candidate moves are scored from the edges they change, and accepted tours are then measured in full. **Random** initialization shuffles the stops using a seed. **Nearest Neighbor** repeatedly visits the closest unvisited stop, starting at the depot. All methods in an interactive comparison start from the same saved tour.

The **Held–Karp** dynamic programming solver finds and reconstructs an exact shortest round trip for maps of up to **12 total locations**, including the depot. It keeps the cheapest partial route for each visited subset and last stop, then adds the closing edge when it chooses the final stop. This reference is computed independently of the four search methods.

## Using the app

| Page | What you can do |
| --- | --- |
| Route Playground | Load a preset scenario, generate a seeded map, or edit locations and the depot. Import and export JSON or CSV maps, choose the search settings, and run one or more methods on 5–200 locations. |
| Algorithm Explorer | Play, pause, or step through saved frames at target speeds of 1, 2, or 4 frames per second. Use **Previous key event** and **Next key event** to jump between recorded decisions and search boundaries. See the current, best-so-far, initial, or returned route and show proposed moves on the current route. |
| Compare Algorithms | View the shared initial tour, each method’s returned tour and metrics, and the Held–Karp optimum when available. |
| Experiments and Insights | Filter and chart the saved benchmark, compare paired differences, run small experiments, and download CSVs or a standalone interactive HTML chart report. |
| Learn and About | Read the problem formulation, pseudocode, and explanations of moves, search decisions, and metrics. |

Map labels distinguish stop identity from visit order. **A (1)** means stop A is first on the displayed tour. Letters follow map order with the depot skipped. You can also see the stop identity, coordinates, and visit position on hover.

Both **Detailed** and **Sampled** trace modes can show a complete trace when it fits their limits. For longer searches, adaptive sampling saves regular snapshots, representative decisions within evaluation windows, and search boundaries. The Explorer reports the effective coverage, frame count, and, for sampled runs, the snapshot interval and decision-window size. Key-event navigation jumps between retained frames. Manual stepping visits every saved frame.

## Metrics and benchmark

- **Route quality.** Starting and returned distances include the depot return leg. Improvement is the percentage decrease from the starting distance. A zero starting distance yields 0% improvement.
- **Search effort.** Each scored candidate counts as one evaluation, including rejected proposals and incomplete neighborhood scans. The lab reports accepted moves and, for annealing, accepted longer moves and rejections. Restart events are recorded separately.
- **Runtime.** Search time is measured in milliseconds with Python’s `time.perf_counter()` on a trace-free pass. The measurement includes proposal scoring and accepted-move updates. Distance-matrix construction, starting-tour generation, exact solving, trace recording, and rendering are outside that interval.
- **Exact reference.** The gap is 100 × (returned length − optimum) / optimum when the optimum is positive. When both lengths are zero, the gap is 0%. Hit rate is calculated over runs with an exact reference using relative tolerance `1e-9` or absolute tolerance `1e-8`. Within this benchmark only the 10-location maps have exact fields.

The full benchmark uses six seeded maps at each of five sizes (10, 25, 50, 100, and 200 total locations) and ten paired trials per map. The map master seed is `246346`, and the trial master seed is `246347`. Locations come from a uniform square, with coordinates rounded to two decimals and the first location used as the depot. Within a trial, all four methods share the same map, random starting tour, and search seed. The runner rotates method order across trials, warms up each method once per map, and uses separate trace-free passes for route quality and timing.

Every method uses 2-opt with a ceiling of 80,000 neighbor evaluations. Random restart uses steepest hill climbing and three additional starts. Annealing starts at `T₀ = 28`, multiplies the temperature by `0.9998` after each attempt, and stops at the minimum temperature `0.02` or the evaluation limit. Actual evaluation counts vary with stopping conditions. The summaries report counts, means, sample standard deviations, minima, and maxima where available. The paired report subtracts the steepest result from the other method’s result on the same map and trial.

On the 10-location maps, the methods reached the exact optimum in 37/60 trials for steepest, 32/60 for first-choice, 59/60 for random restart, and 60/60 for annealing. At 200 locations, first-choice had the shortest mean returned distance (1,108.63 units), followed by annealing (1,281.26 units). A full 2-opt scan on a 200-location tour costs 19,700 evaluations. This left steepest enough budget for four full scans and random restart enough for one full scan at each start under the recorded settings. These are outcomes for this benchmark and its evaluation ceiling.

| Archived file | Contents |
| --- | --- |
| `data/benchmark.csv` | 1,200 runs with map and trial identifiers, seeds, starting and returned tours, settings, metrics, and stopping reasons. |
| `data/summary.csv` | Descriptive statistics by map size and method. |
| `data/paired_vs_steepest.csv` | Within-trial distance differences summarized against steepest hill climbing. |
| `data/methodology.json` | Master seeds, benchmark settings, and the environment that generated the saved results. |

## Install and run locally

Use Python 3.12 and run the commands from the repository root. For Windows, use PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On macOS or Linux, use a shell that supports `source`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell restricts activation, replace `python` in the last two Windows commands with `.\.venv\Scripts\python.exe`. Open the local address Streamlit prints, usually `http://localhost:8501`. After installation the lab runs locally without network access, credentials, paid services, or map tiles.

## Run the tests

Use the same environment from the repository root.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The suite covers route and move correctness, search decisions, exact solving, map exchange, trace playback, Streamlit workflows, and independent checks of the archived benchmark.

## Reproduce the experiments

Use a separate output directory for new runs so the archived results stay intact. The full command uses the settings described above and reconstructs the maps and starting routes from the recorded seeds. The quick command runs one map per size, two trials per map, and at most 2,000 evaluations per method. `--plots` adds a self-contained interactive HTML report. Runtime and environment fields naturally vary across runs.

```bash
python -m experiments.run --output reproduced/full --plots
python -m experiments.run --quick --output reproduced/quick --plots
```

## Repository structure

```text
.streamlit/config.toml  Streamlit theme and server settings
data/                  Archived benchmark results and methodology
experiments/           Command-line experiment runner
src/                   Search methods, maps, metrics, visualization, and UI
tests/                 Automated tests and benchmark checks
.gitignore             Local files and generated outputs excluded from Git
app.py                 Streamlit entry point
README.md              Project documentation
requirements.txt       Runtime dependencies
requirements-dev.txt   Test dependencies
```

## Deployment

The application is deployed using Streamlit Community Cloud. To deploy another instance, connect the repository to Streamlit Community Cloud, select `app.py` as the entry point, and use Python 3.12. No API keys or additional secrets are required.

[Streamlit Community Cloud](https://share.streamlit.io/)

## Limitations

- The model assumes one driver and straight-line distances. It omits roads, traffic, vehicle capacity, and delivery time windows.
- The four search methods are heuristics. A run that reaches its evaluation limit may stop before establishing a local minimum. The exact solver is capped at 12 total locations because its state space grows exponentially.
- Sampled traces can omit individual proposals and decisions. Playback speeds are targets and depend on browser and server load.
- The benchmark uses one synthetic map distribution and one set of search parameters, with six independently generated maps per size. The ten trials per map show variation across starts on those maps. Recorded runtimes depend on the machine and workload.

## References

- S. Russell and P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th global edition. Pearson, 2022, §4.1. [Book website](https://aima.cs.berkeley.edu/~russell/aima/global-index.html)
- M. Stepanyan. *Local Search*. CS 246 Artificial Intelligence lecture slides, American University of Armenia, Fall 2026.
- D. S. Johnson and L. A. McGeoch. “The Traveling Salesman Problem: A Case Study in Local Optimization.” In *Local Search in Combinatorial Optimization*, Wiley, 1997, pp. 215–310. [Chapter](https://www.cs.ubc.ca/~hutter/previous-earg/EmpAlgReadingGroup/TSP-JohMcg97.pdf)
- S. Kirkpatrick, C. D. Gelatt Jr., and M. P. Vecchi. “Optimization by Simulated Annealing.” *Science*, 220(4598), 671–680, 1983. [DOI](https://doi.org/10.1126/science.220.4598.671)
- M. Held and R. M. Karp. “A Dynamic Programming Approach to Sequencing Problems.” *Journal of the Society for Industrial and Applied Mathematics*, 10(1), 196–210, 1962. [DOI](https://doi.org/10.1137/0110015)
- S.-H. Zhan, J. Lin, Z.-J. Zhang, and Y.-W. Zhong. “List-Based Simulated Annealing Algorithm for Traveling Salesman Problem.” *Computational Intelligence and Neuroscience*, 2016, article 1712630. [DOI](https://doi.org/10.1155/2016/1712630)
- P. Saraiya, C. A. Shaffer, D. S. McCrickard, and C. North. “Effective Features of Algorithm Visualizations.” *Proceedings of the 35th SIGCSE Technical Symposium on Computer Science Education*, 2004, pp. 382–386. [DOI](https://doi.org/10.1145/971300.971432)

## AI-use acknowledgment

We used OpenAI’s AI coding assistant to support implementation, debugging, testing, and documentation. We reviewed and manually tested the application and take responsibility for the submitted code, the experimental methodology, and our interpretation of the results.
