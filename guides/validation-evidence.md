# How BuildML is tested

BuildML tests the core library and several optional backends in separate
environments. If you depend on a particular backend, check the profile
that uses it and run an example close to your workload.

## Tested environments

| Workflow | What the checks cover |
| --- | --- |
| Installing a release | Install the built wheel outside the checkout and run a Session example on Linux, macOS, and Windows with Python 3.10 through 3.13. |
| Core workflows | Run the test suite on Linux across the supported Python versions. |
| Optional backends | Run a broader suite on Linux with CPU Torch. Dedicated jobs exercise AutoGluon, imitation learning, and causal and topology backends with compatible dependencies. |
| Local serving | Exercise prediction, concurrent requests, and process restart in bounded Windows and Linux tests. See the [backend evidence run](https://github.com/TechLeo-Libraries/BuildML/actions/runs/42520730587). |

See the [test workflow](https://github.com/TechLeo-Libraries/BuildML/actions/runs/42520730552)
for the Python versions, job results, and skips. The
[release acceptance workflow](https://github.com/TechLeo-Libraries/BuildML/actions/runs/42520730612)
records the installed-wheel checks.

## Check your environment

For optional native packages, follow the
[safe installation guide](https://github.com/TechLeo-Libraries/BuildML/blob/main/guides/safe-install-and-runtime.md).
From a source checkout, run the workflow probe after installing the extra
you need.

```bash
python scripts/verify_runtime_stability.py --artifact runtime-stability.json
```

Read the result for the operation you plan to use. A skipped test leaves
that operation unverified in the selected environment. For serving,
distributed training, or CUDA, run a representative workload with your
own dependencies and hardware.

## Reproduce a benchmark

The forecasting and retrieval benchmarks use public datasets. The M4
command evaluates a subset of hourly series. The SciFact command uses
the official relevance judgments and evaluates up to 300 queries.

```bash
python -m benchmarks.timeseries.m4_real --download --series 24
python -m benchmarks.rag.beir_scifact --download --queries 300
```

Compare scores using the same dataset, split, and metric. For a shorter
example you can run without the benchmark downloads, see the
[example scripts](https://github.com/TechLeo-Libraries/BuildML/tree/main/examples).
