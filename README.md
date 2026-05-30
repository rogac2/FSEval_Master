**Master's Thesis:**
**Applicability of Dimensionality Reduction Quality Measures on Feature Attribution**

This repository supports the Master's Thesis research on the evaluation metrics for Unsupervised Feature Selection (UFS) algorithms.

**Interactive Dashboard**

Additionally, this repository features a Streamlit-based interactive dashboard. It is designed to allow users to visually explore the performance benchmarks and evaluation metrics across the tested datasets without needing to rerun the heavy algorithmic computations.

**Reproducibility**

To replicate the results, please follow the documentation on the FSEVAL (https://github.com/mrajabinasab/FSEVAL/tree/main) repository regarding how to use the orchestrated code framework.

The datasets utilised for this research were sourced from the official FSEVAL downloads page (https://fseval.imada.sdu.dk/downloads.html).

Repository Structure
* dim_eval.py - Implementation of distance and topology-based metrics used to evaluate the performance of the UFS algorithms.

* fs_func.py - The UFS algorithms, following the implementation standards on fseval.imada.sdu.dk.

* main.py - The primary execution file, designed to interface with the FSEVAL library.

* requirements.txt - Contains the required Python libraries and dependencies to run the project.

* dashboard/ - Directory containing the Streamlit interactive dashboard (app.py) and dashboard/benchmark_results, the CSV data required to run it.
