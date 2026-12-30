# Bounded-influence tie-breaking by a language model in capacitated group-to-supervisor assignment

Data and code for the paper by Guy Wachtel, Ariel University.
Ethics approval: AU-ENG-GW-20261209. Preregistration of the rating study: AsPredicted #328953.

## Contents

| Folder | Content |
|---|---|
| `data_anon/` | topic marks of the groups and supervisors and supervisor capacities, three years |
| `results/` | results reported in the paper |
| `ratings/` | human ratings and the wording of the rating task |
| `notebook/` | the data, descriptive statistics and all analyses of the paper in one Jupyter notebook |
| `code/` | model, algorithms, verification and analysis scripts |

The years 5785, 5786 and 5787 are years 1, 2 and 3 of the paper.

`data_anon/<year>_groups.csv`: `group_id`, `n_topics`, and `t_i` = 1 if the group marked topic `i` of `<year>_topics.json`.

`data_anon/<year>_supervisors.csv`: `supervisor_code`, `capacity`, `is_external` (one per year, unbounded capacity, no topics), `no_topics_marked` (1 if the supervisor marked nothing and is treated as covering all topics), `n_topics`, `t_i`.

## Anonymisation

Group and supervisor codes are random, were drawn separately for every year, and follow no order in the source files. Only groups with marks and supervisors with positive capacity are included. People who know the department may still be able to recognise a supervisor from a combination of topics and capacity. Please do not attempt to identify anyone.

## Not distributed

- project descriptions, their rewritten versions and the supervisors' research profiles;
- the assignments used in practice (their aggregate counts are in `results/used_assignment_check.json`);
- the supervisors and projects shown in the rating items (the result that uses them is in `results/rating/robustness.csv`);
- the model's rankings for single groups (aggregate results are in `results/llm_final/`);
- the age, education and country of residence of single participants (aggregate results are in `results/rating/`);
- the code of the rating website, the script that anonymised the source files, and the script that built the rating items.

## The notebook

`notebook/paper07_analysis.ipynb` can be read as it is, with its output. To rerun it, install the requirements and open it in Jupyter; it takes one to two minutes. The primary analysis of the ratings uses R with the package `lme4`. If `Rscript` is not on the path, set the environment variable `RSCRIPT` to its location. Without R the notebook reads the saved output and recomputes the estimate in Python.

Two parts cannot be recomputed from the published files: the measures that need the model's ranking of single groups, and the results by age, education, residence and position in the task. For these the notebook shows the saved aggregate results. The notebook draws the data figures of the paper and ends with a table that compares every number it computes with the number in the paper.

## Running the scripts

```
pip install -r requirements.txt
python run_all.py --quick
```

The quick run took about 35 minutes on a laptop. Everything that depends only on the distributed data is recomputed: the numerical checks of the statements, the optimal values and tie sets under both objectives, their independent verification, and the value t* of the max-min lottery. The optimal lottery is not unique. The one used in the paper is `results/llm_final/fixed_lottery.json`, and a rerun is written to `results/rerun/`. The reruns of `greenlight_real_data.py` and `verify_data_pipeline.py` write over the files of the same name in `results/`.

`llm_experiment.py`, `final_runs.py`, `final_metrics.py`, `order_sensitivity.py`, `llm_api_run.py`, `used_assignment_check.py` and `rating_robustness.R` need inputs that are not distributed. They document how the results were computed. The numbers of Section 6 of the paper are produced from `results/` by `make_paper_numbers.py`, which writes to `paper/`.

The reviewer-assignment computation mentioned in the discussion uses PrefLib dataset 00037. Run `code/fetch_preflib_00037.py` and then `code/second_domain_aamas.py`.

## Licence

The code (`code/`, `notebook/`, `run_all.py`) is available under the MIT licence (`LICENSE`). The data and results (`data_anon/`, `ratings/`, `results/`) are available under the Creative Commons Attribution 4.0 International licence (`LICENSE-DATA`). Please cite the paper when you use them.
