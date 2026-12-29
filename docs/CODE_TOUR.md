# Code tour

A reading order for understanding the project well enough to explain it, change it and defend its choices. Allow two or three evenings.

## Follow one Titanic run through the code

1. **`data.py`, `read_table()`**. The file is read in chunks, and each row gets a random key. Keeping the smallest keys gives a uniform sample in one pass.
   *Be ready to explain: why is this better than reading the first 200,000 rows?*
2. **`profile.py`, `role_of()`**. Decides whether a column is a number, a category, a date, an id and so on. `quality()` turns problems into a score.
3. **`planner.py`, `prepare_target()`**. Finds the task and removes duplicates *before* the split.
   *Why before? A copy in both parts would let the model cheat.*
4. **`session.py`, `_split()`**. Seals the test rows. From here on, only training rows are used.
5. **`planner.py`, `build_plan()`**. One treatment per column, each with a `Decision`. `single_score()` is the leak detector.
   *Try it: add a noisy copy of the target to a CSV. How noisy must it be to get past the detector?*
6. **`codegen.py`**. The recipe becomes source, and the source is executed. Read the result in the Export tab next to `prepare_source()`.
7. **`search.py`**. `Evaluator` holds the folds, `race()` drops weak families, `tune()` calls Optuna, `blend()` averages.
   *Why is the blend judged with a margin? Its weights were chosen on the same folds that score it.*
8. **`evaluate.py`**. `bootstrap()` gives the interval, `verdict()` puts it into words.
9. **`explain.py`, `shapley()`**. About 30 lines. Work through it on paper with two columns.
10. **`trust.py`**. Conformal prediction is `conformal_fit()`, only a few lines.
11. **`agent.py`**. `@tool` registers a function. `plan_question()` maps a sentence to a tool. `llm.py` lets a language model choose from the same tools.

Then `server/automl_server` in this order: `main.py`, `tasks.py`, `queue.py`, `db.py`, `storage.py`. For the site: `web/src/worker.ts`, `engine.ts`, `Lab.tsx`.

## Questions a professor may ask

- *How do you know there is no leakage?* Tests: `test_test_rows_never_reach_the_plan` and `test_cached_folds_match_plain_cross_validation`.
- *Is it better than FLAML?* On these nine small tables it is level. Say so. Then show what FLAML does not give you.
- *What is new here?* The parts are known methods. The combination is the contribution: generated code that is the pipeline itself, verdicts that can be negative, and the full engine in a browser tab.
- *Where does it fail?* On restaurant tips it loses to a plain random forest. Subtle leaks can pass. The built-in planner is rule-based.

## Good next projects

Each one could become a small study of its own.

1. **Measure the leak detector.** Inject leaks of varying strength into public tables, then plot detection against false alarms.
2. **Do intervals and verdicts help people?** A small user study comparing this report with a bare score.
3. **Rule-based planner against a language model.** Write 200 questions and compare accuracy, cost and failures.
4. **More tables.** Run `benchmarks/run.py` on the OpenML-CC18 suite with significance tests.
