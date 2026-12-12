# Accounting CS support classification

Independent prototype with synthetic cases and an unofficial taxonomy. No customer records are included.

## Local CPU inference for an 8 GB machine

Run the following in PowerShell from the project folder with 64-bit Python 3.10. The first two commands need internet for the runtime and roughly 1 GB of [Qwen2.5 1.5B Instruct Q4_K_M weights](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). Subsequent classification stays local. No endpoint or API key is needed.

```powershell
python -m pip install --target .local_runtime --only-binary=:all: llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
curl.exe -fL -O https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
python local.py --limit 3 --output pilot_predictions.csv
python classify.py --score --output pilot_predictions.csv
python local.py
python classify.py --score --output local_predictions.csv
```

The local runner constrains output to one L2 and derives L1 and the review flag. It skips free-text explanations. The adapter has been tested with simulated labels only. Check actual accuracy before relying on results.

## Offline checks and optional OpenAI mode

Run in this directory using Python 3.10+ with no extra packages.

1. Run `python -B check.py` offline. This uses simulated responses and deliberately changes one prediction to test scoring.
2. Set OPENAI_API_KEY in your local environment. Keep it outside the project. Live calls send subject, description and taxonomy to OpenAI and incur API charges. Use only synthetic data here.
3. Try `python classify.py --limit 3 --output pilot.csv` then `python classify.py --score --output pilot.csv`.
4. Run `python classify.py` for the full set and `python classify.py --score` for accuracy at each level. Override the model with --model if needed. Outputs must be new files. On failure previous rows remain saved. Scoring covers only rows in the specified output.

Each sequential request includes the complete taxonomy and one case. The model selects a unique L2 under its L1, and Python looks up that parent to guarantee consistency. Predictions include a short explanation, a review flag and a follow-up question for clarification cases. Gold labels are used only for scoring and offline checks.

The 159 fictional cases cover 17 L1 areas and 89 L2 drivers. Most new drivers have just one example. Use this set for coverage checks, not statistical estimates.

Review taxonomy.csv for a row per L2 with its parent and both definitions. The runtime uses taxonomy.json. Keep both files aligned when editing. Use the specific workflow when known, reserving general runtime labels for cross-screen problems. Route unclear, conflicting and clearly unmapped cases separately for review. Periodically review unmapped cases for new drivers. This proposed taxonomy includes optional services and cannot guarantee coverage of every version, configuration or future defect.

See [Accounting CS workflows](https://www.thomsonreuters.com/en-us/help/accounting-cs/miscellaneous/workflows.html) and [installation and data management](https://www.thomsonreuters.com/en-us/help/accounting-cs/installation-and-data-management).
 The proposed drivers describe contact reasons, not verified root causes. Review gold.csv with product specialists before using it as a benchmark. No production frequency or performance is implied. For additional product areas, add unique L2 names and definitions to taxonomy.json, update gold and adjust the fixture counts in check.py.

Product terminology references from Thomson Reuters
- [Bank feeds](https://www.thomsonreuters.com/en-us/help/accounting-cs/bank-accounts/bank-feeds/bank-feeds-overview)
- [Bank reconciliation](https://www.thomsonreuters.com/en-us/help/accounting-cs/bank-accounts/reconciliations/use-the-reconciliation-analysis-tab)
- [Payroll tax forms](https://www.thomsonreuters.com/en-us/help/accounting-cs/release-notes/latest/release-dates-for-payroll-tax-forms)
