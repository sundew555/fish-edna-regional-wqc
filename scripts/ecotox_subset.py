#!/usr/bin/env python3
"""Extract the ECOTOX records used by 06_toxicity_wqc.py from the full ASCII release.

Input   data/ecotox/ecotox_ascii_09_15_2026/{tests,results}.txt   (US EPA ECOTOX ASCII release 09/15/2026)
Output  data/ecotox/tests_subset.tsv     tests whose CAS number belongs to one of the nine pollutants
        data/ecotox/results_subset.tsv   results of those tests
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE))
ECO = "data/ecotox/ecotox_ascii_09_15_2026"

# CAS numbers of CHEMS in 06_toxicity_wqc.py
CAS = {7440508, 7758987, 7758998, 7447394, 10125130, 3251238, 142712,              # Cu
       7440666, 7733020, 7446200, 7646857, 10196186, 7779886, 557346, 5970456,     # Zn
       7440439, 10108642, 10124364, 7790785, 10022681, 10325947, 543908,           # Cd
       7439921, 10099748, 301042, 6080564, 7758954,                                # Pb
       18540299, 7778509, 7789006, 10588019, 7775113, 1333820, 7789095, 7789120,   # Cr(VI)
       63252, 87865, 131522, 2921882}                                              # carbaryl, PCP, chlorpyrifos
TEST_COLS = ["test_id", "test_cas", "species_number", "organism_habitat", "media_type"]
RESULT_COLS = ["result_id", "test_id", "obs_duration_mean", "obs_duration_unit", "endpoint", "effect",
               "conc1_type", "ion1", "conc1_mean_op", "conc1_mean", "conc1_unit"]

t = pd.read_csv(f"{ECO}/tests.txt", sep="|", dtype=str, usecols=TEST_COLS)[TEST_COLS]
t = t[t.test_cas.astype(int).isin(CAS)]
r = pd.read_csv(f"{ECO}/results.txt", sep="|", dtype=str, usecols=RESULT_COLS)[RESULT_COLS]
r = r[r.test_id.isin(set(t.test_id))]
t.to_csv("data/ecotox/tests_subset.tsv", sep="\t", index=False)
r.to_csv("data/ecotox/results_subset.tsv", sep="\t", index=False)
print(len(t), "tests,", len(r), "results")
