"""P4 expert registry: what each validated expert is, where it is valid, and how reliable it is there.
This is the knowledge behind the domain / reliability expert. Every number is read from a validation
file written by the expert's build script (P3 p3_tools/tables/*_validation.json, P4 l3/l4).

Usage: python build_registry.py <p3 tables dir> <p4 tables dir>   ->  <p4 tables dir>/expert_registry.json
"""
import json, os, sys

P3 = sys.argv[1] if len(sys.argv) > 1 else "p3_tools/tables"
P4 = sys.argv[2] if len(sys.argv) > 2 else "p4_tools/tables"


def v(d, f):
    return json.load(open(os.path.join(d, f)))


def main():
    s200, n200 = v(P3, "strength_200_validation.json"), v(P3, "new_tools_200_validation.json")
    ha200, o200, pr200 = v(P3, "horn_anvil_200_validation.json"), v(P3, "ood_200_validation.json"), v(P3, "process_200_validation.json")
    cu, cal = v(P3, "cucu_237_validation.json"), v(P3, "ood_calibration.json")
    l3, l4 = v(P4, "l3_validation.json"), v(P4, "l4_validation.json")
    lines = {
        "L1": {"name": "tensile line", "welds": 200, "material": "not recorded in our files",
               "settings": {"pressure_psi": 40, "amplitude_um": 45, "time_s": 0.5}, "varies": "horn/anvil wear (4 conditions)",
               "truth": ["tensile strength (N)", "true horn/anvil condition"], "spec": "strength >= 80 N"},
        "L2": {"name": "Cu-Cu DOE line", "welds": 237, "material": "Cu-Cu",
               "settings": {"pressure_psi": [25, 70], "amplitude_um": [30, 50], "time_s": [0.2, 1.0]}, "varies": "settings",
               "truth": ["peel strength (N)"], "spec": "strength >= 50 N"},
        "L3": {"name": "multi-material line", "welds": 798, "material": ["Al-Al", "Al-Cu", "Cu-Al", "Cu-Cu"],
               "settings": {"pressure_psi": 40, "amplitude_um": 30, "time_s": "0.9 (Cu-Cu, Al-Al) or 0.5 (Al-Cu, Cu-Al)"},
               "varies": "material pair x horn/anvil wear (4 conditions; code digit 1 = horn, digit 2 = anvil)",
               "truth": ["true horn/anvil condition"], "spec": None},
        "L4": {"name": "tool/surface line", "welds": 268, "material": "controlled study set",
               "varies": "tool (New/Worn/Damaged) x surface (Clean/Polished/Contaminated)",
               "truth": ["true tool condition", "true surface condition"], "spec": None},
    }
    experts = [
        {"id": "strength_L1", "returns": "predicted strength, 90% range, P(below 80 N)", "valid_on": {"line": "L1"},
         "trained_on": "200 L1 welds, 5-fold cross-fitted (gradient boosting, 100 features)",
         "reliability": {"r2": s200["oof_r2"], "rmse_N": s200["oof_rmse_N"],
                         "range90_coverage": n200["strength_range"]["0.9"]["global_coverage"],
                         "range90_halfwidth_N": n200["strength_range"]["0.9"]["global_halfwidth_N"]}},
        {"id": "strength_L2", "returns": "predicted strength, 90% range, P(below 50 N)",
         "valid_on": {"line": "L2", "settings_within": lines["L2"]["settings"]},
         "trained_on": "237 L2 welds, cross-fitted PIEL (Meng and Shao 2022)",
         "reliability": {"r2": cu["r2"], "rmse_N": cu["rmse_N"], "range90_coverage": cu["coverage_0.9"],
                         "range90_median_halfwidth_N": cu["halfwidth_0.9_median_N"]}},
        {"id": "hornanvil_L1", "returns": "horn/anvil condition (4 classes) with confidence", "valid_on": {"line": "L1"},
         "trained_on": "200 L1 welds, 5-fold cross-fitted MLP",
         "reliability": {"accuracy_in_domain": ha200["within200_5fold"]["mlp"]["acc"],
                         "accuracy_other_settings": ha200["cross_dataset_train1086_test200"]["mlp"]["acc_on_200"],
                         "note": "other-settings figure: model trained at 50 psi / 50 um, tested on L1"}},
        {"id": "fault_L1", "returns": "unknown-fault flag and score", "valid_on": {"line": "L1"},
         "trained_on": "L1 features, Lu's detector, calibrated", "reliability": cal["set200"]},
        {"id": "process_L1", "returns": "process flag and score (univariate limits)", "valid_on": {"line": "L1"},
         "trained_on": "L1 process signals", "reliability": {k: pr200[k] for k in ("flag_rate", "low_strength_rate_flagged", "low_strength_rate_not_flagged")}},
        {"id": "hornanvil_L3_within", "returns": "horn/anvil condition (4 classes) with confidence",
         "valid_on": {"line": "L3", "material": "same material as the weld"},
         "trained_on": "each material's own 200 welds, 5-fold cross-fitted",
         "reliability": {"accuracy_by_material": l3["condition_within"]["accuracy_by_material"],
                         "note": "conditions welded in blocks; may partly reflect run order"}},
        {"id": "hornanvil_L3_cross", "returns": "horn/anvil condition (4 classes) with confidence",
         "valid_on": {"line": "L3", "material": "the three materials it was trained on (not the weld's material)"},
         "trained_on": "the other three materials (leave-one-material-out)",
         "reliability": {"accuracy_on_unseen_material": l3["condition_cross"]["accuracy_by_material"]}},
        {"id": "tool_L4", "returns": "tool condition New/Worn/Damaged with confidence", "valid_on": {"line": "L4"},
         "trained_on": "L4 cycles of the other two surface conditions (leave-one-surface-out)",
         "reliability": {"accuracy": l4["tool_cross_domain"]["accuracy"],
                         "precision_by_predicted_class": l4["tool_cross_domain"]["precision_by_predicted_class"]}},
        {"id": "surface_L4", "returns": "surface condition Clean/Polished/Contaminated with confidence", "valid_on": {"line": "L4"},
         "trained_on": "L4 cycles of the other two tool conditions (leave-one-tool-out)",
         "reliability": {"accuracy": l4["surface_cross_domain"]["accuracy"],
                         "precision_by_predicted_class": l4["surface_cross_domain"]["precision_by_predicted_class"]}},
        {"id": "fault_L4", "returns": "unknown-fault flag and score", "valid_on": {"line": "L4"},
         "trained_on": "L4 features, Lu's detector, calibrated (P3)", "reliability": cal["set270"]},
    ]
    reg = {"lines": lines, "experts": experts,
           "note": "valid_on is what the domain / reliability expert reports per weld; the plant policy (p4_plant.py) decides which expert is deployed on which line."}
    json.dump(reg, open(os.path.join(P4, "expert_registry.json"), "w"), indent=1)
    print(json.dumps(reg, indent=1)[:2500])


if __name__ == "__main__":
    main()
