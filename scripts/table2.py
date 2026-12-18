#!/usr/bin/env python3
"""Rebuild the numerical physiology and training records in Methods Table 2."""
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
data = root / "data"
records = sorted((data / "archived/cleancue").glob("s*_E*.json"))
assert len(records) == 25
receipts = [json.loads(p.read_text()) for p in records]
assert all(r["N_trials"] == 256 and r["T_substeps"] == 820 for r in receipts)
cv2 = [r["repo_estimators"]["e"]["cv2"]["mean"] for r in receipts]
hp = json.loads((data / "checkpoints/20261002_031525_G3_s456/hp.json").read_text())["args"]
within = sum(0.8 <= v <= 1.1 for v in cv2)
print("| Methods Table 2 item | Reproduced record |")
print("|---|---|")
print(f"| Archived G3 training parameters | MD context-balance {hp['md_ctx_balance_weight']}; gain-dependent E-to-SOM {hp['gain_es_lambda']}; balanced gain map {hp['gain_balanced_map']} |")
print(f"| Clean-cue pyramidal CV2 | {min(cv2):.3f}–{max(cv2):.3f}, median {median(cv2):.3f}; {within}/{len(cv2)} inside 0.8–1.1 |")
assert (round(min(cv2),3), round(median(cv2),3), round(max(cv2),3), within) == (0.629, 0.680, 0.740, 0)
