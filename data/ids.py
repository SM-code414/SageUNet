"""Case / patient ID helpers (no torch dependency)."""
import hashlib


def patient_id_of(case_id):
    """'BraTS-MEN-00020-003' -> '00020'.  The 3-digit suffix numbers repeat exams of one patient."""
    return case_id.split("-")[2]


def read_split(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def write_split(path, ids):
    with open(path, "w") as f:
        f.write("\n".join(ids) + "\n")


def split_hash(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()[:10]


def find_leakage(splits):
    """splits: dict name -> list of case IDs.  Returns {patient: {split: [cases]}} for patients in >1 split,
    and a list of case IDs appearing in more than one split."""
    by_patient = {}
    for name, ids in splits.items():
        for cid in ids:
            by_patient.setdefault(patient_id_of(cid), {}).setdefault(name, []).append(cid)
    leaked = {p: d for p, d in by_patient.items() if len(d) > 1}
    seen, dup_cases = {}, []
    for name, ids in splits.items():
        for cid in ids:
            if cid in seen and seen[cid] != name:
                dup_cases.append(cid)
            seen[cid] = name
    return leaked, dup_cases


def assert_no_leakage(splits):
    leaked, dup = find_leakage(splits)
    if leaked or dup:
        raise AssertionError(f"patient-level leakage: {len(leaked)} patients in >1 split; "
                             f"{len(dup)} duplicated case IDs. Example: {list(leaked.items())[:3]}")
    return True
