"""Evaluate both Broader checkpoints using sequence-derived RNet on Weeks Lab."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from compare import BENCH, ROOT, panel, write

BROAD = BENCH / "weeks_rinalmo_v31_20261203"
CHECKPOINTS = BENCH / "casp17_nonviral_20261215/checkpoints"
PHYSICS_SOURCE = BENCH / "physics_bypass_comparison_20261023_v1"
FEATURES = ROOT / "broader_rnet_features"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(stage):
    for folder in (PHYSICS_SOURCE, PHYSICS_SOURCE / "src", BENCH / "pseudoknot_decode_20261102_v1",
                   BROAD / "v3_run"):
        sys.path.insert(0, str(folder))

    import physics as native

    def native_row(row):
        profile = Path(row["rnet_path"])
        valid = Path(row["rnet_validity_path"])
        return dict(rna_id=row["id"], split="weeks", sequence=row["sequence"],
                    native_sequence=row["sequence"], length=row["length"], encoded_positions=[],
                    sequence_sha256=hashlib.sha256(row["sequence"].encode()).hexdigest(),
                    profile_path=str(profile), profile_sha256=sha(profile),
                    validity_path=str(valid), validity_sha256=sha(valid))

    rows = [native_row(r) for r in panel()]
    native.C.RUN = FEATURES
    (FEATURES / "bpp").mkdir(parents=True, exist_ok=True)
    if stage == "fold":
        with ThreadPoolExecutor(max_workers=4) as pool:
            for record in pool.map(native.generate, rows):
                print(record["rna_id"], "physics ready", flush=True)
        return

    import bypass
    import decode
    import torch
    import rnet_pipeline as pipeline

    pipeline.R.BENCH = BENCH
    pipeline.CSRC = BENCH / "rinalmo professor 6way repair/source_evidence"
    pipeline.DSRC = BENCH / "professor unified dgrna rinalmo/dgrna/source_evidence"
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    result = {}
    with torch.inference_mode():
        for family in ("RiNALMo", "DGRNA"):
            path = CHECKPOINTS / family / "output_after_training/epoch_3.pt"
            assert sha(path) == json.loads(path.with_name("summary.json").read_text())["best_checkpoint_sha256"]
            saved = torch.load(path, map_location="cpu", weights_only=False)
            settings = saved["condition"]
            assert settings["family"] == family and settings["route"] == "output_after_training"
            predictor = pipeline.Predictor(family, True)
            adapters = predictor.build_heads(True, settings["encoding"])
            weights = {name:p for name,p in predictor.backbone.named_parameters() if "lora_" in name}
            assert weights.keys() == saved["lora_state_dict"].keys()
            for name, parameter in weights.items():
                parameter.copy_(saved["lora_state_dict"][name])
            for module, key in zip(adapters, ("head_state_dict", "early_state_dict", "late_state_dict"), strict=True):
                module.load_state_dict(saved[key], strict=True)
                module.eval()
            result[family] = {}
            for row in rows:
                physics = native.C.matrix_path(row)
                receipt = json.loads(physics.with_suffix(".json").read_text())
                assert receipt["profile_sha256"] == row["profile_sha256"]
                assert receipt["validity_sha256"] == row["validity_sha256"]
                assert receipt["bpp_sha256"] == sha(physics)
                signal, valid = pipeline.encode_signal(np.load(row["profile_path"])[:, 0],
                                                       np.load(row["validity_path"]), settings["encoding"])
                matrix = bypass.predict_probabilities(predictor, *adapters, row["sequence"], signal,
                                                      valid, np.load(physics), True, True)
                result[family][row["rna_id"]] = sorted(decode.decode(matrix, method="greedy"))
                print(family, row["rna_id"], flush=True)
            del predictor, adapters, weights
            torch.cuda.empty_cache()
    write(ROOT / "broader_rnet_predictions.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fold","predict"))
    main(parser.parse_args().stage)
