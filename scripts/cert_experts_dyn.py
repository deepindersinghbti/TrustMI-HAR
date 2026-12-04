"""IoTJ amendment 10 (docs/plan_iotj_amend10_2026-12-04.md): cert_experts.py with a QMF or PDF run as the judged
main model, so that the witnesses judge QMF's / PDF's answers (as --main tmc does for TMC).

cert_experts.py is NOT edited. Its --main path loads the judged model with two names it imported from
cert_evidential.py (METHODS and load_ev); this wrapper points those two names at the QMF / PDF equivalents
(cert_dynfusion.METHODS and load_dyn) and then runs cert_experts.main() unchanged. Every other step, input, check
(clean outputs must reproduce the stored run) and the output naming are cert_experts.py's own.

  python scripts/cert_experts_dyn.py --dataset d1v2 --main qmf [--conditions adapt] [--folds 0] [--seeds 0]
Output: results/certificate/experts_<ds>_<tag>_s<seeds>_main-<run>[_adapt].parquet
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import cert_experts as CE
from cert_dynfusion import METHODS as DYN, load_dyn


def main():
    if "--main" not in sys.argv:
        raise SystemExit("--main <QMF or PDF run name> is required (e.g. qmf, pdf_s3, qmf_w)")
    name = sys.argv[sys.argv.index("--main") + 1]
    known = sorted({k for v in DYN.values() for k in v})
    if name not in known:
        raise SystemExit(f"--main {name}: not a QMF / PDF run ({', '.join(known)}); use cert_experts.py for others")
    CE.EV_METHODS = DYN                     # run name -> (method, sensors), per dataset
    CE.load_ev = load_dyn                   # strict checkpoint load, calibrated PDF fusion, eval mode
    CE.main()


if __name__ == "__main__":
    main()
