#!/usr/bin/env bash
# Fetch the ScanNet200 class ids (VALID_CLASS_IDS_200) that restrict the evaluated objects, from the ScanNet
# repository at a pinned commit, and check both files against the hashes the paper's runs used.
#   papers/05-hierarchical-object-naming/data/fetch_scannet200_ids.sh [<out_dir>]   (default: data/scannet200)
set -euo pipefail
OUT=${1:-data/scannet200}
COMMIT=520d564556f919c037ea2ac09961abd6b09f1294
URL=https://raw.githubusercontent.com/ScanNet/ScanNet/$COMMIT/BenchmarkScripts/ScanNet200/scannet200_constants.py
mkdir -p "$OUT"
curl -fsSL "$URL" -o "$OUT/scannet200_constants.py"
python3 - "$OUT" <<'EOF'
import ast, sys
from pathlib import Path
out = Path(sys.argv[1])
tree = ast.parse((out / "scannet200_constants.py").read_text())
ids = next(ast.literal_eval(n.value) for n in tree.body
           if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "VALID_CLASS_IDS_200" for t in n.targets))
(out / "scannet200_ids.txt").write_text("".join(f"{i}\n" for i in ids))
EOF
cd "$OUT"
sha256sum -c <<'EOF'
28a365821a1d9a5db1adf4873d87e740b8dcbc89f9ae68e03591815d666f216f  scannet200_constants.py
acb5052c45c17d5a3fb34e95910c12d40a36ea5cd3117ecdbea1b6524f8c9fc7  scannet200_ids.txt
EOF
