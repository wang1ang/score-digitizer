#!/bin/bash
# 用法：./run.sh dear
set -euo pipefail
cd "$(dirname "$0")"
score=${1:?用法：./run.sh <scores 下的文件夹名>}
for step in dewarp vectorize recognize restamp build; do echo "== $step"; uv run python scripts/$step.py "$score"; done
# 旧页要和验收过的一样，否则停在这里，不导出
old=$(cd scores && ls */accepted.json 2>/dev/null | cut -d/ -f1 | grep -vx "$score" || true)
if [ -n "$old" ]; then echo "== 核对旧页"; uv run python scripts/regress.py $old; fi
uv run python scripts/export.py "$score"
