#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/server_config.example.sh"
BATCH="${1:-$OURS_G_BATCH}"
"$OURS_G_PYTHON" -B - "$OURS_G_OUT_ROOT" "$BATCH" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.ours_r1_g_paired import integrity, paths as gpaths
root=Path(sys.argv[1]); batch=json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
diag_root=root/"diagnostics"
for t in batch['tasks']:
    tid=t['task_id']; rd=root/'runs'/tid; man_p=rd/'run_manifest.json'; tc_p=rd/'TASK_COMPLETE.json'
    st='PENDING'; best=''; sel=''; verified='no'; extra=''
    if man_p.is_file():
        try:
            m=gpaths.read_json(man_p); status=m.get('status')
            if status=='COMPLETE':
                probs, info = integrity.validate_training_run(
                    rd, t, allow_test_fixture=False, require_completion=True, check_receipt=True)
                if not probs and info and info.get('ok'):
                    st='COMPLETE'; verified='yes'; best=m.get('best_epoch',''); sel=m.get('eval_selection','')
                else:
                    st='FAILED_OR_INCOMPLETE_COMPLETE'; verified='no'
                    extra=(probs or ['completion validation failed'])[0][:160]
            elif status=='RUNNING':
                st='RUNNING'; best=m.get('best_epoch','')
            elif status=='FAILED':
                st='FAILED'; best=m.get('best_epoch','')
                extra=str(m.get('error',''))[:160]
            elif status=='FAILED_ACCEPTANCE':
                st='FAILED_ACCEPTANCE'; extra=str(m.get('error',''))[:160]
            else:
                st=str(status)
            if status!='COMPLETE' and not tc_p.is_file() and (rd/'.g_lock').is_file(): st='RUNNING'
        except Exception as e:
            st='CORRUPT_MANIFEST'; extra=str(e)[:160]
    elif rd.exists(): st='INCOMPLETE_DIR'
    did=diag_root/tid
    dst='PENDING'
    if did.is_dir():
        try:
            probs, info = integrity.validate_diagnostic_dir(
                did, t, root/'runs'/tid, canonical_summary=None, allow_test_fixture=False)
            dst='COMPLETE' if (not probs and info and info.get('ok')) else 'FAILED_OR_INVALID'
            if dst!='COMPLETE': extra=(extra+'; diag: '+str((probs or ['invalid'])[0]))[:200]
        except Exception as e:
            dst='FAILED_OR_INVALID'; extra=(extra+'; diag: '+str(e))[:200]
    size=sum(p.stat().st_size for p in rd.rglob('*') if p.is_file()) if rd.is_dir() else 0
    print(f"{tid}\ttrain={st}\tverified_complete={verified}\tdiagnostic={dst}\tbest_epoch={best}\tselection={sel}\tbytes={size}" + (f"\tnote={extra}" if extra else ""))
PY
