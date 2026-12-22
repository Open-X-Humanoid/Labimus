import json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def test_checkpoint_manifest_has_no_distributed_weights():
 data=json.loads((ROOT/'manifests/checkpoints_manifest.json').read_text())
 assert data['checkpoints'] == []
def test_download_dry_run_is_offline():
 p=subprocess.run([sys.executable,str(ROOT/'scripts/download_assets.py'),'--component','checkpoints','--dry-run'],capture_output=True,text=True,check=True)
 assert 'Processed 0 downloadable entries.' in p.stdout
def test_public_audit_passes():
 p=subprocess.run([sys.executable,str(ROOT/'scripts/check_public_release.py')],capture_output=True,text=True)
 assert p.returncode==0, p.stdout+p.stderr
