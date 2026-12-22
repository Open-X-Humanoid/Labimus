import json
from pathlib import Path
import pytest
from benchmark.sop_pipeline.deployed import sha
from benchmark.sop_pipeline.native_audit import adapt_108_snapshot


def sources(tmp_path):
    root=tmp_path/'original';root.mkdir()
    result={}
    for task,name in [('108','eval_108.py'),('108-A','eval_108a.py')]:
        p=root/name;p.write_text('def main():\n    try:\n        policy = _make_policy(args_cli, env, episode_context)\n    finally:\n        pass\n')
        result[task]={'job':{'argv':['python',str(p)],'env':{'PYTHONPATH':str(root)}},'current_files':{str(p):sha(p)}}
    shared={p:d for source in result.values() for p,d in source['current_files'].items()}
    for source in result.values():source['current_files']=dict(shared)
    (root/'runtime_audit108.py').write_text('assert True # original audit')
    return result,root


def test_adaptation_is_isolated_pinned_and_preserves_auditor(tmp_path):
    s,root=sources(tmp_path)
    before=(root/'eval_108.py').read_text()
    updated=adapt_108_snapshot(s,tmp_path/'new')
    assert (root/'eval_108.py').read_text()==before
    assert (tmp_path/'new/runtime_audit108.py').read_bytes()==(root/'runtime_audit108.py').read_bytes()
    assert "if args_cli.policy in ('zero_action', 'replay_hdf5')" in (tmp_path/'new/eval_108.py').read_text()
    for task in ('108','108-A'):
        assert updated[task]['current_files'][str(tmp_path/'new/sop_native_policy_bridge.py')]==sha(tmp_path/'new/sop_native_policy_bridge.py')
    for source in updated.values():
        for path,digest in source['current_files'].items():assert sha(path)==digest
    assert json.loads((tmp_path/'new/sop_adaptation.json').read_text())['original_auditor_sha256']==sha(root/'runtime_audit108.py')


def test_changed_input_is_rejected_before_copy(tmp_path):
    s,root=sources(tmp_path);(root/'eval_108.py').write_text('unexpected mutation')
    with pytest.raises(ValueError,match='hash'):adapt_108_snapshot(s,tmp_path/'new')
    assert not (tmp_path/'new').exists()
