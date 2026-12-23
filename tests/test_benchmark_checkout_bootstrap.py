import json,os,subprocess,sys
from pathlib import Path


def test_direct_benchmark_script_uses_own_checkout_over_installed_or_foreign_path(tmp_path):
    root=Path(__file__).resolve().parents[1]
    script=root/'triton_kernel_agent/opt_worker_component/benchmarking/kernel_subprocess.py'
    foreign=tmp_path/'foreign';package=foreign/'triton_kernel_agent';package.mkdir(parents=True)
    (package/'__init__.py').write_text('raise RuntimeError("foreign checkout imported")\n')
    code='''import json,runpy,sys
from pathlib import Path
script=Path(sys.argv[1])
sys.path.insert(0,str(script.parent))
runpy.run_path(str(script),run_name='checkout_probe')
import triton_kernel_agent.opt_worker_component.benchmarking.compiler_resources as compiler
import kernelbench_runner.invocation as invocation
print(json.dumps({'compiler':compiler.__file__,'invocation':invocation.__file__}))
'''
    result=subprocess.run([sys.executable,'-c',code,str(script)],cwd=tmp_path,
        env=dict(os.environ,PYTHONPATH=str(foreign)),capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    paths=json.loads(result.stdout.strip())
    assert all(Path(p).resolve().is_relative_to(root) for p in paths.values())
