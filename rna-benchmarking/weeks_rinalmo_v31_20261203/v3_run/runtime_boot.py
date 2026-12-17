"""Initialize the model runtime before executing the Broader trainer."""
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from inspect import signature
import os
from pathlib import Path
import runpy
import sys

if os.environ['SPYDER_PLATFORM']=='blanca' and sys.argv[1]=='DGRNA':
    path=Path(os.environ['SPYDER_PRIOR_PROJECT'])/'rna-benchmarking/professor unified dgrna rinalmo/dgrna/source_evidence/dgrna_backbone.py'
    spec=spec_from_file_location('_runtime_shims',path)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    module._patch_runtime()
    import flash_attn
    import mamba_ssm
    assert mamba_ssm.__version__=='2.3.2.post1'
    for kind in ('qkvpacked','kvpacked','varlen_qkvpacked','varlen_kvpacked'):
        name=f'flash_attn_{kind}_func'
        func=getattr(flash_attn,name)
        assert 'deterministic' in signature(func).parameters
        setattr(flash_attn,name,partial(func,deterministic=True))
    flash_attn._spyder_deterministic_backward=True

family,route,mode=sys.argv[1:]
script=Path(__file__).with_name('train_broader.py')
sys.argv=[str(script),'--family',family,'--route',route]+(['--pilot'] if mode=='pilot' else [])
runpy.run_path(str(script),run_name='__main__')
