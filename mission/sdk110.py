"""Load the installed BPX 1.0.10 distribution, never the configured legacy tree.
Importing/diagnosing this module makes no network connection or motion request.
"""
from __future__ import annotations
import importlib
import hashlib,json,platform
from importlib import metadata
from pathlib import Path
import sys
REQUIRED_VERSION='1.0.10'

def load_sdk():
    try:dist=metadata.distribution('bpx-sdk-open')
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError('Install bpx-sdk-open 1.0.10 into this interpreter: '+sys.executable) from exc
    if dist.version != REQUIRED_VERSION:
        raise RuntimeError('Expected installed SDK '+REQUIRED_VERSION+', found '+dist.version)
    package=Path(dist.locate_file('bpx_sdk')).resolve()
    cached=sys.modules.get('bpx_sdk')
    if cached is None:
        old=list(sys.path)
        try:
            # Put wheel site-packages first, irrespective of old PYTHONPATH or sdk_root.
            sys.path.insert(0,str(package.parent))
            sdk=importlib.import_module('bpx_sdk')
        finally:sys.path[:]=old
    else:sdk=cached
    actual=Path(getattr(sdk,'__file__','')).resolve()
    if actual.parent!=package or getattr(sdk,'__version__',None)!=REQUIRED_VERSION:
        raise RuntimeError('Wrong/mixed SDK import: '+str(actual)+'; restart Python using installed 1.0.10; do not add old sdk_root')
    native=getattr(sdk,'_native',None)
    native_file=Path(getattr(native,'__file__','')).resolve()
    if native is None or package not in native_file.parents:
        raise RuntimeError('SDK native extension is not in the installed package: '+str(native_file))
    for name in ('MotionLevelControl','RequestRobotState','MotionState'):
        if not hasattr(sdk,name):raise RuntimeError('SDK missing API: '+name)
    if int(sdk.MotionState.LyingDown)!=0 or int(sdk.MotionState.SitDown)!=3 or int(sdk.MotionState.Motion)!=6:
        raise RuntimeError('Unexpected SDK state enum; do not issue movement')
    verify_runtime(package)
    return sdk


def verify_runtime(package):
    if not sys.platform.startswith('linux'):
        return []
    arch=platform.machine().lower()
    hashes=json.loads(Path(__file__).with_name('sdk110_runtime_hashes.json').read_text())
    if arch not in hashes:raise RuntimeError('Unsupported SDK Linux architecture: '+arch)
    library=package/'lib'/('libbpx_sdk_'+arch+'.so')
    if not library.is_file() or hashlib.sha256(library.read_bytes()).hexdigest()!=hashes[arch]:
        raise RuntimeError('SDK runtime library does not match the reviewed 1.0.10 archive: '+str(library))
    paths=set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        if 'libbpx_sdk_' in line:
            parts=line.split(None,5)
            if len(parts)==6:
                name=parts[5]
                if name.endswith(' (deleted)'):
                    raise RuntimeError('SDK library was replaced in a running process; restart Python')
                paths.add(Path(name).resolve())
    if paths!={library.resolve()}:
        raise RuntimeError('SDK runtime mixed/overridden (check LD_LIBRARY_PATH): '+str(sorted(map(str,paths))))
    return sorted(map(str,paths))

def describe_sdk():
    sdk=load_sdk()
    return dict(version=sdk.__version__,package=sdk.__file__,native=sdk._native.__file__,
                interpreter=sys.executable,hardware_connected=False,
                runtime_libraries=verify_runtime(Path(sdk.__file__).parent),
                lying_down_complete=0,sit_transition=3,walking_state=6,
                velocity_units='x/y m/s, yaw rad/s')
