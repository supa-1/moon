#!/usr/bin/env python3
"""Full GNU ARM build. Optionally exports HEX; never flashes hardware."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_firmware import project_c_sources  # noqa: E402


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def validate_vector() -> None:
    original=(ROOT / "firmware/MDK-ARM/startup_stm32f407xx.s").read_text()
    expected=re.findall(r"^\s*(?:__Vectors\s+)?DCD\s+(\w+)",original,re.MULTILINE)
    actual=re.findall(r"^\s*\.word\s+(\w+)", (HERE / "startup_stm32f407xx.S").read_text(), re.MULTILINE)
    expected=["_estack" if name=="__initial_sp" else name for name in expected]
    if len(actual)!=98 or actual!=expected:
        raise RuntimeError("GNU vector table does not match original MDK table (98 entries)")


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc",default="arm-none-eabi-gcc")
    parser.add_argument("--output",type=Path,default=ROOT / "build/gcc")
    parser.add_argument("--export-hex",action="store_true",help="Export the linked image as Intel HEX; never flash")
    args=parser.parse_args()
    try:
        cc=shutil.which(args.cc)
        if not cc:
            raise RuntimeError(f"Compiler unavailable: {args.cc}")
        validate_vector()
        output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
        includes=sorted({p.parent for p in (ROOT / "firmware").rglob("*.h")})
        flags=["-mcpu=cortex-m4","-mthumb","-mfpu=fpv4-sp-d16","-mfloat-abi=hard",
               "-Os","-g3","-ffunction-sections","-fdata-sections","-fno-common",
               "-DUSE_HAL_DRIVER","-DSTM32F407xx","-Wall","-Wextra","-Werror=implicit-function-declaration"]
        for folder in includes:
            flags.extend(["-I",str(folder)])
        sources=[*project_c_sources(),HERE / "syscalls.c",HERE / "startup_stm32f407xx.S"]
        objects=[]
        for source in sources:
            obj=output / (re.sub(r"[^A-Za-z0-9_.-]","_",str(source.relative_to(ROOT)))+".o")
            print("Compile",source.relative_to(ROOT),flush=True)
            run([cc,*flags,*(["-std=gnu11"] if source.suffix==".c" else []),"-c",str(source),"-o",str(obj)])
            objects.append(obj)
        elf=output / "bpx_linkcheck.elf"; mapfile=output / "bpx_linkcheck.map"
        print("Link",elf,flush=True)
        run([cc,*flags,"-nostartfiles","--specs=nano.specs","--specs=nosys.specs",
             "-T",str(HERE / "stm32f407ig.ld"),"-Wl,--gc-sections","-Wl,--print-memory-usage",
             "-Wl,-Map="+str(mapfile),*map(str,objects),"-Wl,--start-group","-lc","-lm","-lnosys",
             "-Wl,--end-group","-o",str(elf)])
        compiler_name=Path(cc).stem if Path(cc).suffix.lower()==".exe" else Path(cc).name
        prefix=compiler_name.removesuffix("gcc")
        exported={}
        if args.export_hex:
            objcopy=Path(cc).with_name(prefix+"objcopy"+(".exe" if Path(cc).suffix.lower()==".exe" else ""))
            if not objcopy.exists():
                raise RuntimeError("Matching GNU Arm objcopy not found")
            vector=output / "vector.bin"
            run([str(objcopy),"-O","binary","--only-section=.isr_vector",str(elf),str(vector)])
            raw=vector.read_bytes()
            if len(raw)!=98*4:
                raise RuntimeError("Linked interrupt vector does not contain 98 entries")
            sp=int.from_bytes(raw[:4],"little"); reset=int.from_bytes(raw[4:8],"little")
            if not (0x20000000 < sp <= 0x20020000 and sp%8==0 and reset&1 and 0x08000000 <= (reset&~1) < 0x08100000):
                raise RuntimeError("Invalid linked stack/reset vector")
            hexfile=output / "bpx_jetson_arm.hex"
            run([str(objcopy),"-O","ihex",str(elf),str(hexfile)])
            exported={"hex_file":hexfile.name,"hex_sha256":hashlib.sha256(hexfile.read_bytes()).hexdigest(),
                      "initial_stack_pointer":hex(sp),"reset_vector":hex(reset)}
        size=Path(cc).with_name(prefix+"size"+(".exe" if Path(cc).suffix.lower()==".exe" else ""))
        size_path=str(size) if size.exists() else shutil.which("arm-none-eabi-size")
        if size_path:
            run([size_path,str(elf)])
        compiler=subprocess.run([cc,"--version"],text=True,capture_output=True,check=True).stdout.splitlines()[0]
        inputs=sources+[HERE / "stm32f407ig.ld",ROOT / "firmware/MDK-ARM/STM32F407IGHx.uvprojx"]
        inputs.extend(sorted((ROOT / "firmware").rglob("*.h")))
        manifest={"compiler":compiler,"hardware_tested":False,"flashed":False,"compiler_flags":flags,
                  "output":"ELF/MAP and Intel HEX" if args.export_hex else "ELF/MAP for build validation; no HEX/BIN exported",
                  "exported":exported,
                  "sources":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in inputs}}
        (output / "build-record.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print("GNU ARM full link passed. No flashing or hardware test performed.")
    except (RuntimeError,OSError,subprocess.CalledProcessError) as exc:
        print("GNU ARM build failed:",exc,file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
