"""Build the manual A6 initialization firmware. This script never flashes hardware."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain", type=Path, default=Path(r"E:\Keil_v5\ARM\ARMCLANG\bin"))
    args = parser.parse_args()
    from generate_config import main as generate
    generate()
    output = ROOT / "build"
    output.mkdir(exist_ok=True)
    project = ROOT / "firmware/MDK-ARM/STM32F407IGHx.uvprojx"
    tree = ET.parse(project)
    sources = []
    for element in tree.findall(".//FilePath"):
        source = (project.parent / element.text.replace("\\", "/")).resolve()
        if source.suffix.lower() in (".c", ".s") and source not in sources:
            sources.append(source)
    includes = sorted({path.parent for path in (ROOT / "firmware").rglob("*.h")})
    commands = []

    def run(command):
        commands.append([str(value) for value in command])
        result = subprocess.run(commands[-1], cwd=str(ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
        with (output / "build.log").open("a", encoding="utf-8") as log:
            log.write(" ".join(commands[-1]) + "\n" + result.stdout + "\n")
        if result.stdout:
            print(result.stdout, end="", flush=True)
        result.check_returncode()

    (output / "build.log").write_text("", encoding="utf-8")
    objects = []
    for index, source in enumerate(sources):
        obj = output / (str(index) + "_" + source.stem + ".o")
        print("Compile", source.name, flush=True)
        if source.suffix.lower() == ".s":
            command = [args.toolchain / "armasm.exe", "--cpu", "Cortex-M4", "--fpu", "FPv4-SP",
                       "--pd", "__MICROLIB SETA 1", "-g", source, "-o", obj]
        else:
            command = [args.toolchain / "armclang.exe", "--target=arm-arm-none-eabi",
                       "-mcpu=cortex-m4", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard", "-std=c99",
                       "-Oz", "-g", "-ffunction-sections", "-fdata-sections", "-D__MICROLIB",
                       "-DUSE_HAL_DRIVER", "-DSTM32F407xx", "-Werror=implicit-function-declaration"]
            for folder in includes:
                command.extend(["-I", folder])
            command.extend(["-c", source, "-o", obj])
        run(command)
        objects.append(obj)
    image = output / "bpx_a6_rearm.axf"
    scatter = ROOT / "readonly.sct"
    run([args.toolchain / "armlink.exe", "--cpu=Cortex-M4", "--library_type=microlib",
         "--scatter", scatter, "--entry=Reset_Handler", "--strict", "--map", "--info=sizes",
         "--list", output / "bpx_a6_rearm.map", "--output", image, *objects])
    run([args.toolchain / "fromelf.exe", "--bin", "--output", output / "bpx_a6_rearm.bin", image])
    run([args.toolchain / "fromelf.exe", "--i32combined", "--output", output / "bpx_a6_rearm.hex", image])
    inputs = [*sources, *sorted((ROOT / "firmware").rglob("*.h")), scatter]
    from init_config import IDENTITY, FIRMWARE
    from generate_config import fingerprint
    record = {"name": IDENTITY, "version": "1", "no_auto_home": True,
              "config_hash": fingerprint(), "config": FIRMWARE,
              "allowed_can_opcodes": ["A6_fixed_init_and_park_frames", "81"], "commands": commands,
              "inputs": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in inputs},
              "binary_sha256": hashlib.sha256((output / "bpx_a6_rearm.bin").read_bytes()).hexdigest()}
    (output / "build_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("Built", output / "bpx_a6_rearm.hex")


if __name__ == "__main__":
    main()

